use crate::features::{Features, extract};
use crate::net::{HOLD, Net, OPEN, STYLES};
use crate::options::{Act, Opt};
use crate::rng::Rng;
use crate::rules::{GROUPS, Kind, Rules, SPACES};
use crate::search::{Ask, Book, best_offer, price};
use crate::state::{DRAW, MAXP, NONE, State};
use crate::trade::{Deal, bits, seats, tradeable};
use std::sync::Arc;

pub const ROUNDS: usize = 4;
/// Smallest gain in win odds worth shaking hands over. The search tries so
/// many deals that small gains are mostly the net being wrong.
pub const EDGE: f32 = 0.01;
/// Smallest gain worth acting on. Below this it's net noise.
const NUDGE: f32 = 0.002;

pub enum Reply {
    Accept,
    Reject,
    Counter(Deal),
}

#[derive(Clone)]
pub enum Brain {
    Net(Arc<Net>),
    /// Hand-written baseline: buys everything, builds, trades for sets.
    Bot,
    Random,
}

#[derive(Clone, Copy)]
pub struct Habit {
    pub is: fn(&Act) -> bool,
    pub always: bool,
}

pub struct Agent {
    pub brain: Brain,
    pub me: usize,
    pub style: usize,
    /// Self-play noise. Zero when playing for real.
    pub explore: f32,
    /// Always or never makes some move, to see what choosing is worth.
    pub habit: Option<Habit>,
    rng: Rng,
    said: Option<Deal>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Features> = std::cell::RefCell::default();
}

/// Win odds for every seat, with any debt settled first.
pub fn value(net: &Net, r: &Rules, s: &State) -> [f32; MAXP] {
    let settled;
    let s = if s.debt.amount > 0 || !s.over() && r.variant.ends(r, s).is_some() {
        let mut t = *s;
        t.settle(r);
        t.check_win(r);
        settled = t;
        &settled
    } else {
        s
    };
    if s.over() {
        return outcome(s);
    }
    SCRATCH.with_borrow_mut(|f| {
        extract(r, s, f);
        net.predict(f)
    })
}

/// Win odds after a choice, counting the chance it goes wrong.
pub fn worth(net: &Net, r: &Rules, o: &Opt) -> [f32; MAXP] {
    let v = value(net, r, &o.state);
    let Some(x) = &o.risk else { return v };
    let bad = value(net, r, &x.1);
    std::array::from_fn(|i| v[i] + x.0 * (bad[i] - v[i]))
}

pub fn outcome(s: &State) -> [f32; MAXP] {
    let mut v = [0.0; MAXP];
    if s.winner == DRAW {
        let n = s.players().count() as f32;
        for p in s.players() {
            v[p] = 1.0 / n;
        }
    } else {
        v[s.winner as usize] = 1.0;
    }
    v
}

impl Agent {
    pub fn new(brain: Brain, me: usize, explore: f32, mut rng: Rng) -> Self {
        let mut style = 0;
        if let Brain::Net(net) = &brain {
            let mut x = rng.unit();
            for (i, w) in net.styles.iter().enumerate() {
                style = i;
                x -= w;
                if x < 0.0 {
                    break;
                }
            }
        }
        Agent { brain, me, style, explore, habit: None, rng, said: None }
    }

    pub fn net(&self) -> Option<Arc<Net>> {
        match &self.brain {
            Brain::Net(n) => Some(n.clone()),
            _ => None,
        }
    }

    /// `must` marks a forced choice, where option 0 is not "do nothing".
    pub fn pick(&mut self, r: &Rules, opts: &[Opt], must: bool) -> usize {
        if opts.len() == 1 {
            return 0;
        }
        let p = self.me;
        match &self.brain {
            Brain::Random => {
                if !must && self.rng.unit() < 0.5 {
                    0
                } else {
                    self.rng.below(opts.len())
                }
            }
            Brain::Bot => bot_pick(r, opts, p, must),
            Brain::Net(net) => {
                if self.explore > 0.0 && self.rng.unit() < 0.02 {
                    return self.rng.below(opts.len());
                }
                let mut best = (0, f32::NEG_INFINITY);
                // Best odds so far from building on each group.
                let mut tops = [0.0f32; GROUPS];
                let forced = self.habit.is_some_and(|h| h.always && opts.iter().any(|o| (h.is)(&o.act)));
                for (i, o) in opts.iter().enumerate() {
                    // In training, look at small housekeeping moves only sometimes.
                    let small = matches!(o.act, Act::Mortgage(_) | Act::Unmortgage(_) | Act::Sell { .. });
                    if matches!(o.act, Act::Build { group, .. } if tops[group] == f32::INFINITY) {
                        continue;
                    }
                    if small && !must && self.explore > 0.0 && self.rng.below(8) != 0 {
                        continue;
                    }
                    if self.habit.is_some_and(|h| if h.always { forced && !(h.is)(&o.act) } else { (h.is)(&o.act) }) {
                        continue;
                    }
                    let mut v = worth(net, r, o)[p];
                    if let Act::Build { group, .. } = o.act {
                        tops[group] = tops[group].max(v);
                        // Past the best size, even bigger ones are rarely better.
                        if self.explore > 0.0 && v < tops[group] - 0.01 {
                            tops[group] = f32::INFINITY;
                        }
                    }
                    if self.explore > 0.0 {
                        v += self.rng.normal() * self.explore;
                    }
                    if o.act == Act::Hold {
                        v += NUDGE;
                    }
                    // A sure win beats any guess.
                    if o.risk.is_none() && r.variant.ends(r, &o.state) == Some(p as u8) {
                        v = 2.0;
                    }
                    if v > best.1 {
                        best = (i, v);
                    }
                }
                best.0
            }
        }
    }

    /// The best offer to anyone who hasn't already turned one down in `no`.
    pub fn propose(&mut self, r: &Rules, s: &State, book: &mut Book, no: u8) -> Option<Deal> {
        let me = self.me;
        match self.brain.clone() {
            Brain::Random => None,
            Brain::Bot => bot_propose(r, s, me, no),
            Brain::Net(net) => {
                if self.explore > 0.0 && self.rng.unit() < 0.02 {
                    return self.random_deal(r, s);
                }
                let with = s.players().fold(0, |m, p| m | 1 << p) & !no;
                let ask = Ask { net: &net, r, s, me, share: OPEN[self.style / STYLES], with };
                self.said = best_offer(&ask, book);
                self.said
            }
        }
    }

    pub fn respond(&mut self, r: &Rules, s: &State, book: &mut Book, deal: &Deal, round: usize) -> Reply {
        let me = self.me;
        match self.brain.clone() {
            Brain::Random => {
                if self.rng.unit() < 0.3 { Reply::Accept } else { Reply::Reject }
            }
            Brain::Bot => {
                if bot_gain(r, s, deal, me) > 0.0 { Reply::Accept } else { Reply::Reject }
            }
            Brain::Net(net) => {
                let Some(t) = deal.apply(r, s) else { return Reply::Reject };
                let who = deal.members();
                let v0 = value(&net, r, s);
                let v1 = value(&net, r, &t);
                let mine = v1[me] - v0[me];
                if self.explore > 0.0 && mine > -0.1 && self.rng.unit() < 0.02 {
                    return Reply::Accept;
                }
                let (open, hold) = (OPEN[self.style / STYLES], HOLD[self.style % STYLES]);
                let late = round as f32 / (ROUNDS - 1) as f32;
                let floor = open.max(hold) + (hold - open.max(hold)) * late;
                let joint: f32 = seats(who).map(|p| v1[p] - v0[p]).sum();
                if mine > EDGE && mine >= floor * 2.0 / who.count_ones() as f32 * joint {
                    return Reply::Accept;
                }
                if round + 1 >= ROUNDS {
                    return Reply::Reject;
                }
                let ask = Ask { net: &net, r, s, me, share: floor, with: who };
                let counter = match price(&ask, &v0, deal, who, deal.cash.map(|c| c as f32), [0.0003; MAXP]) {
                    None if round == 0 => best_offer(&ask, book),
                    same => same.map(|x| x.deal),
                };
                match counter {
                    // Already the best price this player can get.
                    Some(d) if d == *deal && mine > EDGE => Reply::Accept,
                    Some(d) if d != *deal && self.said != Some(d) => {
                        self.said = Some(d);
                        Reply::Counter(d)
                    }
                    _ => Reply::Reject,
                }
            }
        }
    }

    /// Something no net would think of, so training sees what happens next.
    fn random_deal(&mut self, r: &Rules, s: &State) -> Option<Deal> {
        let me = self.me;
        let mut ring: Vec<usize> = s.players().filter(|&q| q != me).collect();
        self.rng.shuffle(&mut ring);
        ring.truncate(1 + self.rng.below(2));
        ring.push(me);
        let mut d = Deal::EMPTY;
        for (i, &p) in ring.iter().enumerate() {
            let v: Vec<usize> = bits(tradeable(r, s, p)).collect();
            if !v.is_empty() {
                d = d.send(v[self.rng.below(v.len())], p, ring[(i + 1) % ring.len()]);
            }
        }
        let cash = (self.rng.normal() * 15.0) as i32 * 10;
        d = d.pay(me, ring[0], cash);
        (d.legal(r, s) && d.apply(r, s).is_some()).then_some(d)
    }
}

fn completes(r: &Rules, s: &State, p: usize, sp: usize) -> bool {
    let g = r.board[sp].group;
    s.in_group(r, p, g) + 1 == r.groups[g].len() && !s.owns(p, sp)
}

fn bot_pick(r: &Rules, opts: &[Opt], p: usize, must: bool) -> usize {
    if must {
        return opts
            .iter()
            .position(|o| matches!(o.act, Act::Mortgage(sp) if !opts[0].state.has_set(r, p, r.board[sp].group)))
            .unwrap_or(0);
    }
    let now = &opts[0].state;
    let early = r.board.iter().enumerate().filter(|(i, b)| b.ownable() && now.owner[*i] == NONE).count() > 8;
    let mut best = (0, 0.0);
    for (i, o) in opts.iter().enumerate() {
        let left = o.state.cash[p];
        let score = match o.act {
            Act::Buy(sp) if left >= 100 || completes(r, now, p, sp) => 100.0,
            Act::Bid(sp, b) => {
                let cap = r.board[sp].price as f32 * if completes(r, now, p, sp) { 1.6 } else { 1.0 };
                if b as f32 <= cap && left >= 50 { 100.0 - b as f32 / 1e4 } else { -1.0 }
            }
            Act::Build { group, houses } if left >= 200 && r.board[r.groups[group][0]].level_ok(now, r, group, houses) => {
                50.0 + houses as f32
            }
            Act::UseJailCard | Act::PayJail if early => 80.0,
            Act::Unmortgage(_) if left >= 600 => 10.0,
            _ => -1.0,
        };
        if score > best.1 {
            best = (i, score);
        }
    }
    best.0
}

impl crate::rules::Space {
    fn level_ok(&self, s: &State, r: &Rules, g: usize, add: usize) -> bool {
        let have: usize = r.groups[g].iter().map(|&i| s.level[i] as usize).sum();
        self.kind == Kind::Street && have + add <= 5 * r.groups[g].len()
    }
}

fn bot_worth(r: &Rules, s: &State, p: usize, mask: u64) -> f32 {
    let mut t = *s;
    for x in bits(mask).filter(|&x| x < SPACES) {
        t.owner[x] = p as u8;
    }
    bits(mask)
        .map(|x| {
            if x >= SPACES {
                return 40.0;
            }
            let g = r.board[x].group;
            let set = r.board[x].kind == Kind::Street && t.has_set(r, p, g);
            r.board[x].price as f32 * if set { 2.5 } else { 1.0 + 0.2 * (t.in_group(r, p, g) as f32 - 1.0) }
        })
        .sum()
}

fn bot_gain(r: &Rules, s: &State, d: &Deal, me: usize) -> f32 {
    let part = |f: &dyn Fn(usize) -> bool| bits(d.moves).filter(|&x| f(x)).fold(0u64, |m, x| m | 1 << x);
    let to = |p: usize| part(&|x| d.to[x] as usize == p);
    let get = bot_worth(r, s, me, to(me));
    let lose = bot_worth(r, s, me, part(&|x| d.from[x] as usize == me));
    let help: f32 = seats(d.members())
        .filter(|&q| q != me)
        .map(|q| {
            let list: f32 = bits(to(q)).filter(|&x| x < SPACES).map(|x| r.board[x].price as f32).sum();
            (bot_worth(r, s, q, to(q)) - list).max(0.0)
        })
        .sum();
    if s.cash[me] + d.cash[me] < 100 && d.cash[me] < 0 {
        return -1.0;
    }
    get - lose - 0.5 * help + d.cash[me] as f32 - 10.0
}

fn bot_propose(r: &Rules, s: &State, me: usize, no: u8) -> Option<Deal> {
    let mine = tradeable(r, s, me);
    for g in 0..r.groups.len() {
        let missing: Vec<usize> = r.groups[g].iter().copied().filter(|&i| !s.owns(me, i)).collect();
        if missing.len() != 1 || s.owner[missing[0]] == NONE {
            continue;
        }
        let q = s.owner[missing[0]] as usize;
        if no >> q & 1 == 1 || tradeable(r, s, q) >> missing[0] & 1 == 0 {
            continue;
        }
        let ask = Deal::EMPTY.send(missing[0], q, me);
        let mut swaps = vec![ask];
        swaps.extend(bits(mine).filter(|&x| x < SPACES && r.board[x].group != g).map(|x| ask.send(x, me, q)));
        for swap in swaps {
            for cash in [0, 100, 200, 300, 500] {
                let d = swap.pay(me, q, cash);
                if d.legal(r, s) && d.apply(r, s).is_some() && bot_gain(r, s, &d, me) > 0.0 && bot_gain(r, s, &d, q) > 0.0 {
                    return Some(d);
                }
            }
        }
    }
    None
}
