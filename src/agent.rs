use crate::features::{Features, extract};
use crate::net::{HOLD, Net, OPEN, STYLES};
use crate::options::{Act, Opt};
use crate::rng::Rng;
use crate::rules::{Kind, Rules, SPACES};
use crate::state::{DRAW, MAXP, NONE, State};
use crate::trade::{Deal, bits, tradeable};
use std::sync::Arc;

pub const ROUNDS: usize = 4;
/// Smallest gain in win odds worth shaking hands over.
const EDGE: f32 = 0.004;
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

pub struct Agent {
    pub brain: Brain,
    pub me: usize,
    pub style: usize,
    /// Self-play noise. Zero when playing for real.
    pub explore: f32,
    rng: Rng,
    seen: u16,
    said: Option<Deal>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Features> = std::cell::RefCell::default();
}

/// Win odds for every seat, with any debt settled first.
pub fn value(net: &Net, r: &Rules, s: &State) -> [f32; MAXP] {
    let settled;
    let s = if s.debt.amount > 0 {
        let mut t = *s;
        t.settle(r);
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
        Agent { brain, me, style, explore, rng, seen: u16::MAX, said: None }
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
                for (i, o) in opts.iter().enumerate() {
                    // In training, look at small housekeeping moves only sometimes.
                    let small = matches!(o.act, Act::Mortgage(_) | Act::Unmortgage(_) | Act::Sell { .. });
                    if small && !must && self.explore > 0.0 && self.rng.below(5) != 0 {
                        continue;
                    }
                    let mut v = value(net, r, &o.state)[p];
                    if self.explore > 0.0 {
                        v += self.rng.normal() * self.explore;
                    }
                    if o.act == Act::Hold {
                        v += NUDGE;
                    }
                    if v > best.1 {
                        best = (i, v);
                    }
                }
                best.0
            }
        }
    }

    pub fn propose(&mut self, r: &Rules, s: &State) -> Option<Deal> {
        let me = self.me;
        match self.brain.clone() {
            Brain::Random => None,
            Brain::Bot => bot_propose(r, s, me),
            Brain::Net(net) => {
                if self.seen == s.deeds_version && s.debt.amount == 0 && self.rng.unit() > 0.05 {
                    return None;
                }
                self.seen = s.deeds_version;
                if self.explore > 0.0 && self.rng.unit() < 0.02 {
                    return self.random_deal(r, s);
                }
                let mut others: Vec<usize> = s.players().filter(|&q| q != me).collect();
                if self.explore > 0.0 {
                    self.rng.shuffle(&mut others);
                    others.truncate(2);
                }
                let share = OPEN[self.style / STYLES];
                self.said = self.search(&net, r, s, &others, share);
                self.said
            }
        }
    }

    pub fn respond(&mut self, r: &Rules, s: &State, deal: &Deal, round: usize) -> Reply {
        let me = self.me;
        let deal = deal.from(me);
        match self.brain.clone() {
            Brain::Random => {
                if self.rng.unit() < 0.3 { Reply::Accept } else { Reply::Reject }
            }
            Brain::Bot => {
                if bot_gain(r, s, &deal) > 0.0 { Reply::Accept } else { Reply::Reject }
            }
            Brain::Net(net) => {
                let Some(t) = deal.apply(r, s) else { return Reply::Reject };
                let v0 = value(&net, r, s);
                let v1 = value(&net, r, &t);
                let (mine, theirs) = (v1[me] - v0[me], v1[deal.b] - v0[deal.b]);
                if self.explore > 0.0 && mine > -0.1 && self.rng.unit() < 0.02 {
                    return Reply::Accept;
                }
                let (open, hold) = (OPEN[self.style / STYLES], HOLD[self.style % STYLES]);
                let late = round as f32 / (ROUNDS - 1) as f32;
                let floor = open.max(hold) + (hold - open.max(hold)) * late;
                let joint = mine + theirs;
                if mine > EDGE && mine >= floor * joint {
                    return Reply::Accept;
                }
                if round + 1 >= ROUNDS {
                    return Reply::Reject;
                }
                let same = solve_cash(&net, r, s, &deal, &v0, floor).map(|(d, _)| d);
                let counter = if same.is_none() && round == 0 {
                    self.search(&net, r, s, &[deal.b], floor)
                } else {
                    same
                };
                match counter {
                    Some(d) if self.said != Some(d) => {
                        self.said = Some(d);
                        Reply::Counter(d)
                    }
                    _ => Reply::Reject,
                }
            }
        }
    }

    fn random_deal(&mut self, r: &Rules, s: &State) -> Option<Deal> {
        let me = self.me;
        let others: Vec<usize> = s.players().filter(|&q| q != me).collect();
        let q = others[self.rng.below(others.len())];
        let mut one = |p: usize| {
            let v: Vec<usize> = bits(tradeable(r, s, p)).collect();
            if v.is_empty() { 0 } else { 1 << v[self.rng.below(v.len())] }
        };
        let d = Deal { a: me, b: q, give: one(me), take: one(q), cash: 0 };
        let cash = (self.rng.normal() * 150.0 / 10.0) as i32 * 10;
        let d = Deal { cash, ..d };
        (d.legal(r, s) && d.apply(r, s).is_some()).then_some(d)
    }

    /// Looks for the swap the net says gains the pair the most, then prices it.
    fn search(&mut self, net: &Net, r: &Rules, s: &State, with: &[usize], share: f32) -> Option<Deal> {
        let me = self.me;
        let v0 = value(net, r, s);
        let mine: Vec<usize> = bits(tradeable(r, s, me)).collect();
        let mut top: Vec<(f32, Deal)> = vec![];
        let joint = |d: &Deal| {
            d.apply(r, s).map_or(-1.0, |t| {
                let v = value(net, r, &t);
                v[me] + v[d.b] - v0[me] - v0[d.b]
            })
        };
        for &q in with {
            let theirs: Vec<usize> = bits(tradeable(r, s, q)).collect();
            let base = Deal { a: me, b: q, give: 0, take: 0, cash: 0 };
            let give: Vec<(f32, u64)> =
                mine.iter().map(|&x| (joint(&Deal { give: 1 << x, ..base }), 1 << x)).collect();
            let take: Vec<(f32, u64)> =
                theirs.iter().map(|&x| (joint(&Deal { take: 1 << x, ..base }), 1 << x)).collect();
            let mut pairs: Vec<(f32, u64, u64)> = vec![];
            for &(a, g) in &give {
                for &(b, t) in &take {
                    pairs.push((a + b + self.rng.unit() * 0.005, g, t));
                }
            }
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            top.extend(give.iter().map(|&(j, g)| (j, Deal { give: g, ..base })));
            top.extend(take.iter().map(|&(j, t)| (j, Deal { take: t, ..base })));
            for &(_, give, take) in pairs.iter().take(6) {
                let d = Deal { give, take, ..base };
                top.push((joint(&d), d));
            }
        }
        top.retain(|t| t.0 > 2.0 * EDGE);
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        top.truncate(2);
        let mut best: Option<(f32, Deal)> = None;
        for (mut score, mut d) in top {
            for _ in 0..1 {
                let rest = [(true, tradeable(r, s, me) & !d.give), (false, tradeable(r, s, d.b) & !d.take)];
                let mut better: Option<(f32, Deal)> = None;
                for (own, m) in rest {
                    for x in bits(m) {
                        let mut e = d;
                        if own {
                            e.give |= 1 << x;
                        } else {
                            e.take |= 1 << x;
                        }
                        let j = joint(&e);
                        if j > better.map_or(score + 2.0 * EDGE, |b| b.0) {
                            better = Some((j, e));
                        }
                    }
                }
                match better {
                    Some((j, e)) => (score, d) = (j, e),
                    None => break,
                }
            }
            if let Some((d, gain)) = solve_cash(net, r, s, &d, &v0, share)
                && best.is_none_or(|b| gain > b.0)
            {
                best = Some((gain, d));
            }
        }
        best.map(|b| b.1)
    }
}

/// Finds the cash that leaves `d.a` with `share` of the joint gain.
fn solve_cash(net: &Net, r: &Rules, s: &State, d: &Deal, v0: &[f32; MAXP], share: f32) -> Option<(Deal, f32)> {
    let gains = |cash: i32| {
        let e = Deal { cash, ..*d };
        e.apply(r, s).map(|t| {
            let v = value(net, r, &t);
            (v[d.a] - v0[d.a], v[d.b] - v0[d.b])
        })
    };
    let ok = |cash: i32| gains(cash).filter(|g| g.0 > EDGE && g.1 > EDGE);
    let done = |cash: i32, g: (f32, f32)| (Deal { cash, ..*d }, g.0);
    if !r.allows(crate::rules::TradeItem::Cash) {
        return ok(0).map(|g| done(0, g));
    }
    // The gap to the wanted split is close to linear in cash, so false
    // position lands in a few tries.
    let gap = |g: (f32, f32)| g.0 - share * (g.0 + g.1);
    let (mut lo, mut hi) = (-s.cash[d.b], s.cash[d.a]);
    let (mut x, mut slope) = (0, -0.0003);
    let mut best: Option<(f32, i32, (f32, f32))> = None;
    let mut last: Option<(i32, f32)> = None;
    for _ in 0..4 {
        let Some(g) = gains(x) else { break };
        let e = gap(g);
        if g.0 > EDGE && g.1 > EDGE && best.is_none_or(|b| e.abs() < b.0) {
            best = Some((e.abs(), x, g));
        }
        if e.abs() < 0.003 {
            break;
        }
        if e > 0.0 { lo = lo.max(x) } else { hi = hi.min(x) }
        if let Some((x0, e0)) = last
            && x != x0
        {
            slope = ((e - e0) / (x - x0) as f32).clamp(-0.003, -0.00005);
        }
        last = Some((x, e));
        let next = ((x as f32 - e / slope) as i32).clamp(lo, hi).div_euclid(5) * 5;
        if next == x {
            break;
        }
        x = next;
    }
    best.map(|(_, x, g)| done(x, g))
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
            Act::CashOut => 1e6,
            Act::Buy(sp) | Act::BuyMortgaged(sp) if left >= 100 || completes(r, now, p, sp) => 100.0,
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

fn bot_gain(r: &Rules, s: &State, d: &Deal) -> f32 {
    let (a, b) = (d.a, d.b);
    let get = bot_worth(r, s, a, d.take);
    let lose = bot_worth(r, s, a, d.give);
    let help = bot_worth(r, s, b, d.give) - bits(d.give).filter(|&x| x < SPACES).map(|x| r.board[x].price as f32).sum::<f32>();
    if s.cash[a] - d.cash < 100 && d.cash > 0 {
        return -1.0;
    }
    get - lose - 0.5 * help.max(0.0) - d.cash as f32 - 10.0
}

fn bot_propose(r: &Rules, s: &State, me: usize) -> Option<Deal> {
    let mine = tradeable(r, s, me);
    for g in 0..r.groups.len() {
        let missing: Vec<usize> = r.groups[g].iter().copied().filter(|&i| !s.owns(me, i)).collect();
        if missing.len() != 1 || s.owner[missing[0]] == NONE {
            continue;
        }
        let q = s.owner[missing[0]] as usize;
        let take = 1 << missing[0];
        if tradeable(r, s, q) & take == 0 {
            continue;
        }
        let mut gives: Vec<u64> = vec![0];
        gives.extend(bits(mine).filter(|&x| x < SPACES && r.board[x].group != g).map(|x| 1 << x));
        for give in gives {
            for cash in [0, 100, 200, 300, 500] {
                let d = Deal { a: me, b: q, give, take, cash };
                if d.legal(r, s) && d.apply(r, s).is_some() && bot_gain(r, s, &d) > 0.0 && bot_gain(r, s, &d.flip()) > 0.0 {
                    return Some(d);
                }
            }
        }
    }
    None
}
