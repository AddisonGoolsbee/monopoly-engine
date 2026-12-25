use crate::haggle::{ASKS, Said, TAKE, View, WALK};
use crate::net::{Memory, Net};
use crate::options::{Act, Opt};
use crate::rng::Rng;
use crate::rules::{GROUPS, Kind, Rules, SPACES};
use crate::search::{Ask, Book, best_offer, odds_change, price};
use crate::state::{DRAW, MAXP, NONE, State};
use crate::trade::{Deal, bits, seats, tradeable};
use std::sync::Arc;

/// Smallest gain in win odds worth shaking hands over. The search tries so
/// many deals that small gains are mostly the net being wrong.
pub const EDGE: f32 = 0.01;
/// Smallest gain worth acting on. Below this it's net noise.
const NUDGE: f32 = 0.002;

/// Every share a player can ask for, as moves.
const ASK: u16 = (1 << ASKS.len()) - 1;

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

#[derive(Clone)]
pub struct Agent {
    pub brain: Brain,
    pub me: usize,
    /// Self-play noise. Zero when playing for real.
    pub explore: f32,
    /// How often it does something completely random in training.
    pub wild: f32,
    /// Always or never makes some move, to see what choosing is worth.
    pub habit: Option<Habit>,
    /// Names a winning price whenever there is one, even if it'll look like a trap.
    pub bold: bool,
    /// Leans this player toward stubborn or soft for a whole training game.
    mood: f32,
    /// How far into the game it is, when what gets said should be kept.
    pub clock: Option<usize>,
    pub said: Vec<Said>,
    /// How much the dice have helped so far.
    pub luck: f32,
    /// Things said so far this game, and what to say when it gets to that many.
    pub spoke: usize,
    pub force: Option<(usize, usize)>,
    rng: Rng,
    last: Option<Deal>,
}

thread_local! {
    /// The last two nets asked, latest first.
    static MEMORY: std::cell::RefCell<[Memory; 2]> = std::cell::RefCell::default();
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
    MEMORY.with_borrow_mut(|m| {
        if !m[0].is_for(net, r) {
            m.swap(0, 1);
        }
        net.odds(r, s, &mut m[0])
    })
}

/// `value`, but with everyone else's odds the way they see them, when `net`
/// knows who it's up against.
pub fn guess(net: &Net, r: &Rules, s: &State) -> [f32; MAXP] {
    let mine = value(net, r, s);
    let Some((me, them)) = &net.rival else { return mine };
    let mut v = value(them, r, s);
    v[*me] = mine[*me];
    v
}

/// Win odds after a choice, counting the chance it goes wrong.
pub fn worth(net: &Net, r: &Rules, o: &Opt) -> [f32; MAXP] {
    let v = value(net, r, &o.state);
    let Some(x) = &o.risk else { return v };
    let bad = value(net, r, &x.1);
    std::array::from_fn(|i| v[i] + x.0 * (bad[i] - v[i]))
}

/// `worth` going by what `me` can see.
pub fn worth_to(net: &Net, r: &Rules, o: &Opt, me: usize) -> [f32; MAXP] {
    if !r.variant.hides() {
        return worth(net, r, o);
    }
    let see = |s: &State| r.variant.seen(s, me);
    worth(net, r, &Opt { act: o.act, state: see(&o.state), risk: o.risk.as_ref().map(|x| Box::new((x.0, see(&x.1)))) })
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
        let mood = if explore > 0.0 && rng.unit() < 0.3 { rng.normal() * 1.5 } else { 0.0 };
        Agent { brain, me, explore, wild: if explore > 0.0 { 0.02 } else { 0.0 }, habit: None, bold: false, mood, clock: None, said: vec![], luck: 0.0, spoke: 0, force: None, rng, last: None }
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
                if self.rng.unit() < self.wild {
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
                    let mut v = worth_to(net, r, o, p)[p];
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
                if self.rng.unit() < self.wild {
                    return self.random_deal(r, s);
                }
                if let Some(d) = self.finish(&net, r, s, book, no, None) {
                    self.last = Some(d);
                    return self.last;
                }
                let look = r.variant.looks(s, me);
                let s = &r.variant.seen(s, me);
                let with = s.players().fold(0, |m, p| m | 1 << p) & !no;
                let leads = book.leads(&net, r, &look, me, with);
                let top = leads.first()?;
                let before = guess(&net, r, s);
                let other = book.elsewhere(&net, r, &look, me, top.deal.members());
                let view = View { r, s, me, deal: &top.deal, round: 0, before: &before, bare: &top.odds, terms: None, other };
                let did = self.say(&net, &view, ASK | 1 << WALK);
                let share = *ASKS.get(did)?;
                self.last = best_offer(&Ask { net: &net, r, s, me, share }, &leads);
                self.last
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
                let exact = (round == 0).then(|| self.finish(&net, r, s, book, 0, Some(deal))).flatten();
                let look = r.variant.looks(s, me);
                let s = &r.variant.seen(s, me);
                let Some(t) = deal.apply(r, s) else { return Reply::Reject };
                let who = deal.members();
                let v0 = guess(&net, r, s);
                let mut v1 = guess(&net, r, &t);
                if let Some(d) = exact.filter(|d| d != deal && v1[me] < 1.0) {
                    self.last = Some(d);
                    return Reply::Counter(d);
                }
                v1[me] *= 1.0 - r.variant.catch(r, s, &t, deal, me, v1[me] - v0[me]);
                let mine = v1[me] - v0[me];
                if mine > -0.1 && self.rng.unit() < self.wild {
                    return Reply::Accept;
                }
                let open = ASK | 1 << WALK | ((mine > EDGE) as u16) << TAKE;
                let terms = std::array::from_fn(|p| v1[p] - v0[p]);
                let bare = odds_change(&net, r, s, &v0, &deal.assets()).unwrap_or(terms);
                let other = book.elsewhere(&net, r, &look, me, who);
                let view = View { r, s, me, deal, round: round + 1, before: &v0, bare: &bare, terms: Some(&terms), other };
                let did = self.say(&net, &view, open);
                if did == TAKE {
                    return Reply::Accept;
                }
                let Some(&share) = ASKS.get(did) else { return Reply::Reject };
                let ask = Ask { net: &net, r, s, me, share };
                let counter = match price(&ask, &v0, deal, who, deal.cash.map(|c| c as f32), [0.0003; MAXP]) {
                    None if round == 0 => best_offer(&ask, &book.leads(&net, r, &look, me, who)),
                    same => same.map(|x| x.deal),
                };
                match counter {
                    // Already the best price this player can get.
                    Some(d) if d == *deal && mine > EDGE => Reply::Accept,
                    Some(d) if d != *deal && self.last != Some(d) => {
                        self.last = Some(d);
                        Reply::Counter(d)
                    }
                    _ => Reply::Reject,
                }
            }
        }
    }

    /// A two player deal that leaves this player with the exact cash that wins,
    /// if the other side would like it going by what everyone can see. With
    /// `about`, only what's already on the table with other cash.
    fn finish(&self, net: &Net, r: &Rules, s: &State, book: &mut Book, no: u8, about: Option<&Deal>) -> Option<Deal> {
        let me = self.me;
        let need = r.variant.goal(s, me)? - s.cash[me];
        let table = r.variant.seen(s, MAXP);
        let before = value(net, r, &table);
        let refused = book.refused(s);
        let mut best: Option<(f32, Deal)> = None;
        let mut tried = |deal: Deal, q: usize| {
            let deal = deal.assets();
            if refused.iter().any(|d| d.same_assets(&deal)) {
                return;
            }
            // Whoever gets a mortgaged deed pays interest on it.
            let fees: i32 = bits(deal.moves).filter(|&x| x < SPACES && s.mort[x] && deal.to[x] as usize == me).map(|x| r.variant.interest(r, s, x)).sum();
            let deal = deal.pay(q, me, need + fees);
            let Some(after) = deal.apply(r, &table) else { return };
            let gain = value(net, r, &after)[q] - before[q];
            let trap = if self.bold { 0.0 } else { r.variant.catch(r, &table, &after, &deal, q, gain) };
            let gain = (before[q] + gain) * (1.0 - trap) - before[q];
            if gain > best.map_or(EDGE, |b| b.0) {
                best = Some((gain, deal));
            }
        };
        if let Some(d) = about {
            let who = d.members();
            if who.count_ones() == 2 {
                tried(*d, seats(who).find(|&q| q != me)?);
            }
        } else {
            for q in s.players().filter(|&q| q != me && no >> q & 1 == 0) {
                let (from, to) = if need > 0 { (me, q) } else { (q, me) };
                bits(tradeable(r, s, from)).for_each(|x| tried(Deal::EMPTY.send(x, from, to), q));
            }
        }
        best.map(|b| b.1)
    }

    /// Picks what to say, and keeps it for learning.
    fn say(&mut self, net: &Net, view: &View, open: u16) -> usize {
        let facts = view.facts();
        let (mut did, odds, real) = net.haggler.pick(&facts, open, self.mood, &mut self.rng);
        if let Some((at, instead)) = self.force
            && at == self.spoke
        {
            did = instead;
        }
        self.spoke += 1;
        if let Some(at) = self.clock {
            self.said.push(Said { facts, open, did, odds, real, at, before: view.before[self.me], luck: self.luck, grade: 0.0 });
        }
        did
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
