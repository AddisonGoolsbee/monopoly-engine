//! Finding deals worth offering.
//!
//! With 28 deeds and up to 6 players there are far too many possible deals to
//! try. So: ask the net about every small move once (one asset to one player,
//! or a whole color group to one player), then stack the promising ones into
//! bigger deals, checking only the best guesses with the net at each step.
//!
//! A deal is worth something when the players in it gain win odds between
//! them. Odds add up to 100%, so that gain comes from whoever is left out, and
//! a deal that includes everyone at the table can't have one.

use crate::agent::{EDGE, guess, never};
use crate::net::Net;
use crate::rules::{Rules, SPACES, TradeItem};
use crate::state::{Debt, MAXP, State};
use std::collections::BinaryHeap;
use crate::trade::{ASSETS, CARD0, Deal, bits, seats, tradeable};

/// Deals kept and extended at each step.
const BEAM: usize = 6;
const STEPS: usize = 4;
/// How much a bigger deal has to add to the smaller one it grew from.
const WORTH_ADDING: f32 = 0.005;

/// How hard to look for deals.
#[derive(Clone, Copy)]
pub struct Effort {
    /// Bigger deals checked with the net at each step.
    tries: usize,
    /// Deals priced to see if the players can really pay for them.
    priced: usize,
    /// Of those, how many to keep for each player.
    each: usize,
    /// How many of their best deals a player compares before offering one.
    compare: usize,
    /// Cash change that makes it worth looking again.
    stale: i32,
}

/// One player searching like this wins about 1 point more than with `QUICK`.
pub const FULL: Effort = Effort { tries: 20, priced: 32, each: 5, compare: 4, stale: 200 };

/// For training, where more games are worth more than better deals.
pub const QUICK: Effort = Effort { tries: 10, priced: 16, each: 3, compare: 2, stale: 400 };

/// Small moves far from the last deed that moved keep their old answers for
/// this many searches.
const REUSE: u32 = 5;

type Odds = [f32; MAXP];

#[derive(Clone)]
pub struct Plan {
    pub deal: Deal,
    who: u8,
    /// Change in everyone's odds, before any cash.
    pub odds: Odds,
    /// What the players in it gain between them, less what they can't afford.
    score: f32,
    /// A payment everyone was happy with, and what a dollar was worth to each.
    paid: Odds,
    slope: Odds,
}

impl Plan {
    fn each(&self) -> f32 {
        self.score / self.who.count_ones() as f32
    }
}

/// What a dollar is worth to each player, and how many they have to spend.
struct Money {
    slope: Odds,
    purse: Odds,
}

impl Money {
    fn new(net: &Net, r: &Rules, s: &State, before: &Odds) -> Self {
        let mut m = Money { slope: [0.0003; MAXP], purse: s.cash.map(|c| c as f32) };
        for p in s.players() {
            let mut t = *s;
            t.cash[p] += 100;
            m.slope[p] = slope((guess(net, r, &t)[p] - before[p]) / 100.0);
        }
        m
    }

    /// The gain between them, less whatever the winners can't pay the losers.
    fn score(&self, who: u8, odds: &Odds) -> f32 {
        let (mut total, mut need, mut have, mut worth) = (0.0, 0.0, 0.0, 0.0f32);
        for p in seats(who) {
            total += odds[p];
            let up = odds[p] - EDGE;
            if up < 0.0 {
                need -= up / self.slope[p];
                worth = worth.max(self.slope[p]);
            } else {
                have += (up / self.slope[p]).min(self.purse[p]);
            }
        }
        total - (need - have).max(0.0) * worth
    }
}

fn slope(x: f32) -> f32 {
    x.clamp(0.00005, 0.003)
}

/// Which net found the deals, and whether a debt was due.
type Owner = (usize, bool);

#[derive(PartialEq, Clone)]
struct Board {
    owner: [u8; SPACES],
    built: u16,
    cards: [u8; 2],
    alive: [bool; MAXP],
    debt: Debt,
    locked: u16,
}

#[derive(Clone)]
struct Page {
    of: Owner,
    board: Board,
    cash: [i32; MAXP],
    small: Vec<Plan>,
    good: Vec<Plan>,
    age: u32,
}

/// The good deals on this board, found once and reused until a deed changes
/// hands, a group gets its first house, or somebody's cash moves a lot.
#[derive(Clone)]
pub struct Book {
    pub effort: Effort,
    pages: Vec<Page>,
    refused: Vec<(u32, Deal)>,
}

impl Default for Book {
    fn default() -> Self {
        Book { effort: FULL, pages: vec![], refused: vec![] }
    }
}

impl Book {
    pub fn refuse(&mut self, s: &State, d: &Deal) {
        self.refused.push((s.rolls, d.assets()));
    }

    fn refused(&mut self, s: &State) -> Vec<Deal> {
        let fresh = s.rolls.saturating_sub(2 * s.np as u32);
        self.refused.retain(|x| x.0 > fresh);
        self.refused.iter().map(|x| x.1).collect()
    }

    /// The best couple of deals for `me` with only players in `with`.
    pub fn leads(&mut self, net: &Net, r: &Rules, s: &State, me: usize, with: u8) -> Vec<Plan> {
        let refused = self.refused(s);
        let compare = self.effort.compare;
        self.deals(net, r, s)
            .iter()
            .filter(|p| p.who >> me & 1 == 1 && p.who & !with == 0 && !refused.iter().any(|d| d.same_assets(&p.deal)))
            .take(compare)
            .cloned()
            .collect()
    }

    /// What each side could gain elsewhere: the best gain per player in a deal
    /// for `me` without the others in `who`, and in one for them without `me`.
    pub fn elsewhere(&mut self, net: &Net, r: &Rules, s: &State, me: usize, who: u8) -> [f32; 2] {
        let refused = self.refused(s);
        let (mine, them) = (1u8 << me, who & !(1 << me));
        let good = self.deals(net, r, s);
        [(mine, them), (them, mine)].map(|(has, not)| {
            let p = good.iter().find(|p| p.who & has != 0 && p.who & not == 0 && !refused.iter().any(|d| d.same_assets(&p.deal)));
            p.map_or(0.0, Plan::each)
        })
    }

    fn deals(&mut self, net: &Net, r: &Rules, s: &State) -> &[Plan] {
        let built = (0..r.groups.len()).fold(0, |m, g| m | (s.built(r, g) as u16) << g);
        let board = Board { owner: s.owner, built, cards: s.jail_cards, alive: s.alive, debt: s.debt, locked: s.locked };
        let of = (net as *const Net as usize, s.debt.amount > 0);
        let old = self.pages.iter().position(|p| p.of == of);
        if let Some(i) = old {
            let p = &self.pages[i];
            if p.board == board && (0..MAXP).all(|q| (p.cash[q] - s.cash[q]).abs() < self.effort.stale) {
                return &self.pages[i].good;
            }
        }
        let last = old.map(|i| self.pages.swap_remove(i));
        self.pages.push(find(net, r, s, of, board, last, self.effort));
        &self.pages.last().unwrap().good
    }
}

fn joint(who: u8, odds: &Odds) -> f32 {
    seats(who).map(|p| odds[p]).sum()
}

pub fn odds_change(net: &Net, r: &Rules, s: &State, before: &Odds, d: &Deal) -> Option<Odds> {
    d.apply(r, s).map(|t| {
        let v = guess(net, r, &t);
        std::array::from_fn(|i| v[i] - before[i])
    })
}

/// Answers from the last search that a change elsewhere shouldn't affect much.
fn reusable(r: &Rules, board: &Board, last: Option<Page>) -> (Vec<Plan>, u32) {
    let Some(p) = last.filter(|p| p.age < REUSE && p.board.alive == board.alive && p.board.debt == board.debt) else {
        return (vec![], 0);
    };
    let moved = (0..r.groups.len()).fold(p.board.built ^ board.built | p.board.locked ^ board.locked, |m, g| {
        m | (r.groups[g].iter().any(|&x| p.board.owner[x] != board.owner[x]) as u16) << g
    });
    let mut small = p.small;
    small.retain(|p| bits(p.deal.moves).all(|x| x < CARD0 && moved >> r.board[x].group & 1 == 0));
    (small, p.age + 1)
}

/// Everyone's best deals on this board.
fn find(net: &Net, r: &Rules, s: &State, of: Owner, board: Board, last: Option<Page>, effort: Effort) -> Page {
    let mut page = Page { of, board, cash: s.cash, small: vec![], good: vec![], age: 0 };
    let players: Vec<usize> = s.players().collect();
    let most = (r.trade.max_players as usize).min(players.len() - 1);
    if most < 2 {
        return page;
    }
    let before = guess(net, r, s);
    let money = Money::new(net, r, s, &before);
    let plan = |deal: Deal| {
        let who = deal.members();
        odds_change(net, r, s, &before, &deal).map(|odds| Plan {
            deal,
            who,
            score: money.score(who, &odds),
            odds,
            paid: [0.0; MAXP],
            slope: money.slope,
        })
    };
    let (known, age) = reusable(r, &page.board, last);
    // Where each known one is, by its first asset, who gets it and how many move.
    let mut at = [[[u16::MAX; ASSETS]; MAXP]; 2];
    let slot = |d: &Deal| {
        let x = d.moves.trailing_zeros() as usize;
        ((d.moves.count_ones() > 1) as usize, d.to[x] as usize, x)
    };
    for (i, p) in known.iter().enumerate() {
        let (many, to, x) = slot(&p.deal);
        at[many][to][x] = i as u16;
    }
    let mut small: Vec<Plan> = Vec::with_capacity(128);
    let mut add = |deal: Deal| {
        let (many, to, x) = slot(&deal);
        match known.get(at[many][to][x] as usize).filter(|p| p.deal.same_assets(&deal)) {
            Some(p) => small.push(Plan { score: money.score(p.who, &p.odds), slope: money.slope, ..p.clone() }),
            None => small.extend(plan(deal)),
        }
    };
    let mut open = 0;
    for &p in &players {
        let mine = tradeable(r, s, p);
        open |= mine;
        for x in bits(mine) {
            for &q in players.iter().filter(|&&q| q != p) {
                add(Deal::EMPTY.send(x, p, q));
            }
        }
    }
    for g in &r.groups {
        for &q in &players {
            let deal = g
                .iter()
                .filter(|&&x| open >> x & 1 == 1 && !s.owns(q, x))
                .fold(Deal::EMPTY, |d, &x| d.send(x, s.owner[x] as usize, q));
            if deal.moves.count_ones() > 1 && deal.members().count_ones() as usize <= most {
                add(deal);
            }
        }
    }
    let best = |v: &[Plan]| -> Vec<Plan> {
        let mut top: Vec<usize> = (0..v.len()).collect();
        top.sort_by(|&a, &b| v[b].score.total_cmp(&v[a].score));
        top.into_iter().take(BEAM).map(|i| v[i].clone()).collect()
    };
    let mut beam = best(&small);
    let mut all: Vec<Plan> = small.iter().filter(|p| p.each() > EDGE).cloned().collect();
    for _ in 0..STEPS {
        let mut guesses: Vec<(i32, usize, usize)> = Vec::with_capacity(BEAM * small.len());
        for (i, a) in beam.iter().enumerate() {
            for (j, b) in small.iter().enumerate() {
                let who = a.who | b.who;
                if a.deal.moves & b.deal.moves != 0 || who.count_ones() as usize > most {
                    continue;
                }
                let odds = std::array::from_fn(|p| a.odds[p] + b.odds[p]);
                let guess = money.score(who, &odds);
                if guess >= a.score && guess > 0.0 {
                    // Positive floats sort the same as their bits.
                    guesses.push((guess.to_bits() as i32, i, j));
                }
            }
        }
        // Only the top few get used, so don't sort them all.
        let mut guesses = BinaryHeap::from(guesses);
        let mut tried: Vec<Deal> = vec![];
        let mut grown: Vec<Plan> = vec![];
        while let Some((_, i, j)) = guesses.pop() {
            if tried.len() == effort.tries {
                break;
            }
            let deal = beam[i].deal.and(&small[j].deal);
            if tried.iter().any(|d| d.same_assets(&deal)) {
                continue;
            }
            tried.push(deal);
            grown.extend(plan(deal).filter(|p| p.score > beam[i].score + WORTH_ADDING));
        }
        if grown.is_empty() {
            break;
        }
        beam = best(&grown);
        all.extend(grown);
    }
    all.retain(|p| p.each() > EDGE);
    all.sort_by(|a, b| b.each().total_cmp(&a.each()));
    let mut count = [0; MAXP];
    for mut p in all.into_iter().take(effort.priced) {
        if seats(p.who).all(|q| count[q] >= effort.each) {
            continue;
        }
        let me = seats(p.who).next().unwrap();
        let ask = Ask { net, r, s, me, share: 0.5 };
        let mut paid = p.paid;
        step(&mut paid, &off(&ask, p.who, &p.odds, &[0.0; MAXP]), &p.slope, p.who);
        if let Some(x) = price(&ask, &before, &before, &p.deal, p.who, paid, p.slope) {
            (p.paid, p.slope, p.score) = (x.paid, x.slope, x.joint);
            seats(p.who).for_each(|q| count[q] += 1);
            page.good.push(p);
        }
    }
    page.good.sort_by(|a, b| b.each().total_cmp(&a.each()));
    page.small = small;
    page.age = age;
    page
}

pub struct Ask<'a> {
    pub net: &'a Net,
    pub r: &'a Rules,
    pub s: &'a State,
    pub me: usize,
    /// How much of a two player deal's gain `me` wants. Scaled down for bigger deals.
    pub share: f32,
}

/// The best offer `me` can make out of `leads`, priced.
pub fn best_offer(a: &Ask, leads: &[Plan]) -> Option<Deal> {
    let before = guess(a.net, a.r, a.s);
    leads
        .iter()
        .filter_map(|p| price(a, &before, &never(a.net, a.r, a.s, &p.deal, &before), &p.deal, p.who, p.paid, p.slope))
        .max_by(|a, b| a.gain.total_cmp(&b.gain))
        .map(|p| p.deal)
}

pub struct Priced {
    /// What the asker gains.
    pub gain: f32,
    pub deal: Deal,
    joint: f32,
    paid: Odds,
    slope: Odds,
}

/// How far each player's gain is from the split `me` asks for, with the others
/// sharing the rest. Nobody is asked to go below the least worth agreeing to:
/// a bit more than `floor`, what they gain without this deal.
fn off(a: &Ask, who: u8, odds: &Odds, floor: &Odds) -> Odds {
    let n = who.count_ones() as f32;
    let total = joint(who, odds);
    let spare = (1.2 * EDGE).min((total - joint(who, floor)) / n);
    let least = |i: usize| floor[i] + spare;
    let others = || seats(who).filter(|&i| i != a.me);
    let mine = (a.share * 2.0 / n * total).min(total - others().map(least).sum::<f32>()).max(least(a.me));
    // Whoever's least is above an even part of the rest gets that instead.
    let mut want = [0.0; MAXP];
    let (mut rest, mut left) = (total - mine, who & !(1 << a.me));
    while left != 0 {
        let even = rest / left.count_ones() as f32;
        let Some(i) = seats(left).find(|&i| least(i) > even) else {
            seats(left).for_each(|i| want[i] = even);
            break;
        };
        want[i] = least(i);
        rest -= want[i];
        left &= !(1 << i);
    }
    want[a.me] = mine;
    std::array::from_fn(|i| if who >> i & 1 == 1 { odds[i] - want[i] } else { 0.0 })
}

/// Moves the payments toward the wanted split. They keep adding up to zero.
fn step(paid: &mut Odds, off: &Odds, slope: &Odds, who: u8) {
    for i in seats(who) {
        paid[i] -= off[i] / slope[i];
    }
    let extra: f32 = seats(who).map(|i| paid[i]).sum();
    let give: f32 = seats(who).map(|i| 1.0 / slope[i]).sum();
    for i in seats(who) {
        paid[i] -= extra / slope[i] / give;
    }
}

/// Finds the cash that splits a deal's gain the way `me` wants. Everyone has to
/// come out ahead or it's no deal. `paid` is a first guess at what each player
/// gets, and `slope` at what a dollar is worth to each.
pub fn floors() -> bool {
    static F: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("NOFLOOR").is_err());
    *F
}

pub fn price(a: &Ask, now: &Odds, before: &Odds, deal: &Deal, who: u8, mut paid: Odds, mut worth: Odds) -> Option<Priced> {
    let Ask { net, r, s, me, .. } = *a;
    let deal = deal.assets();
    let floor: Odds = if floors() { std::array::from_fn(|i| now[i] - before[i]) } else { [0.0; MAXP] };
    if !r.allows(TradeItem::Cash) {
        let odds = odds_change(net, r, s, before, &deal)?;
        let ok = seats(who).all(|p| odds[p] > floor[p] + EDGE);
        return ok.then(|| Priced { gain: odds[me], deal, joint: joint(who, &odds), paid, slope: worth });
    }
    let mut purse = s.cash;
    for x in bits(deal.moves).filter(|&x| x < SPACES && s.mort[x]) {
        purse[deal.to[x] as usize] -= r.board[x].buyback() - r.board[x].mortgage;
    }
    let mut last: Option<(Odds, Odds)> = None;
    let mut best: Option<(f32, Priced)> = None;
    // Odds are close to linear in money, so each player's own slope lands on
    // the split in a few tries.
    for _ in 0..5 {
        let d = cover(&deal, who, &paid, &purse);
        // What was really paid, after running out of cash.
        paid = d.cash.map(|c| c as f32);
        if last.is_some_and(|l| l.0 == paid) {
            break;
        }
        let Some(odds) = odds_change(net, r, s, before, &d) else { break };
        let off = off(a, who, &odds, &floor);
        let worst = off.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let total = joint(who, &odds);
        if let Some((x0, off0)) = last {
            for i in seats(who) {
                if (paid[i] - x0[i]).abs() > 1.0 {
                    worth[i] = slope((off[i] - off0[i]) / (paid[i] - x0[i]));
                }
            }
        }
        if seats(who).all(|p| odds[p] > floor[p] + EDGE) && best.as_ref().is_none_or(|b| worst < b.0) {
            best = Some((worst, Priced { gain: odds[me], deal: d, joint: total, paid, slope: worth }));
        }
        if worst < 0.003 || total < joint(who, &floor) + EDGE {
            break;
        }
        last = Some((paid, off));
        step(&mut paid, &off, &worth, who);
    }
    best.map(|b| b.1)
}

/// Turns the wanted payments into ones the players can cover, in steps of $5.
fn cover(deal: &Deal, who: u8, paid: &Odds, purse: &[i32; MAXP]) -> Deal {
    let round = |v: f32| (v / 5.0) as i32 * 5;
    let mut d = *deal;
    let mut pot = 0;
    for p in seats(who).filter(|&p| paid[p] < 0.0) {
        let due = round(-paid[p]).min(purse[p].max(0));
        d.cash[p] = -due;
        pot += due;
    }
    let due: f32 = seats(who).map(|p| paid[p].max(0.0)).sum();
    let top = seats(who).fold(who.trailing_zeros() as usize, |a, b| if paid[b] > paid[a] { b } else { a });
    let mut left = pot;
    for p in seats(who).filter(|&p| paid[p] > 0.0 && p != top) {
        d.cash[p] = round(pot as f32 * paid[p] / due);
        left -= d.cash[p];
    }
    d.cash[top] += left;
    d
}

/// What `q` should pay `p` for the deed in `deal`, splitting the gain over
/// `alone` evenly. Returns the smaller gain and the payment, or None if they
/// can't both come out ahead.
pub fn fee(net: &Net, r: &Rules, s: &State, alone: &Odds, deal: &Deal, p: usize, q: usize) -> Option<(f32, i32)> {
    let (least, most) = ((-s.cash[p]).max(0), s.cash[q]);
    let mut pay = r.board[deal.moves.trailing_zeros() as usize].price;
    let mut best: Option<(f32, i32)> = None;
    let mut last: Option<(i32, f32)> = None;
    let mut slope = 0.0006;
    for _ in 0..3 {
        pay = (pay + 4) / 5 * 5;
        if pay > most {
            pay = most / 5 * 5;
        }
        if pay < least || last.is_some_and(|l| l.0 == pay) {
            break;
        }
        let v = guess(net, r, &deal.pay(q, p, pay).apply(r, s)?);
        let (mine, theirs) = (v[p] - alone[p], v[q] - alone[q]);
        if mine + theirs < 2.0 * EDGE {
            break;
        }
        let gap = theirs - mine;
        if mine.min(theirs) > EDGE && best.is_none_or(|b| mine.min(theirs) > b.0) {
            best = Some((mine.min(theirs), pay));
        }
        if let Some((x, g)) = last {
            slope = ((g - gap) / (pay - x) as f32).clamp(0.0001, 0.006);
        }
        last = Some((pay, gap));
        pay = (pay + (gap / slope) as i32).max(least);
    }
    best
}
