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

use crate::agent::{EDGE, guess, guesses};
use crate::gpu;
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
    /// And everyone's odds right now.
    fn new(net: &Net, r: &Rules, s: &State) -> (Self, Odds) {
        let mut m = Money { slope: [0.0003; MAXP], purse: s.cash.map(|c| c as f32) };
        let who: Vec<usize> = s.players().collect();
        let ask: Vec<State> = std::iter::once(*s)
            .chain(who.iter().map(|&p| {
                let mut t = *s;
                t.cash[p] += 100;
                t
            }))
            .collect();
        let v = guesses(net, r, &ask);
        let before = v[0];
        for (&p, v) in who.iter().zip(&v[1..]) {
            m.slope[p] = slope((v[p] - before[p]) / 100.0);
        }
        (m, before)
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
        let board = Board { owner: s.owner, built, cards: s.jail_cards, alive: s.alive, debt: s.debt };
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
    let moved = (0..r.groups.len()).fold(p.board.built ^ board.built, |m, g| {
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
    let (money, before) = Money::new(net, r, s);
    // Plans for all of these, in order, with None for ones that can't happen.
    let plans = |deals: &[Deal]| -> Vec<Option<Plan>> {
        let after: Vec<Option<State>> = deals.iter().map(|d| d.apply(r, s)).collect();
        let real: Vec<State> = after.iter().flatten().copied().collect();
        let mut v = guesses(net, r, &real).into_iter();
        deals
            .iter()
            .zip(&after)
            .map(|(&deal, t)| {
                t.as_ref()?;
                let v = v.next().unwrap();
                let who = deal.members();
                let odds = std::array::from_fn(|i| v[i] - before[i]);
                Some(Plan { deal, who, score: money.score(who, &odds), odds, paid: [0.0; MAXP], slope: money.slope })
            })
            .collect()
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
    let mut every: Vec<(Deal, Option<Plan>)> = Vec::with_capacity(128);
    let mut add = |deal: Deal| {
        let (many, to, x) = slot(&deal);
        match known.get(at[many][to][x] as usize).filter(|p| p.deal.same_assets(&deal)) {
            Some(p) => every.push((deal, Some(Plan { score: money.score(p.who, &p.odds), slope: money.slope, ..p.clone() }))),
            None => every.push((deal, None)),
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
    let new: Vec<Deal> = every.iter().filter(|x| x.1.is_none()).map(|x| x.0).collect();
    let mut new = plans(&new).into_iter();
    let small: Vec<Plan> = every.into_iter().filter_map(|x| x.1.or_else(|| new.next().unwrap())).collect();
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
        let mut from: Vec<f32> = vec![];
        while let Some((_, i, j)) = guesses.pop() {
            if tried.len() == effort.tries {
                break;
            }
            let deal = beam[i].deal.and(&small[j].deal);
            if tried.iter().any(|d| d.same_assets(&deal)) {
                continue;
            }
            tried.push(deal);
            from.push(beam[i].score);
        }
        let grown: Vec<Plan> = plans(&tried).into_iter().zip(from).filter_map(|(p, from)| p.filter(|p| p.score > from + WORTH_ADDING)).collect();
        if grown.is_empty() {
            break;
        }
        beam = best(&grown);
        all.extend(grown);
    }
    all.retain(|p| p.each() > EDGE);
    all.sort_by(|a, b| b.each().total_cmp(&a.each()));
    let mut count = [0; MAXP];
    let first = |p: &Plan| {
        let ask = Ask { net, r, s, me: seats(p.who).next().unwrap(), share: 0.5 };
        let mut paid = p.paid;
        step(&mut paid, &off(&ask, p.who, &p.odds), &p.slope, p.who);
        (ask, paid)
    };
    all.truncate(effort.priced);
    // On the GPU, price them all together, even ones there's no room for.
    let mut ready = gpu::on().then(|| {
        let (asks, all): (Vec<Ask>, Vec<Pricing>) = all
            .iter()
            .map(|p| {
                let (ask, paid) = first(p);
                let x = Pricing::new(&ask, &p.deal, p.who, paid, p.slope);
                (ask, x)
            })
            .unzip();
        prices(&asks, &before, all).into_iter()
    });
    for mut p in all {
        let ready = ready.as_mut().map(|x| x.next().unwrap());
        if seats(p.who).all(|q| count[q] >= effort.each) {
            continue;
        }
        let x = ready.unwrap_or_else(|| {
            let (ask, paid) = first(&p);
            price(&ask, &before, &p.deal, p.who, paid, p.slope)
        });
        if let Some(x) = x {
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
    if leads.is_empty() {
        return None;
    }
    let before = guess(a.net, a.r, a.s);
    let asks: Vec<Ask> = leads.iter().map(|_| Ask { ..*a }).collect();
    prices(&asks, &before, leads.iter().map(|p| Pricing::new(a, &p.deal, p.who, p.paid, p.slope)).collect())
        .into_iter()
        .flatten()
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
/// sharing the rest. Nobody is asked to go below the least worth agreeing to.
fn off(a: &Ask, who: u8, odds: &Odds) -> Odds {
    let n = who.count_ones() as f32;
    let total = joint(who, odds);
    let least = (1.2 * EDGE).min(total / n);
    let mine = (a.share * 2.0 / n * total).max(least).min(total - (n - 1.0) * least);
    std::array::from_fn(|i| match who >> i & 1 {
        1 if i == a.me => odds[i] - mine,
        1 => odds[i] - (total - mine) / (n - 1.0),
        _ => 0.0,
    })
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
pub fn price(a: &Ask, before: &Odds, deal: &Deal, who: u8, paid: Odds, worth: Odds) -> Option<Priced> {
    let mut x = Pricing::new(a, deal, who, paid, worth);
    while let Some(t) = x.next(a) {
        x.take(a, before, &guess(a.net, a.r, &t));
    }
    x.best.map(|b| b.1)
}

/// `price` one question at a time, so many deals can be priced side by side.
struct Pricing {
    deal: Deal,
    who: u8,
    paid: Odds,
    worth: Odds,
    purse: [i32; MAXP],
    tries: usize,
    trying: Deal,
    last: Option<(Odds, Odds)>,
    best: Option<(f32, Priced)>,
}

impl Pricing {
    fn new(a: &Ask, deal: &Deal, who: u8, paid: Odds, worth: Odds) -> Self {
        let deal = deal.assets();
        let mut purse = a.s.cash;
        for x in bits(deal.moves).filter(|&x| x < SPACES && a.s.mort[x]) {
            purse[deal.to[x] as usize] -= a.r.board[x].buyback() - a.r.board[x].mortgage;
        }
        Pricing { deal, who, paid, worth, purse, tries: 5, trying: deal, last: None, best: None }
    }

    /// The next position to ask about, if it isn't settled.
    fn next(&mut self, a: &Ask) -> Option<State> {
        if self.tries == 0 {
            return None;
        }
        self.tries -= 1;
        if a.r.allows(TradeItem::Cash) {
            self.trying = cover(&self.deal, self.who, &self.paid, &self.purse);
            // What was really paid, after running out of cash.
            self.paid = self.trying.cash.map(|c| c as f32);
            if self.last.is_some_and(|l| l.0 == self.paid) {
                self.tries = 0;
                return None;
            }
        }
        let t = self.trying.apply(a.r, a.s);
        if t.is_none() {
            self.tries = 0;
        }
        t
    }

    // Odds are close to linear in money, so each player's own slope lands on
    // the split in a few tries.
    fn take(&mut self, a: &Ask, before: &Odds, v: &Odds) {
        let odds: Odds = std::array::from_fn(|i| v[i] - before[i]);
        let (who, total) = (self.who, joint(self.who, &odds));
        let fine = seats(who).all(|p| odds[p] > EDGE);
        let priced = |worth: &Odds| Priced { gain: odds[a.me], deal: self.trying, joint: total, paid: self.paid, slope: *worth };
        if !a.r.allows(TradeItem::Cash) {
            self.tries = 0;
            self.best = fine.then(|| (0.0, priced(&self.worth)));
            return;
        }
        let off = off(a, who, &odds);
        let worst = off.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        if let Some((x0, off0)) = self.last {
            for i in seats(who) {
                if (self.paid[i] - x0[i]).abs() > 1.0 {
                    self.worth[i] = slope((off[i] - off0[i]) / (self.paid[i] - x0[i]));
                }
            }
        }
        if fine && self.best.as_ref().is_none_or(|b| worst < b.0) {
            self.best = Some((worst, Priced { gain: odds[a.me], deal: self.trying, joint: total, paid: self.paid, slope: self.worth }));
        }
        if worst < 0.003 || total < EDGE {
            self.tries = 0;
            return;
        }
        self.last = Some((self.paid, off));
        step(&mut self.paid, &off, &self.worth, who);
    }
}

/// Prices all of these at once.
fn prices(asks: &[Ask], before: &Odds, mut all: Vec<Pricing>) -> Vec<Option<Priced>> {
    loop {
        let (who, ask): (Vec<usize>, Vec<State>) = all.iter_mut().enumerate().filter_map(|(i, x)| x.next(&asks[i]).map(|t| (i, t))).unzip();
        if who.is_empty() {
            return all.into_iter().map(|x| x.best.map(|b| b.1)).collect();
        }
        for (&i, v) in who.iter().zip(guesses(asks[0].net, asks[0].r, &ask)) {
            all[i].take(&asks[i], before, &v);
        }
    }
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

/// What someone should pay `p` for the deed at `sp`, splitting the gain over
/// `alone` evenly. Returns the best smaller gain and the deal, or None if they
/// can't both come out ahead with anyone.
pub fn fee(net: &Net, r: &Rules, s: &State, alone: &Odds, sp: usize, p: usize) -> Option<(f32, Deal)> {
    struct Try {
        q: usize,
        deal: Deal,
        pay: i32,
        best: Option<(f32, i32)>,
        last: Option<(i32, f32)>,
        slope: f32,
        tries: usize,
    }
    let least = (-s.cash[p]).max(0);
    let mut all: Vec<Try> = s
        .players()
        .filter(|&q| q != p)
        .map(|q| Try { q, deal: Deal::EMPTY.send(sp, p, q), pay: r.board[sp].price, best: None, last: None, slope: 0.0006, tries: 3 })
        .collect();
    loop {
        let (who, ask): (Vec<usize>, Vec<State>) = all
            .iter_mut()
            .enumerate()
            .filter_map(|(i, x)| {
                if x.tries == 0 {
                    return None;
                }
                x.tries -= 1;
                let most = s.cash[x.q];
                x.pay = (x.pay + 4) / 5 * 5;
                if x.pay > most {
                    x.pay = most / 5 * 5;
                }
                let t = if x.pay < least || x.last.is_some_and(|l| l.0 == x.pay) { None } else { x.deal.pay(x.q, p, x.pay).apply(r, s) };
                if t.is_none() {
                    x.tries = 0;
                }
                t.map(|t| (i, t))
            })
            .unzip();
        if who.is_empty() {
            break;
        }
        for (&i, v) in who.iter().zip(guesses(net, r, &ask)) {
            let x = &mut all[i];
            let (mine, theirs) = (v[p] - alone[p], v[x.q] - alone[x.q]);
            if mine + theirs < 2.0 * EDGE {
                x.tries = 0;
                continue;
            }
            let gap = theirs - mine;
            if mine.min(theirs) > EDGE && x.best.is_none_or(|b| mine.min(theirs) > b.0) {
                x.best = Some((mine.min(theirs), x.pay));
            }
            if let Some((at, g)) = x.last {
                x.slope = ((g - gap) / (x.pay - at) as f32).clamp(0.0001, 0.006);
            }
            x.last = Some((x.pay, gap));
            x.pay = (x.pay + (gap / x.slope) as i32).max(least);
        }
    }
    let mut best: Option<(f32, Deal)> = None;
    for x in &all {
        if let Some((gain, pay)) = x.best
            && best.as_ref().is_none_or(|b| gain > b.0)
        {
            best = Some((gain, x.deal.pay(x.q, p, pay)));
        }
    }
    best
}
