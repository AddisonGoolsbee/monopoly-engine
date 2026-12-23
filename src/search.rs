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

use crate::agent::{EDGE, value};
use crate::net::Net;
use crate::rng::Rng;
use crate::rules::{Rules, SPACES, TradeItem};
use crate::state::{Debt, MAXP, State};
use crate::trade::{Deal, Loan, bits, seats, tradeable};

/// Deals kept and extended at each step.
const BEAM: usize = 8;
/// Bigger deals checked with the net at each step.
const TRIES: usize = 16;
const STEPS: usize = 4;
/// Deals priced to see if the players can really pay for them.
const CHECKED: usize = 40;
const PER_PLAYER: usize = 4;
/// How much a bigger deal has to add to the smaller one it grew from.
const WORTH_ADDING: f32 = 0.004;

/// Cash change that makes it worth looking again.
const STALE: i32 = 400;

type Odds = [f32; MAXP];

#[derive(Clone)]
struct Plan {
    deal: Deal,
    who: u8,
    /// Change in everyone's odds, before any cash.
    odds: Odds,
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
        let mut m = Money { slope: [0.0003; MAXP], purse: [0.0; MAXP] };
        for p in s.players() {
            let mut t = *s;
            t.cash[p] += 100;
            m.slope[p] = ((value(net, r, &t)[p] - before[p]) / 100.0).clamp(0.00005, 0.003);
            let credit = if r.allows(TradeItem::Loan) { r.trade.loan_limit - s.owed_by(p) } else { 0 };
            // An IOU is worth less than cash to whoever takes it.
            m.purse[p] = s.cash[p] as f32 + credit as f32 * 0.4;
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

#[derive(PartialEq)]
struct Board {
    owner: [u8; SPACES],
    built: u16,
    cards: [u8; 2],
    alive: [bool; MAXP],
    debt: Debt,
}

/// Which net found the deals, and whether a debt was due.
type Owner = (usize, bool);

/// The good deals on this board, found once and reused until a deed changes
/// hands, a group gets its first house, or somebody's cash moves a lot.
#[derive(Default)]
pub struct Book {
    /// One per net at the table, and one more for when somebody can't pay.
    pages: Vec<(Owner, Board, [i32; MAXP], Vec<Plan>)>,
    refused: Vec<(u32, Deal)>,
}

impl Book {
    pub fn refuse(&mut self, s: &State, d: &Deal) {
        self.refused.push((s.rolls, d.assets()));
    }

    fn plans(&mut self, net: &Net, r: &Rules, s: &State) -> &[Plan] {
        let built = (0..r.groups.len()).fold(0, |m, g| m | (s.built(r, g) as u16) << g);
        let board = Board { owner: s.owner, built, cards: s.jail_cards, alive: s.alive, debt: s.debt };
        let id = (net as *const Net as usize, s.debt.amount > 0);
        let at = match self.pages.iter().position(|p| p.0 == id) {
            Some(i) if self.pages[i].1 == board && (0..MAXP).all(|p| (self.pages[i].2[p] - s.cash[p]).abs() < STALE) => i,
            old => {
                let page = (id, board, s.cash, find(net, r, s));
                match old {
                    Some(i) => {
                        self.pages[i] = page;
                        i
                    }
                    None => {
                        self.pages.push(page);
                        self.pages.len() - 1
                    }
                }
            }
        };
        &self.pages[at].3
    }
}

fn joint(who: u8, odds: &Odds) -> f32 {
    seats(who).map(|p| odds[p]).sum()
}

fn odds_change(net: &Net, r: &Rules, s: &State, before: &Odds, d: &Deal) -> Option<Odds> {
    d.apply(r, s).map(|t| {
        let v = value(net, r, &t);
        std::array::from_fn(|i| v[i] - before[i])
    })
}

/// Everyone's best deals on this board.
fn find(net: &Net, r: &Rules, s: &State) -> Vec<Plan> {
    let players: Vec<usize> = s.players().collect();
    let most = (r.trade.max_players as usize).min(players.len() - 1);
    if most < 2 {
        return vec![];
    }
    let before = value(net, r, s);
    let money = Money::new(net, r, s, &before);
    let plan = |deal: Deal| {
        let who = deal.members();
        odds_change(net, r, s, &before, &deal).map(|odds| Plan { deal, who, score: money.score(who, &odds), odds, paid: [0.0; MAXP], slope: money.slope })
    };
    let mut small: Vec<Plan> = vec![];
    let mut open = 0;
    for &p in &players {
        let mine = tradeable(r, s, p);
        open |= mine;
        for x in bits(mine) {
            small.extend(players.iter().filter(|&&q| q != p).filter_map(|&q| plan(Deal::EMPTY.send(x, p, q))));
        }
    }
    for g in &r.groups {
        for &q in &players {
            let deal = g
                .iter()
                .filter(|&&x| open >> x & 1 == 1 && !s.owns(q, x))
                .fold(Deal::EMPTY, |d, &x| d.send(x, s.owner[x] as usize, q));
            if deal.moves.count_ones() > 1 && deal.members().count_ones() as usize <= most {
                small.extend(plan(deal));
            }
        }
    }
    let best = |v: &mut Vec<Plan>| v.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut all = small.clone();
    best(&mut all);
    let mut beam: Vec<Plan> = all.iter().take(BEAM).cloned().collect();
    for _ in 0..STEPS {
        let mut guesses: Vec<(f32, usize, usize)> = vec![];
        for (i, a) in beam.iter().enumerate() {
            for (j, b) in small.iter().enumerate() {
                let who = a.who | b.who;
                if a.deal.moves & b.deal.moves != 0 || who.count_ones() as usize > most {
                    continue;
                }
                let odds = std::array::from_fn(|p| a.odds[p] + b.odds[p]);
                guesses.push((money.score(who, &odds), i, j));
            }
        }
        guesses.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut tried: Vec<Deal> = vec![];
        let mut grown: Vec<Plan> = vec![];
        for (_, i, j) in guesses {
            let deal = beam[i].deal.and(&small[j].deal);
            if tried.iter().any(|d| d.same_assets(&deal)) {
                continue;
            }
            tried.push(deal);
            grown.extend(plan(deal).filter(|p| p.score > beam[i].score + WORTH_ADDING));
            if tried.len() == TRIES {
                break;
            }
        }
        if grown.is_empty() {
            break;
        }
        best(&mut grown);
        beam = grown.iter().take(BEAM).cloned().collect();
        all.extend(grown);
    }
    all.retain(|p| p.each() > EDGE);
    all.sort_by(|a, b| b.each().total_cmp(&a.each()));
    let mut count = [0; MAXP];
    let mut good: Vec<Plan> = vec![];
    for mut p in all.into_iter().take(CHECKED) {
        if seats(p.who).all(|q| count[q] >= PER_PLAYER) {
            continue;
        }
        let me = seats(p.who).next().unwrap();
        let ask = Ask { net, r, s, me, share: 0.5, with: p.who };
        if let Some(x) = price(&ask, &before, &p.deal, p.who, None, (p.paid, p.slope)) {
            (p.paid, p.slope, p.score) = (x.paid, x.slope, x.joint);
            seats(p.who).for_each(|q| count[q] += 1);
            good.push(p);
        }
    }
    good.sort_by(|a, b| b.each().total_cmp(&a.each()));
    good
}

pub struct Priced {
    /// What the asker gains.
    pub gain: f32,
    pub deal: Deal,
    joint: f32,
    paid: Odds,
    slope: Odds,
}

pub struct Ask<'a> {
    pub net: &'a Net,
    pub r: &'a Rules,
    pub s: &'a State,
    pub me: usize,
    /// How much of a two player deal's gain `me` wants. Scaled down for bigger deals.
    pub share: f32,
    /// Players the deal may include.
    pub with: u8,
}

/// The best offer `me` can make, priced.
pub fn best_offer(a: &Ask, book: &mut Book, rng: &mut Rng) -> Option<Deal> {
    let Ask { net, r, s, me, with, .. } = *a;
    let before = value(net, r, s);
    let fresh = s.rolls.saturating_sub(2 * s.np as u32);
    book.refused.retain(|x| x.0 > fresh);
    let refused: Vec<Deal> = book.refused.iter().map(|x| x.1).collect();
    let top: Vec<Plan> = book
        .plans(net, r, s)
        .iter()
        .filter(|p| p.who >> me & 1 == 1 && p.who & !with == 0 && !refused.iter().any(|d| d.same_assets(&p.deal)))
        .take(3)
        .cloned()
        .collect();
    let mut best: Option<(f32, Deal)> = None;
    let mut keep = |x: Option<Priced>| {
        if let Some(x) = x
            && best.is_none_or(|b| x.gain > b.0)
        {
            best = Some((x.gain, x.deal));
        }
    };
    for p in &top {
        keep(price(a, &before, &p.deal, p.who, None, (p.paid, p.slope)));
    }
    let broke = s.debt.amount > 0 && s.debt.who as usize == me;
    if r.allows(TradeItem::Loan) && (broke || rng.below(3) == 0) {
        let others: Vec<usize> = seats(with).filter(|&q| q != me).collect();
        if !others.is_empty() {
            let q = others[rng.below(others.len())];
            let short = s.debt.amount - s.cash[me];
            let (from, now) = if broke && short > 0 {
                (me, (short + 9) / 10 * 10)
            } else {
                (if rng.below(2) == 0 { me } else { q }, [100, 200, 400][rng.below(3)])
            };
            let to = me + q - from;
            let guess = now as f32 * 1.2;
            keep(price(a, &before, &Deal::EMPTY, 1 << me | 1 << q, Some((from, to, now)), start(from, to, guess)));
            // The same swap, but the buyer owes instead of paying now.
            if let Some(p) = top.first()
                && p.who.count_ones() == 2
            {
                let other = seats(p.who).find(|&q| q != me).unwrap();
                let (buyer, seller) = if p.odds[me] > p.odds[other] { (me, other) } else { (other, me) };
                let guess = (p.paid[seller] * 1.3).max(100.0);
                keep(price(a, &before, &p.deal, p.who, Some((buyer, seller, 0)), start(buyer, seller, guess)));
            }
        }
    }
    best.map(|b| b.1)
}

fn start(from: usize, to: usize, amount: f32) -> (Odds, Odds) {
    let mut x = [0.0; MAXP];
    (x[from], x[to]) = (-amount, amount);
    (x, [0.0003; MAXP])
}

/// Finds the money that splits a deal's gain the way `me` wants, with the
/// others sharing the rest. Everyone has to come out ahead or it's no deal.
///
/// `loan` is (borrower, lender, cash now): the borrower pays with an IOU.
/// Without it a buyer who runs out of cash owes the rest, if loans are allowed.
/// `from` is a first guess at the payments and what a dollar is worth to each.
pub fn price(a: &Ask, before: &Odds, deal: &Deal, who: u8, loan: Option<(usize, usize, i32)>, from: (Odds, Odds)) -> Option<Priced> {
    let Ask { net, r, s, me, share, .. } = *a;
    let deal = deal.assets();
    let n = who.count_ones() as f32;
    let mine = share * 2.0 / n;
    let want = |i: usize| if i == me { mine } else { (1.0 - mine) / (n - 1.0) };
    if !r.allows(TradeItem::Cash) {
        let odds = odds_change(net, r, s, before, &deal)?;
        let ok = deal.moves != 0 && seats(who).all(|p| odds[p] > EDGE);
        return ok.then(|| Priced { gain: odds[me], deal, joint: joint(who, &odds), paid: from.0, slope: from.1 });
    }
    let mut purse = s.cash;
    for x in bits(deal.moves).filter(|&x| x < SPACES && s.mort[x]) {
        purse[deal.to[x] as usize] -= r.board[x].buyback() - r.board[x].mortgage;
    }
    // What each player is paid. Odds are close to linear in money, so each
    // player's own slope lands on the split in a few tries.
    let (mut x, mut slope) = from;
    let mut last: Option<(Odds, Odds)> = None;
    let mut best: Option<(f32, Priced)> = None;
    for _ in 0..7 {
        let Some(d) = settle_up(r, s, &deal, who, &x, &purse, loan) else { break };
        let Some(odds) = odds_change(net, r, s, before, &d) else { break };
        // What was really paid, after running out of cash and credit.
        for i in seats(who) {
            let iou = d.loan.map_or(0, |l| if l.from == i { -l.amount } else if l.to == i { l.amount } else { 0 });
            x[i] = if loan.is_some() { iou } else { d.cash[i] + iou } as f32;
        }
        let total = joint(who, &odds);
        let off: Odds = std::array::from_fn(|i| if who >> i & 1 == 1 { odds[i] - want(i) * total } else { 0.0 });
        let worst = off.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        if seats(who).all(|p| odds[p] > EDGE) && best.as_ref().is_none_or(|b| worst < b.0) {
            best = Some((worst, Priced { gain: odds[me], deal: d, joint: total, paid: x, slope }));
        }
        if worst < 0.003 {
            break;
        }
        if let Some((x0, off0)) = last {
            for i in seats(who) {
                if (x[i] - x0[i]).abs() > 1.0 {
                    slope[i] = ((off[i] - off0[i]) / (x[i] - x0[i])).clamp(0.00005, 0.003);
                }
            }
        }
        last = Some((x, off));
        for i in seats(who) {
            x[i] -= off[i] / slope[i];
        }
        let extra: f32 = seats(who).map(|i| x[i]).sum();
        let give: f32 = seats(who).map(|i| 1.0 / slope[i]).sum();
        for i in seats(who) {
            x[i] -= extra / slope[i] / give;
        }
        if last.is_some_and(|l| seats(who).all(|i| (l.0[i] - x[i]).abs() < 5.0)) {
            break;
        }
    }
    best.map(|b| b.1)
}

/// Turns the wanted payments into a deal the players can cover.
fn settle_up(r: &Rules, s: &State, deal: &Deal, who: u8, x: &Odds, purse: &[i32; MAXP], loan: Option<(usize, usize, i32)>) -> Option<Deal> {
    let round = |v: f32| (v / 5.0) as i32 * 5;
    let room = |p: usize| r.trade.loan_limit - s.owed_by(p);
    if let Some((from, to, now)) = loan {
        let amount = round(-x[from]).min(room(from));
        return (amount > 0 && now <= purse[to]).then(|| Deal { loan: Some(Loan { from, to, amount }), ..deal.pay(to, from, now) });
    }
    let mut d = *deal;
    let top = seats(who).max_by(|&a, &b| x[a].total_cmp(&x[b]))?;
    let mut paid = 0;
    let mut owed: Option<Loan> = None;
    for p in seats(who).filter(|&p| x[p] < 0.0) {
        let due = round(-x[p]);
        let cash = due.min(purse[p].max(0));
        d.cash[p] = -cash;
        paid += cash;
        let rest = (due - cash).min(room(p)) / 5 * 5;
        if rest > 0 && r.allows(TradeItem::Loan) && owed.is_none_or(|l| rest > l.amount) {
            owed = Some(Loan { from: p, to: top, amount: rest });
        }
    }
    d.loan = owed;
    // Whoever is owed the most takes the IOU as part of their payment.
    let due: f32 = seats(who).filter(|&p| x[p] > 0.0).map(|p| x[p]).sum();
    let iou = owed.map_or(0, |l| l.amount) as f32;
    let cut = |p: usize| if p == top { (x[p] - iou).max(0.0) } else { x[p].max(0.0) };
    let split: f32 = seats(who).map(cut).sum();
    let mut left = paid;
    if due > 0.0 && split > 0.0 {
        for p in seats(who).filter(|&p| x[p] > 0.0 && p != top) {
            let got = round(paid as f32 * cut(p) / split);
            d.cash[p] = got;
            left -= got;
        }
    }
    d.cash[top] += left;
    Some(d)
}
