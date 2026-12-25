//! How players haggle. A second, small net picks what to do each time a player
//! opens or answers: take it, walk away, or ask for some share of the gain.
//!
//! It sees the facts below and gets graded only on how the game turns out
//! afterwards, compared to the odds the player had before speaking. The odds
//! right after a deal are never the grade, or players would just learn to
//! agree with what the main net already thinks everyone deserves.

use crate::net::Adam;
use crate::rng::Rng;
use crate::rules::{Kind, Rules, SPACES};
use crate::state::{MAXP, State};
use crate::trade::{Deal, bits, seats};

/// Shares of a two player deal's gain a player can ask for.
pub const ASKS: [f32; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
pub const TAKE: usize = ASKS.len();
pub const WALK: usize = TAKE + 1;
pub const MOVES: usize = WALK + 1;
pub const OLD_FACTS: usize = 34;
pub const FACTS: usize = 36;
pub const HIDDEN: usize = 32;
const B1: usize = FACTS * HIDDEN;
const W2: usize = B1 + HIDDEN;
const B2: usize = W2 + HIDDEN * MOVES;
pub const WEIGHTS: usize = B2 + MOVES;
pub const OLD_WEIGHTS: usize = WEIGHTS - (FACTS - OLD_FACTS) * HIDDEN;

pub type Facts = [f32; FACTS];

/// One thing said, kept for learning.
#[derive(Clone)]
pub struct Said {
    pub facts: Facts,
    /// Moves that were possible, one bit each.
    pub open: u16,
    pub did: usize,
    /// How likely the net was to say it, and how likely it really was with
    /// training's odd moods mixed in.
    pub odds: f32,
    pub real: f32,
    /// Positions seen in the game by then, and the player's win odds.
    pub at: usize,
    pub before: f32,
    /// How much the dice had helped the player by then.
    pub luck: f32,
    /// How it turned out compared to `before`. Filled in after the game.
    pub grade: f32,
}

/// The table as one player sees it while a deal is on it.
pub struct View<'a> {
    pub r: &'a Rules,
    pub s: &'a State,
    pub me: usize,
    pub deal: &'a Deal,
    /// 0 for an opening, then counted from 1.
    pub round: usize,
    pub before: &'a [f32; MAXP],
    /// Everyone's odds if this deal never happens. Gains count from here.
    pub never: &'a [f32; MAXP],
    /// Change in odds with no cash, and with the terms on the table.
    pub bare: &'a [f32; MAXP],
    pub terms: Option<&'a [f32; MAXP]>,
    /// Best gain per player in a deal without the others, and theirs without me.
    pub other: [f32; 2],
}

impl View<'_> {
    pub fn facts(&self) -> Facts {
        let View { r, s, me, deal, .. } = *self;
        let who = deal.members();
        let them = who & !(1 << me);
        let n = them.count_ones() as f32;
        let mean = |f: &dyn Fn(usize) -> f32| seats(them).map(f).sum::<f32>() / n;
        let sum = |o: &[f32; MAXP]| (o[me], seats(them).map(|q| o[q]).sum::<f32>());
        let bare = sum(self.bare);
        let (mine, theirs) = self.terms.map_or((0.0, 0.0), sum);
        let out = s.players().filter(|&q| who >> q & 1 == 0).map(|q| self.before[q]).fold(0.0, f32::max);
        // For the sets this finishes: how many, and what share I and they had.
        let mut done = [[0.0f32; 3]; 2];
        let mut parts = [0.0f32; 2];
        let mut seen = 0u32;
        for x in bits(deal.moves).filter(|&x| x < SPACES) {
            let (g, to) = (r.board[x].group, deal.to[x] as usize);
            parts[(to != me) as usize] += r.board[x].price as f32 / 400.0;
            let all = &r.groups[g];
            if seen >> g & 1 == 1 || r.board[x].kind != Kind::Street || !all.iter().all(|&y| if deal.moves >> y & 1 == 1 { deal.to[y] as usize == to } else { s.owns(to, y) }) {
                continue;
            }
            seen |= 1 << g;
            let d = &mut done[(to != me) as usize];
            d[0] += 1.0;
            d[1] += s.in_group(r, me, g) as f32 / all.len() as f32;
            d[2] += seats(them).map(|q| s.in_group(r, q, g)).sum::<usize>() as f32 / all.len() as f32;
        }
        let sets = |p: usize| (0..r.groups.len()).filter(|&g| r.board[r.groups[g][0]].kind == Kind::Street && s.has_set(r, p, g)).count() as f32;
        let yes = |b: bool| b as u8 as f32;
        let owes = |p: usize| yes(s.debt.amount > 0 && s.debt.who as usize == p);
        let split = mine + theirs;
        [
            yes(self.round == 0),
            self.round.min(4) as f32 / 4.0,
            yes(n == 2.0),
            yes(n > 2.0),
            s.players().count() as f32 / 4.0,
            self.before[me] * 2.0,
            mean(&|q| self.before[q]) * 2.0,
            out * 2.0,
            bare.0 * 5.0,
            bare.1 * 5.0,
            (bare.0 + bare.1) * 10.0,
            mine * 10.0,
            theirs * 10.0,
            if split > 0.0 { (mine / split).clamp(-1.0, 2.0) } else { 0.0 },
            (s.cash[me] as f32 / 1000.0).min(3.0),
            mean(&|q| (s.cash[q] as f32 / 1000.0).min(3.0)),
            (s.rolls as f32 / 200.0).min(2.0),
            r.board.iter().zip(&s.owner).filter(|(b, o)| b.ownable() && **o as usize >= MAXP).count() as f32 / 28.0,
            done[0][0],
            done[0][1],
            done[0][2],
            done[1][0],
            done[1][1],
            done[1][2],
            parts[0],
            parts[1],
            sets(me),
            mean(&sets),
            self.other[0] * 10.0,
            self.other[1] * 10.0,
            owes(me),
            seats(them).map(owes).sum(),
            yes(s.next as usize == me),
            seats(them).map(|q| yes(s.next as usize == q)).sum(),
            (self.before[me] - self.never[me]) * 10.0,
            seats(them).map(|q| self.before[q] - self.never[q]).sum::<f32>() * 10.0,
        ]
    }
}

#[derive(Clone)]
pub struct Haggler {
    pub w: Vec<f32>,
}

/// Odds of each move that's open.
fn softmax(z: &[f32; MOVES], open: u16) -> [f32; MOVES] {
    let top = (0..MOVES).filter(|m| open >> m & 1 == 1).map(|m| z[m]).fold(f32::NEG_INFINITY, f32::max);
    let e: [f32; MOVES] = std::array::from_fn(|m| if open >> m & 1 == 1 { (z[m] - top).exp() } else { 0.0 });
    let total: f32 = e.iter().sum();
    e.map(|x| x / total)
}

impl Haggler {
    pub fn new(rng: &mut Rng) -> Self {
        let mut w = vec![0.0; WEIGHTS];
        w[..B1].iter_mut().for_each(|x| *x = rng.normal() * 0.2);
        w[W2..B2].iter_mut().for_each(|x| *x = rng.normal() * 0.02);
        Haggler { w }
    }

    fn run(&self, f: &Facts) -> ([f32; HIDDEN], [f32; MOVES]) {
        let mut h: [f32; HIDDEN] = self.w[B1..W2].try_into().unwrap();
        for (x, row) in f.iter().zip(self.w[..B1].chunks_exact(HIDDEN)) {
            h.iter_mut().zip(row).for_each(|(h, w)| *h += x * w);
        }
        let mut z: [f32; MOVES] = self.w[B2..].try_into().unwrap();
        for (h, row) in h.iter_mut().zip(self.w[W2..B2].chunks_exact(MOVES)) {
            *h = h.max(0.0);
            z.iter_mut().zip(row).for_each(|(z, w)| *z += *h * w);
        }
        (h, z)
    }

    pub fn odds(&self, f: &Facts, open: u16) -> [f32; MOVES] {
        softmax(&self.run(f).1, open)
    }

    /// Picks a move. `mood` leans a player toward asking for more and saying
    /// yes less, so training also sees how stubbornness and softness pay.
    /// Returns the move, its odds, and its odds with the mood.
    pub fn pick(&self, f: &Facts, open: u16, mood: f32, rng: &mut Rng) -> (usize, f32, f32) {
        let mut z = self.run(f).1;
        let plain = softmax(&z, open);
        for (z, ask) in z.iter_mut().zip(ASKS) {
            *z += mood * (ask - 0.5) * 3.0;
        }
        z[TAKE] -= mood;
        let p = softmax(&z, open);
        let mut x = rng.unit();
        let mut did = 0;
        for m in (0..MOVES).filter(|&m| p[m] > 0.0) {
            did = m;
            x -= p[m];
            if x < 0.0 {
                break;
            }
        }
        (did, plain[did], p[did])
    }

    /// Adds the gradient that makes well graded moves likelier, within limits on
    /// how far one round of learning goes (PPO), and keeps players a bit varied.
    fn backward(&self, x: &Said, grade: f32, spread: f32, g: &mut [f32]) {
        let (h, z) = self.run(&x.facts);
        let p = softmax(&z, x.open);
        let ratio = p[x.did] / x.odds;
        let fair = (x.odds / x.real).min(2.0);
        let push = if (grade > 0.0 && ratio > 1.2) || (grade < 0.0 && ratio < 0.8) { 0.0 } else { fair * ratio * grade };
        let mess: f32 = -p.iter().filter(|&&p| p > 0.0).map(|p| p * p.max(1e-9).ln()).sum::<f32>();
        let dz: [f32; MOVES] = std::array::from_fn(|m| {
            if x.open >> m & 1 == 0 {
                return 0.0;
            }
            let toward = (m == x.did) as u8 as f32 - p[m];
            -push * toward + spread * p[m] * (p[m].max(1e-9).ln() + mess)
        });
        let mut dh = [0.0; HIDDEN];
        for (k, (row, gr)) in self.w[W2..B2].chunks_exact(MOVES).zip(g[W2..B2].chunks_exact_mut(MOVES)).enumerate() {
            if h[k] > 0.0 {
                for m in 0..MOVES {
                    gr[m] += h[k] * dz[m];
                    dh[k] += row[m] * dz[m];
                }
            }
        }
        g[B2..].iter_mut().zip(dz).for_each(|(g, d)| *g += d);
        g[B1..W2].iter_mut().zip(dh).for_each(|(g, d)| *g += d);
        for (x, row) in x.facts.iter().zip(g[..B1].chunks_exact_mut(HIDDEN)) {
            row.iter_mut().zip(dh).for_each(|(g, d)| *g += x * d);
        }
    }

    /// Learns from everything said in the last batch of games.
    pub fn learn(&mut self, adam: &mut Adam, said: &[Said], lr: f32, spread: f32, rng: &mut Rng) {
        const BATCH: usize = 2048;
        const PASSES: usize = 3;
        let n = said.len() as f32;
        let mean = said.iter().map(|x| x.grade).sum::<f32>() / n;
        let sd = (said.iter().map(|x| (x.grade - mean).powi(2)).sum::<f32>() / n).sqrt().max(1e-3);
        let mut order: Vec<usize> = (0..said.len()).collect();
        let mut g = vec![0.0; WEIGHTS];
        for _ in 0..PASSES {
            rng.shuffle(&mut order);
            for batch in order.chunks_exact(BATCH) {
                g.fill(0.0);
                for &i in batch {
                    self.backward(&said[i], (said[i].grade - mean) / sd, spread, &mut g);
                }
                g.iter_mut().for_each(|x| *x /= BATCH as f32);
                adam.step(&mut self.w, &g, lr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(rng: &mut Rng, net: &Haggler) -> Said {
        let facts = std::array::from_fn(|_| rng.normal());
        let (did, odds, real) = net.pick(&facts, (1 << MOVES) - 1, rng.normal(), rng);
        Said { facts, open: (1 << MOVES) - 1, did, odds, real, at: 0, before: 0.0, luck: 0.0, grade: 0.0 }
    }

    /// The gradient against a plain numeric one.
    #[test]
    fn gradient_is_right() {
        let mut rng = Rng::new(4);
        let mut net = Haggler::new(&mut rng);
        net.w[W2..].iter_mut().for_each(|x| *x = rng.normal() * 0.3);
        let x = said(&mut rng, &net);
        let loss = |net: &Haggler| {
            let p = net.odds(&x.facts, x.open);
            let mess: f32 = -p.iter().map(|p| p * p.ln()).sum::<f32>();
            -(x.odds / x.real).min(2.0) * p[x.did] / x.odds * 0.7 - 0.1 * mess
        };
        let mut g = vec![0.0; WEIGHTS];
        net.backward(&x, 0.7, 0.1, &mut g);
        let on = |net: &Haggler| net.run(&x.facts).0.map(|h| h > 0.0);
        for i in 0..WEIGHTS {
            let (mut a, mut b) = (net.clone(), net.clone());
            a.w[i] += 2e-3;
            b.w[i] -= 2e-3;
            // A numeric slope means nothing across a kink.
            if on(&a) != on(&b) {
                continue;
            }
            let slow = (loss(&a) - loss(&b)) / 4e-3;
            assert!((slow - g[i]).abs() < 3e-3, "{i}: {slow} vs {}", g[i]);
        }
    }

    /// Paid for asking high in one situation and taking it in the other, buried
    /// in as much luck as a real game has.
    #[test]
    fn learns_when_to_hold_out() {
        let mut rng = Rng::new(5);
        let mut net = Haggler::new(&mut rng);
        let mut adam = Adam::new(WEIGHTS);
        for _ in 0..60 {
            let batch: Vec<Said> = (0..8192)
                .map(|_| {
                    let mut x = said(&mut rng, &net);
                    let good = if x.facts[0] > 0.0 { x.did == 8 } else { x.did == TAKE };
                    x.grade = good as u8 as f32 * 0.05 + rng.normal() * 0.4;
                    x
                })
                .collect();
            net.learn(&mut adam, &batch, 0.002, 0.002, &mut rng);
        }
        let mut f = [0.0; FACTS];
        f[0] = 1.5;
        let hold = net.odds(&f, (1 << MOVES) - 1)[8];
        f[0] = -1.5;
        let take = net.odds(&f, (1 << MOVES) - 1)[TAKE];
        assert!(hold > 0.4 && take > 0.4, "{hold} {take}");
    }
}
