use crate::rules::{GROUPS, Rules, SPACES};
use crate::state::{MAXP, NONE, State};
use crate::variant::Totals;

const SCALARS: usize = 28;
const POS: usize = SCALARS;
const OWN: usize = POS + SPACES;
const MORT: usize = OWN + SPACES;
const LEVEL: usize = MORT + SPACES;
const GROUP: usize = LEVEL + SPACES * 5;
const PER_GROUP: usize = 7;
/// Room for a variant's own facts. Zero in a normal game.
const OTHER: usize = GROUP + GROUPS * PER_GROUP;
pub const EXTRA: usize = 10;
pub const INPUTS: usize = OTHER + EXTRA;
const MAX_ACTIVE: usize = 256;

/// Sparse inputs for one player. Every player goes through the same weights.
#[derive(Clone, Copy)]
pub struct Active {
    pub n: usize,
    pub at: [u16; MAX_ACTIVE],
    pub val: [f32; MAX_ACTIVE],
}

impl Active {
    fn new() -> Self {
        Active { n: 0, at: [0; MAX_ACTIVE], val: [0.0; MAX_ACTIVE] }
    }
    /// Zeros are dropped. No branch, since which ones are zero is hard to guess.
    #[inline(always)]
    fn push(&mut self, at: usize, val: f32) {
        let n = self.n & (MAX_ACTIVE - 1);
        self.at[n] = at as u16;
        self.val[n] = val;
        self.n = n + (val != 0.0) as usize;
    }
}

pub struct Features {
    pub alive: [bool; MAXP],
    pub of: [Active; MAXP],
}

impl Default for Features {
    fn default() -> Self {
        Features { alive: [false; MAXP], of: [Active::new(); MAXP] }
    }
}

const TWO_DICE: [f32; 13] = {
    let mut p = [0.0; 13];
    let mut i = 2;
    while i <= 12 {
        p[i] = (6 - if i > 7 { i - 7 } else { 7 - i }) as f32 / 36.0;
        i += 1;
    }
    p
};

/// Only facts read off the board and the rules: no opinion on what is good.
/// Rents and landing odds come from the rules, so they follow a rule change.
pub fn extract(r: &Rules, s: &State, f: &mut Features) {
    f.alive = s.alive;
    for a in &mut f.of {
        a.n = 0;
    }
    let n = s.np as usize;
    let mut rent = [0i32; SPACES];
    let mut income = [0f32; MAXP];
    let mut deeds = [0f32; MAXP];
    let mut raise = [0i32; MAXP];
    let mut worth = [0i32; MAXP];
    let mut held = [[0u8; GROUPS]; MAXP];
    let mut free = [0u8; GROUPS];
    let mut left = 0.0;
    for &sp in &r.deeds {
        let g = r.board[sp].group;
        match s.owner[sp] {
            NONE => {
                free[g] += 1;
                left += 1.0;
            }
            o => held[o as usize][g] += 1,
        }
    }
    for &sp in &r.deeds {
        let x = &mut rent[sp];
        let o = s.owner[sp];
        if o == NONE {
            continue;
        }
        let o = o as usize;
        let b = &r.board[sp];
        *x = s.rent_with(r, sp, 7, held[o][b.group] as usize);
        income[o] += *x as f32 * r.landing[sp];
        deeds[o] += 1.0;
        raise[o] += s.level[sp] as i32 * b.house / 2 + if s.mort[sp] { 0 } else { b.mortgage };
        worth[o] += b.price + s.level[sp] as i32 * b.house;
    }
    for p in s.players() {
        worth[p] += s.cash[p];
    }
    let alive = s.players().count() as f32;
    let total: f32 = income.iter().sum();
    let mut lead = (0, 0, 0);
    for p in s.players() {
        if worth[p] > lead.1 {
            lead = (p, worth[p], lead.1);
        } else {
            lead.2 = lead.2.max(worth[p]);
        }
    }
    let mut owed = [[0f32; MAXP]; MAXP];
    let mut collects = [true; MAXP];
    for p in s.players() {
        collects[p] = r.variant.collects(s, p);
    }
    for p in s.players() {
        let (mut exp, mut worst, mut short, mut bust) = (0.0, 0, 0.0, 0.0);
        let mut pot = 0.0;
        let leave = if s.jail[p] > 0 { 1.0 / 6.0 } else { 1.0 };
        let to_parking = (r.parking + SPACES - s.pos[p] as usize) % SPACES;
        if to_parking <= 12 {
            pot = TWO_DICE[to_parking] * leave * s.pot as f32 / 50.0;
        }
        for d in 2..=12 {
            let mut sp = s.pos[p] as usize + d;
            if sp >= SPACES {
                sp -= SPACES;
            }
            let o = s.owner[sp];
            if rent[sp] == 0 || o as usize == p || !collects[o as usize] {
                continue;
            }
            let odds = TWO_DICE[d] * leave;
            exp += odds * rent[sp] as f32;
            owed[p][o as usize] += odds * rent[sp] as f32;
            worst = worst.max(rent[sp]);
            if rent[sp] > s.cash[p] {
                short += odds;
            }
            if rent[sp] > s.cash[p] + raise[p] {
                bust += odds;
            }
        }
        let a = &mut f.of[p];
        let cash = s.cash[p] as f32;
        let best_other = if p == lead.0 { lead.2 } else { lead.1 };
        let rivals = total - income[p];
        a.push(0, 1.0);
        a.push(1, (cash / 1000.0).min(6.0));
        a.push(2, (cash / 100.0).min(1.0));
        a.push(3, (cash / 300.0).min(1.0));
        a.push(4, (cash / 800.0).min(1.0));
        a.push(5, pot);
        a.push(6, s.rolls as f32 / r.max_rolls as f32);
        a.push(7, worth[p] as f32 / 3000.0);
        a.push(8, raise[p] as f32 / 1500.0);
        a.push(9, (worth[p] - best_other) as f32 / 2000.0);
        a.push(10, exp / 150.0);
        a.push(11, worst as f32 / 1000.0);
        a.push(12, short);
        a.push(13, bust * 3.0);
        a.push(14, income[p] * (alive - 1.0) / 100.0);
        a.push(15, rivals / 100.0);
        a.push(16, deeds[p] / 8.0);
        a.push(17, left / 28.0);
        a.push(18, (s.jail[p] > 0) as u8 as f32);
        a.push(19, s.jail[p] as f32 / 3.0);
        a.push(20, s.jail_cards.iter().filter(|&&c| c == p as u8).count() as f32);
        a.push(21, s.pot as f32 / 500.0);
        a.push(22 + ((p + n - s.next as usize) % n).min(4), 1.0);
        a.push(POS + s.pos[p] as usize, 1.0);
        for g in 0..r.groups.len() {
            let mine = held[p][g] as usize;
            if mine > 0 {
                let at = GROUP + g * PER_GROUP;
                a.push(at + mine.min(4) - 1, 1.0);
                if mine == r.groups[g].len() {
                    a.push(at + 4, 1.0);
                } else if free[g] == 0 {
                    a.push(at + 5, 1.0);
                } else {
                    a.push(at + 6, 1.0);
                }
            }
        }
    }
    for &sp in &r.deeds {
        if s.owner[sp] == NONE {
            continue;
        }
        let a = &mut f.of[s.owner[sp] as usize];
        a.push(if s.mort[sp] { MORT } else { OWN } + sp, 1.0);
        for l in 0..s.level[sp] as usize {
            a.push(LEVEL + sp * 5 + l, 1.0);
        }
    }
    let mut extra = [[0.0; EXTRA]; MAXP];
    if r.variant.facts(r, s, &Totals { worth, raise }, &mut extra) {
        for p in s.players() {
            for (i, x) in extra[p].into_iter().enumerate() {
                f.of[p].push(OTHER + i, x);
            }
        }
    }
    for p in s.players() {
        let due: f32 = s.players().map(|q| owed[q][p]).sum();
        f.of[p].push(27, due / 150.0);
    }
}
