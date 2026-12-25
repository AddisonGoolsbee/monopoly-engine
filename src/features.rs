use crate::rules::{GROUPS, Rules, SPACES};
use crate::state::{MAXP, NONE, State};
use crate::variant::{Totals, Walk};

pub const SCALARS: usize = 28;
const POS: usize = SCALARS;
const OWN: usize = POS + SPACES;
const MORT: usize = OWN + SPACES;
const LEVEL: usize = MORT + SPACES;
const GROUP: usize = LEVEL + SPACES * 5;
const PER_GROUP: usize = 7;
/// Room for a variant's own facts. Zero in a normal game.
pub const OTHER: usize = GROUP + GROUPS * PER_GROUP;
pub const EXTRA: usize = 58;
/// The first few, always added up. The rest are skipped when they're all zero.
pub const FEW: usize = 10;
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

/// Spaces one roll can reach, from 2 ahead to 12, and one more to fill a vector.
const REACH: usize = 12;
/// Odds of rolling 2 to 12, then a zero.
const ROLL: [f32; REACH] = {
    let mut p = [0.0; REACH];
    let mut i = 0;
    while i < 11 {
        p[i] = (6 - if i > 5 { i - 5 } else { 5 - i }) as f32 / 36.0;
        i += 1;
    }
    p
};
/// Odds of rolling 1 to 6 with one die.
const ONE_DIE: [f32; REACH] = {
    let mut p = [0.0; REACH];
    let mut i = 0;
    while i < 6 {
        p[i] = 1.0 / 6.0;
        i += 1;
    }
    p
};
/// The board with its start repeated, so a roll never has to wrap around.
const LOOP: usize = SPACES + REACH + 2;

/// Everything that only depends on who has which deeds and houses, by group.
/// Most positions a player thinks about change one or two groups, so the rest
/// is kept from the last one.
#[derive(Clone)]
pub struct Board {
    owner: [u8; SPACES],
    level: [u8; SPACES],
    mort: [u8; SPACES],
    parts: [Part; GROUPS],
    rent: [f32; LOOP],
    owns: [i32; LOOP],
    /// All the parts added up.
    all: Part,
}

/// The most spaces in one color group.
pub const GROUP_MOST: usize = 4;
pub type Dues = [f32; GROUP_MOST];

/// Totals by player. Whole numbers, so swapping a group's old share for its new
/// one never drifts. Two spare seats fill the vectors.
#[derive(Clone, Copy, Default)]
pub struct Part {
    /// Expected rent from one roll, in `CENTS`.
    income: [i32; 8],
    deeds: [i32; 8],
    raise: [i32; 8],
    worth: [i32; 8],
    houses: [i32; 8],
    pawned: [i32; 8],
    free: i32,
}
const CENTS: f32 = 65536.0;

impl Part {
    pub const NONE: Part = Part { income: [0; 8], deeds: [0; 8], raise: [0; 8], worth: [0; 8], houses: [0; 8], pawned: [0; 8], free: 0 };

    fn swap(&mut self, old: &Part, new: &Part) {
        let f = |a: &mut [i32; 8], b: &[i32; 8], c: &[i32; 8]| *a = std::array::from_fn(|p| a[p] - b[p] + c[p]);
        f(&mut self.income, &old.income, &new.income);
        f(&mut self.deeds, &old.deeds, &new.deeds);
        f(&mut self.raise, &old.raise, &new.raise);
        f(&mut self.worth, &old.worth, &new.worth);
        f(&mut self.houses, &old.houses, &new.houses);
        f(&mut self.pawned, &old.pawned, &new.pawned);
        self.free += new.free - old.free;
    }
}

/// Which spaces differ, one bit each.
fn changed(a: &[u8; SPACES], b: &[u8; SPACES]) -> u64 {
    let mut m = 0;
    for (i, (a, b)) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).enumerate() {
        let mut x = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
        while x != 0 {
            let k = x.trailing_zeros() / 8;
            m |= 1 << (i * 8 + k as usize);
            x &= !(0xFF << (k * 8));
        }
    }
    m
}

impl Default for Board {
    /// Matches no real position, so the first `update` does every group.
    fn default() -> Self {
        Board { owner: [NONE - 1; SPACES], level: [0; SPACES], mort: [0; SPACES], parts: [Part::default(); GROUPS], rent: [0.0; LOOP], owns: [-1; LOOP], all: Part::default() }
    }
}

impl Board {
    /// Catches up with `s`. Returns the groups that changed, one bit each.
    pub fn update(&mut self, r: &Rules, s: &State) -> u32 {
        let joins = r.variant.joins(r, s);
        self.update_with(r, s, joins, |g| Self::part(r, s, g, joins))
    }

    /// `update` with somewhere else to get a group's totals and rents from.
    pub fn update_with(&mut self, r: &Rules, s: &State, joins: u64, mut part: impl FnMut(usize) -> (Part, Dues)) -> u32 {
        let mort = s.mort.map(|x| x as u8);
        let level = if joins == 0 { s.level } else { std::array::from_fn(|i| s.level[i] | ((joins >> i & 1) as u8) << 3) };
        let mut spaces = changed(&self.owner, &s.owner) | changed(&self.level, &level) | changed(&self.mort, &mort);
        if spaces == 0 {
            return 0;
        }
        (self.owner, self.level, self.mort) = (s.owner, level, mort);
        let mut groups = 0u32;
        while spaces != 0 {
            let sp = spaces.trailing_zeros() as usize;
            spaces &= spaces - 1;
            if r.board[sp].ownable() {
                groups |= 1 << r.board[sp].group;
            }
        }
        for g in (0..r.groups.len()).filter(|g| groups >> g & 1 == 1) {
            let (new, dues) = part(g);
            for (&sp, due) in r.groups[g].iter().zip(dues) {
                let o = s.owner[sp] as usize;
                for at in [sp, sp + SPACES] {
                    if at < LOOP {
                        self.rent[at] = due;
                        self.owns[at] = if o < MAXP { o as i32 } else { -1 };
                    }
                }
            }
            self.all.swap(&self.parts[g], &new);
            self.parts[g] = new;
        }
        groups
    }

    /// A group's totals, and the rent on each of its spaces.
    pub fn part(r: &Rules, s: &State, g: usize, joins: u64) -> (Part, Dues) {
        let mut x = Part::default();
        let mut dues = [0.0; GROUP_MOST];
        for (&sp, due) in r.groups[g].iter().zip(&mut dues) {
            let o = s.owner[sp] as usize;
            if o < MAXP {
                let b = &r.board[sp];
                let level = s.level[sp] as i32;
                *due = s.rent_with(r, sp, 7, s.in_group(r, o, g), joins >> sp & 1 == 1) as f32;
                x.income[o] += (*due * r.landing[sp] * CENTS) as i32;
                x.deeds[o] += 1;
                x.raise[o] += level * b.house / 2 + if s.mort[sp] { 0 } else { b.mortgage };
                x.worth[o] += b.price + level * b.house;
                x.houses[o] += level;
                x.pawned[o] += s.mort[sp] as i32;
            } else {
                x.free += 1;
            }
        }
        (x, dues)
    }
}

/// The inputs a group turns on, as (player, input).
pub fn group_facts(r: &Rules, s: &State, g: usize, mut on: impl FnMut(usize, usize)) {
    let mut held = [0usize; MAXP];
    let mut free = false;
    for &sp in &r.groups[g] {
        let o = s.owner[sp] as usize;
        if o >= MAXP {
            free = true;
            continue;
        }
        held[o] += 1;
        on(o, if s.mort[sp] { MORT } else { OWN } + sp);
        for l in 0..s.level[sp] as usize {
            on(o, LEVEL + sp * 5 + l);
        }
    }
    for (p, &mine) in held.iter().enumerate() {
        if mine > 0 {
            let at = GROUP + g * PER_GROUP;
            on(p, at + mine.min(4) - 1);
            on(p, at + if mine == r.groups[g].len() { 4 } else if !free { 5 } else { 6 });
        }
    }
}

/// Where a player is, as an input.
pub fn place(s: &State, p: usize) -> usize {
    POS + s.pos[p] as usize
}

#[inline(always)]
fn total(x: [f32; REACH]) -> f32 {
    let x = x.as_chunks::<4>().0;
    let s: [f32; 4] = std::array::from_fn(|j| x[0][j] + x[1][j] + x[2][j]);
    (s[0] + s[1]) + (s[2] + s[3])
}

/// The rent in reach for one player, and the odds of not covering it: from
/// cash, and from cash plus all they could raise.
#[inline(never)]
fn danger(odds: &[f32; REACH], rent: &[f32; REACH], owner: &[i32; REACH], p: i32, cash: f32, most: f32) -> (f32, f32, f32) {
    let r: [f32; REACH] = std::array::from_fn(|i| if owner[i] == p { 0.0 } else { rent[i] });
    let worst = r[..REACH - 1].iter().fold(0.0, |a, &b| if b > a { b } else { a });
    if worst <= cash {
        return (worst, 0.0, 0.0);
    }
    (worst, total(std::array::from_fn(|i| if r[i] > cash { odds[i] } else { 0.0 })), total(std::array::from_fn(|i| if r[i] > most { odds[i] } else { 0.0 })))
}

/// Rent `q` can expect from one player's next roll.
#[inline(never)]
fn expected(odds: &[f32; REACH], rent: &[f32; REACH], owner: &[i32; REACH], q: i32) -> f32 {
    total(std::array::from_fn(|i| if owner[i] == q { odds[i] * rent[i] } else { 0.0 }))
}

/// The rest of what the net sees about each player: numbers, not yes or no.
/// Only facts read off the board and the rules, with no opinion on what is good.
/// Rents and landing odds come from the rules, so they follow a rule change.
pub fn numbers(r: &Rules, s: &State, b: &Board, out: &mut [[f32; SCALARS]; MAXP]) {
    let n = s.np as usize;
    let all = &b.all;
    let mut worth = s.cash;
    for p in 0..MAXP {
        worth[p] += all.worth[p];
    }
    let mut unpaid = None;
    for p in s.players().filter(|&p| !r.variant.collects(s, p)) {
        for (x, &o) in unpaid.get_or_insert(b.rent).iter_mut().zip(&b.owns) {
            if o == p as i32 {
                *x = 0.0;
            }
        }
    }
    let rent = unpaid.as_ref().unwrap_or(&b.rent);
    let mut who = [0; MAXP];
    let mut count = 0;
    let mut income = 0;
    let mut lead = (0, 0, 0);
    for p in s.players() {
        who[count] = p;
        count += 1;
        income += all.income[p];
        if worth[p] > lead.1 {
            lead = (p, worth[p], lead.1);
        } else {
            lead.2 = lead.2.max(worth[p]);
        }
    }
    let who = &who[..count];
    let time = (s.rolls as f32 * (1.0 / 600.0)).min(1.5);
    let left = all.free as f32 * (1.0 / 28.0);
    let pot = s.pot as f32;
    let mut due = [0f32; MAXP];
    for &p in who {
        let at = s.pos[p] as usize + 2;
        let mut near: &[f32; REACH] = rent[at..at + REACH].try_into().unwrap();
        let mut owns: &[i32; REACH] = b.owns[at..at + REACH].try_into().unwrap();
        let mut odds = &ROLL;
        let mut to_parking = (r.parking + 2 * SPACES - at) % SPACES;
        let walk = r.variant.walk(s, p);
        let odd: ([f32; REACH], [i32; REACH]);
        if walk != Walk::default() {
            let least = if walk.one_die { 1 } else { 2 };
            let to: [usize; REACH] = std::array::from_fn(|i| (s.pos[p] as usize + if walk.back { SPACES - least - i } else { least + i }) % SPACES);
            odd = (to.map(|i| rent[i]), to.map(|i| b.owns[i]));
            (near, owns) = (&odd.0, &odd.1);
            odds = if walk.one_die { &ONE_DIE } else { &ROLL };
            to_parking = to.iter().position(|&i| i == r.parking).unwrap_or(REACH);
        }
        let leave = if s.jail[p] == 0 {
            1.0
        } else if walk.one_die {
            0.0
        } else {
            1.0 / 6.0
        };
        let mut owes = 0.0;
        for &q in who {
            if q != p {
                let x = expected(odds, near, owns, q as i32) * leave;
                owes += x;
                due[q] += x;
            }
        }
        let cash = s.cash[p] as f32;
        let (worst, short, bust) = danger(odds, near, owns, p as i32, cash, (s.cash[p] + all.raise[p]) as f32);
        let best_other = if p == lead.0 { lead.2 } else { lead.1 };
        let turn = (p + n - s.next as usize) % n;
        let mine = all.income[p] as f32 * (1.0 / CENTS / 100.0);
        out[p] = [
            1.0,
            (cash * (1.0 / 1000.0)).min(6.0),
            (cash * (1.0 / 100.0)).min(1.0),
            (cash * (1.0 / 300.0)).min(1.0),
            (cash * (1.0 / 800.0)).min(1.0),
            if to_parking < REACH { odds[to_parking] * leave * pot * (1.0 / 50.0) } else { 0.0 },
            time,
            worth[p] as f32 * (1.0 / 3000.0),
            all.raise[p] as f32 * (1.0 / 1500.0),
            (worth[p] - best_other) as f32 * (1.0 / 2000.0),
            owes * (1.0 / 150.0),
            worst * (1.0 / 1000.0),
            short * leave,
            bust * leave * 3.0,
            mine * (count as f32 - 1.0),
            (income - all.income[p]) as f32 * (1.0 / CENTS / 100.0),
            all.deeds[p] as f32 * (1.0 / 8.0),
            left,
            (s.jail[p] > 0) as u8 as f32,
            s.jail[p] as f32 * (1.0 / 3.0),
            ((s.jail_cards[0] == p as u8) as u8 + (s.jail_cards[1] == p as u8) as u8) as f32,
            pot * (1.0 / 500.0),
            (turn == 0) as u8 as f32,
            (turn == 1) as u8 as f32,
            (turn == 2) as u8 as f32,
            (turn == 3) as u8 as f32,
            (turn >= 4) as u8 as f32,
            0.0,
        ];
    }
    for &p in who {
        out[p][27] = due[p] * (1.0 / 150.0);
    }
}

/// A variant's own facts about each player. The first `FEW` are always added
/// up. The rest only cost anything when they're not zero.
#[derive(Clone)]
pub struct Facts {
    pub few: [[f32; FEW]; MAXP],
    more: [Sparse; MAXP],
}

const MORE: usize = 64;
#[derive(Clone, Copy)]
struct Sparse {
    n: usize,
    at: [u8; MORE],
    val: [f32; MORE],
}

impl Default for Facts {
    fn default() -> Self {
        Facts { few: [[0.0; FEW]; MAXP], more: [Sparse { n: 0, at: [0; MORE], val: [0.0; MORE] }; MAXP] }
    }
}

impl Facts {
    /// Tells the net fact `at` about `p`, from `FEW` up to `EXTRA`.
    #[inline(always)]
    pub fn tell(&mut self, p: usize, at: usize, val: f32) {
        debug_assert!((FEW..EXTRA).contains(&at));
        let x = &mut self.more[p];
        let n = x.n & (MORE - 1);
        x.at[n] = at as u8;
        x.val[n] = val;
        x.n = n + (val != 0.0) as usize;
    }

    /// The ones above `FEW` that aren't zero.
    pub fn more(&self, p: usize) -> (&[u8], &[f32]) {
        let x = &self.more[p];
        (&x.at[..x.n], &x.val[..x.n])
    }
}

/// Fills in a variant's own facts. False if it has none.
pub fn extras(r: &Rules, s: &State, b: &Board, out: &mut Facts) -> bool {
    out.few = [[0.0; FEW]; MAXP];
    out.more.iter_mut().for_each(|x| x.n = 0);
    let own = |x: &[i32; 8]| std::array::from_fn(|p| x[p]);
    let mut worth = own(&b.all.worth);
    worth.iter_mut().zip(s.cash).for_each(|(w, c)| *w += c);
    r.variant.facts(r, s, &Totals { worth, raise: own(&b.all.raise), deeds: own(&b.all.deeds), houses: own(&b.all.houses), pawned: own(&b.all.pawned) }, out)
}

/// Every input that isn't zero, for learning.
pub fn extract(r: &Rules, s: &State, f: &mut Features) {
    f.alive = s.alive;
    for a in &mut f.of {
        a.n = 0;
    }
    let mut b = Board::default();
    b.update(r, s);
    for g in 0..r.groups.len() {
        group_facts(r, s, g, |p, at| f.of[p].push(at, 1.0));
    }
    let mut x = [[0.0; SCALARS]; MAXP];
    numbers(r, s, &b, &mut x);
    let mut extra = Facts::default();
    extras(r, s, &b, &mut extra);
    for p in s.players() {
        let a = &mut f.of[p];
        for (i, &x) in x[p].iter().enumerate() {
            a.push(i, x);
        }
        a.push(place(s, p), 1.0);
        for (i, &x) in extra.few[p].iter().enumerate() {
            a.push(OTHER + i, x);
        }
        let (at, val) = extra.more(p);
        for (&i, &x) in at.iter().zip(val) {
            a.push(OTHER + i as usize, x);
        }
    }
}
