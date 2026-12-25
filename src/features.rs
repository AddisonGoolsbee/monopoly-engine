use crate::rules::{GROUPS, Kind, Rules, SPACES};
use crate::state::{MAXP, NONE, State};
use crate::variant::Totals;

pub const SCALARS: usize = 28;
pub const POS: usize = SCALARS;
pub const OWN: usize = POS + SPACES;
pub const MORT: usize = OWN + SPACES;
pub const LEVEL: usize = MORT + SPACES;
pub const GROUP: usize = LEVEL + SPACES * 5;
const PER_GROUP: usize = 7;
/// Room for a variant's own facts. Zero in a normal game.
pub const OTHER: usize = GROUP + GROUPS * PER_GROUP;
pub const EXTRA: usize = 10;
/// Houses and hotels the bank has left.
pub const LEFT: usize = OTHER + EXTRA;
/// Houses by group: everyone's streets there have at least this many.
pub const TOWN: usize = LEFT + 2;
pub const INPUTS: usize = TOWN + GROUPS * 5;
/// Facts about one player's stake in one color group, the same list for all.
pub const STAKE: usize = 24;
const MAX_ACTIVE: usize = 256;

/// Sparse inputs for one player. Every player goes through the same weights.
#[derive(Clone, Copy)]
pub struct Active {
    pub n: usize,
    pub at: [u16; MAX_ACTIVE],
    pub val: [f32; MAX_ACTIVE],
    pub stakes: [[f32; STAKE]; GROUPS],
    pub groups: usize,
}

impl Active {
    fn new() -> Self {
        Active { n: 0, at: [0; MAX_ACTIVE], val: [0.0; MAX_ACTIVE], stakes: [[0.0; STAKE]; GROUPS], groups: 0 }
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

/// Totals by player. Whole numbers, so swapping a group's old share for its new
/// one never drifts. Two spare seats fill the vectors.
#[derive(Clone, Copy, Default)]
struct Part {
    /// Expected rent from one roll, in `CENTS`.
    income: [i32; 8],
    deeds: [i32; 8],
    raise: [i32; 8],
    worth: [i32; 8],
    free: i32,
}
const CENTS: f32 = 65536.0;

impl Part {
    fn swap(&mut self, old: &Part, new: &Part) {
        let f = |a: &mut [i32; 8], b: &[i32; 8], c: &[i32; 8]| *a = std::array::from_fn(|p| a[p] - b[p] + c[p]);
        f(&mut self.income, &old.income, &new.income);
        f(&mut self.deeds, &old.deeds, &new.deeds);
        f(&mut self.raise, &old.raise, &new.raise);
        f(&mut self.worth, &old.worth, &new.worth);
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
        let mort = s.mort.map(|x| x as u8);
        let mut spaces = changed(&self.owner, &s.owner) | changed(&self.level, &s.level) | changed(&self.mort, &mort);
        if spaces == 0 {
            return 0;
        }
        (self.owner, self.level, self.mort) = (s.owner, s.level, mort);
        let mut groups = 0u32;
        while spaces != 0 {
            let sp = spaces.trailing_zeros() as usize;
            spaces &= spaces - 1;
            if r.board[sp].ownable() {
                groups |= 1 << r.board[sp].group;
            }
        }
        for g in (0..r.groups.len()).filter(|g| groups >> g & 1 == 1) {
            let new = self.part(r, s, g);
            self.all.swap(&self.parts[g], &new);
            self.parts[g] = new;
        }
        groups
    }

    fn part(&mut self, r: &Rules, s: &State, g: usize) -> Part {
        let mut x = Part::default();
        for &sp in &r.groups[g] {
            let o = s.owner[sp] as usize;
            let mut due = 0.0;
            if o < MAXP {
                let b = &r.board[sp];
                let level = s.level[sp] as i32;
                due = s.rent_with(r, sp, 7, s.in_group(r, o, g)) as f32;
                x.income[o] += (due * r.landing[sp] * CENTS) as i32;
                x.deeds[o] += 1;
                x.raise[o] += level * b.house / 2 + if s.mort[sp] { 0 } else { b.mortgage };
                x.worth[o] += b.price + level * b.house;
            } else {
                x.free += 1;
            }
            for at in [sp, sp + SPACES] {
                if at < LOOP {
                    self.rent[at] = due;
                    self.owns[at] = if o < MAXP { o as i32 } else { -1 };
                }
            }
        }
        x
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
    let least = r.groups[g].iter().map(|&sp| s.level[sp] as usize).sum::<usize>() / r.groups[g].len();
    for (p, &mine) in held.iter().enumerate() {
        if mine > 0 {
            (0..least).for_each(|l| on(p, TOWN + g * 5 + l));
            let at = GROUP + g * PER_GROUP;
            on(p, at + mine.min(4) - 1);
            on(p, at + if mine == r.groups[g].len() { 4 } else if !free { 5 } else { 6 });
        }
    }
}

pub fn left(s: &State) -> [f32; 2] {
    [s.houses as f32 / 32.0, s.hotels as f32 / 12.0]
}

/// What a group looks like to each player with a piece of it.
pub fn stakes(r: &Rules, s: &State, g: usize, mut on: impl FnMut(usize, [f32; STAKE])) {
    let all = &r.groups[g];
    let n = all.len();
    let mut held = [0usize; MAXP];
    let (mut free, mut price, mut land, mut three, mut hotel) = (0, 0.0, 0.0, 0.0, 0.0);
    let mut now = [0.0f32; MAXP];
    let (mut clear, mut level) = ([0.0f32; MAXP], [0.0f32; MAXP]);
    for &sp in all {
        let b = &r.board[sp];
        price += b.price as f32;
        land += r.landing[sp];
        if b.kind == Kind::Street {
            three += r.landing[sp] * b.rent[3] as f32;
            hotel += r.landing[sp] * b.rent[5] as f32;
        }
        match s.owner[sp] as usize {
            o if o < MAXP => held[o] += 1,
            _ => free += 1,
        }
    }
    for &sp in all {
        let o = s.owner[sp] as usize;
        if o < MAXP {
            now[o] += r.landing[sp] * s.rent_with(r, sp, 7, held[o]) as f32;
            clear[o] += !s.mort[sp] as u8 as f32;
            level[o] += s.level[sp] as f32;
        }
    }
    let b = &r.board[all[0]];
    let yes = |x: bool| x as u8 as f32;
    let k = n as f32;
    let owners = held.iter().filter(|&&x| x > 0).count();
    for p in (0..MAXP).filter(|&p| held[p] > 0) {
        let mine = held[p];
        let top = (0..MAXP).filter(|&q| q != p).map(|q| held[q]).max().unwrap();
        let near = mine + 1 == n;
        let share = mine as f32 / k;
        on(p, [
            1.0, share, yes(mine == n), yes(near), free as f32 / k, yes(near && free == 1), yes(near && free == 0), top as f32 / k,
            (owners - 1) as f32 / 2.0, clear[p] / k, level[p] / k / 5.0, yes(level[p] >= 3.0 * k), price / k / 400.0, b.house as f32 / 200.0, land * 10.0, now[p] / 20.0,
            three / 50.0, hotel / 80.0, yes(b.kind == Kind::Rail), yes(b.kind == Kind::Utility), k / 4.0, yes(near) * three / 50.0, k * 3.0 * b.house as f32 / 1000.0, share * three / 50.0,
        ]);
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
fn danger(rent: &[f32; REACH], owner: &[i32; REACH], p: i32, cash: f32, most: f32) -> (f32, f32, f32) {
    let r: [f32; REACH] = std::array::from_fn(|i| if owner[i] == p { 0.0 } else { rent[i] });
    let worst = r[..REACH - 1].iter().fold(0.0, |a, &b| if b > a { b } else { a });
    if worst <= cash {
        return (worst, 0.0, 0.0);
    }
    (worst, total(std::array::from_fn(|i| if r[i] > cash { ROLL[i] } else { 0.0 })), total(std::array::from_fn(|i| if r[i] > most { ROLL[i] } else { 0.0 })))
}

/// Rent `q` can expect from one player's next roll.
#[inline(never)]
fn expected(rent: &[f32; REACH], owner: &[i32; REACH], q: i32) -> f32 {
    total(std::array::from_fn(|i| if owner[i] == q { ROLL[i] * rent[i] } else { 0.0 }))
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
        let near: &[f32; REACH] = rent[at..at + REACH].try_into().unwrap();
        let owns: &[i32; REACH] = b.owns[at..at + REACH].try_into().unwrap();
        let leave = if s.jail[p] > 0 { 1.0 / 6.0 } else { 1.0 };
        let mut owes = 0.0;
        for &q in who {
            if q != p {
                let x = expected(near, owns, q as i32) * leave;
                owes += x;
                due[q] += x;
            }
        }
        let cash = s.cash[p] as f32;
        let (worst, short, bust) = danger(near, owns, p as i32, cash, (s.cash[p] + all.raise[p]) as f32);
        let to_parking = (r.parking + 2 * SPACES - at) % SPACES;
        let best_other = if p == lead.0 { lead.2 } else { lead.1 };
        let turn = (p + n - s.next as usize) % n;
        let mine = all.income[p] as f32 * (1.0 / CENTS / 100.0);
        out[p] = [
            1.0,
            (cash * (1.0 / 1000.0)).min(6.0),
            (cash * (1.0 / 100.0)).min(1.0),
            (cash * (1.0 / 300.0)).min(1.0),
            (cash * (1.0 / 800.0)).min(1.0),
            if to_parking < REACH { ROLL[to_parking] * leave * pot * (1.0 / 50.0) } else { 0.0 },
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

/// A variant's own facts, if it has any.
pub fn extras(r: &Rules, s: &State, b: &Board) -> Option<[[f32; EXTRA]; MAXP]> {
    let mut out = [[0.0; EXTRA]; MAXP];
    let worth = std::array::from_fn(|p| s.cash[p] + b.all.worth[p]);
    r.variant.facts(r, s, &Totals { worth, raise: std::array::from_fn(|p| b.all.raise[p]) }, &mut out).then_some(out)
}

/// Every input that isn't zero, for learning.
pub fn extract(r: &Rules, s: &State, f: &mut Features) {
    f.alive = s.alive;
    for a in &mut f.of {
        a.n = 0;
        a.groups = 0;
    }
    let mut b = Board::default();
    b.update(r, s);
    for g in 0..r.groups.len() {
        group_facts(r, s, g, |p, at| f.of[p].push(at, 1.0));
        stakes(r, s, g, |p, x| {
            let a = &mut f.of[p];
            a.stakes[a.groups] = x;
            a.groups += 1;
        });
    }
    let mut x = [[0.0; SCALARS]; MAXP];
    numbers(r, s, &b, &mut x);
    let extra = extras(r, s, &b);
    for p in s.players() {
        let a = &mut f.of[p];
        for (i, &x) in x[p].iter().enumerate() {
            a.push(i, x);
        }
        a.push(place(s, p), 1.0);
        for (i, &x) in extra.iter().flat_map(|e| e[p].iter().enumerate()) {
            a.push(OTHER + i, x);
        }
        for (i, x) in left(s).into_iter().enumerate() {
            a.push(LEFT + i, x);
        }
    }
}
