use crate::rules::{GROUPS, Heir, Kind, Rules, SPACES};

pub const MAXP: usize = 6;
pub const NONE: u8 = 255;
pub const POT: u8 = 254;
pub const DRAW: u8 = 253;
pub const TAGS: usize = 16;
pub const TABLE: usize = 4;

// Bits of `State::did`: a deed by its space, then groups.
const SOLD: usize = SPACES;
const BUILT: usize = SOLD + GROUPS;
/// Something this turn took back something else this turn.
const UNDID: u64 = 1 << 63;

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Debt {
    pub who: u8,
    pub to: u8,
    pub amount: i32,
}

/// Everything both sides can see. Small and Copy, so trying an option is cheap.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct State {
    pub np: u8,
    /// Who rolls next.
    pub next: u8,
    pub winner: u8,
    pub alive: [bool; MAXP],
    pub cash: [i32; MAXP],
    pub pos: [u8; MAXP],
    /// 0 is free, otherwise the number of the jail turn coming up.
    pub jail: [u8; MAXP],
    pub jail_cards: [u8; 2],
    pub owner: [u8; SPACES],
    pub level: [u8; SPACES],
    pub mort: [bool; SPACES],
    pub pot: i32,
    pub houses: i8,
    pub hotels: i8,
    pub rolls: u32,
    pub debt: Debt,
    /// Free for a variant to count things in.
    pub tags: [[u8; TAGS]; MAXP],
    /// The same, for the whole table.
    pub table: [u8; TABLE],
    /// Deeds mortgaged or bought back this turn, and groups that sold or built.
    /// No net sees it, so it's not in `key`.
    pub did: u64,
}

impl State {
    pub fn new(r: &Rules, first: usize) -> Self {
        State {
            np: r.players as u8,
            next: first as u8,
            winner: NONE,
            alive: std::array::from_fn(|i| i < r.players),
            cash: std::array::from_fn(|i| if i < r.players { r.start_cash } else { 0 }),
            pos: [0; MAXP],
            jail: [0; MAXP],
            jail_cards: [NONE; 2],
            owner: [NONE; SPACES],
            level: [0; SPACES],
            mort: [false; SPACES],
            pot: 0,
            houses: r.houses,
            hotels: r.hotels,
            rolls: 0,
            debt: Debt::default(),
            tags: [[0; TAGS]; MAXP],
            table: [0; TABLE],
            did: 0,
        }
    }

    /// A 64 bit hash of the whole position.
    pub fn key(&self) -> u64 {
        let mut h = [0x9E37_79B9_7F4A_7C15u64, 0xD1B5_4A32_D192_ED03];
        let mut mix = |a: u64, b: u64| {
            let x = (h[0] ^ a) as u128 * (h[1] ^ b) as u128;
            h = [x as u64 ^ b.rotate_left(29), (x >> 64) as u64 ^ a];
        };
        let State { np, next, winner, alive, cash, pos, jail, jail_cards, owner, level, mort, pot, houses, hotels, rolls, debt, tags, table, did: _ } = *self;
        let word = |b: &[u8]| b.iter().fold(0u64, |a, &b| a << 8 | b as u64);
        let mort = mort.map(|x| x as u8);
        for ((a, b), c) in owner.as_chunks::<8>().0.iter().zip(level.as_chunks::<8>().0).zip(mort.as_chunks::<8>().0) {
            // Levels fit in 3 bits and mortgages in 1, so they share a word.
            mix(u64::from_le_bytes(*a), u64::from_le_bytes(*b) | u64::from_le_bytes(*c) << 3);
        }
        for c in cash.as_chunks::<4>().0.iter().chain(&[[cash[4], cash[5], pot, rolls as i32]]) {
            mix(c[0] as u32 as u64 | (c[1] as u32 as u64) << 32, c[2] as u32 as u64 | (c[3] as u32 as u64) << 32);
        }
        mix(word(&pos) << 16 | word(&jail_cards), word(&jail) << 16 | word(&[next, winner]));
        mix(word(&alive.map(|x| x as u8)) << 8 | np as u64, word(&[houses as u8, hotels as u8, debt.who, debt.to]) | (debt.amount as u32 as u64) << 32);
        let (tags, rest) = tags.as_flattened().as_chunks::<16>();
        for t in tags {
            mix(word(&t[..8]), word(&t[8..]));
        }
        mix(word(rest), word(&table));
        (h[0] ^ h[1].rotate_left(32)).max(1)
    }

    pub fn over(&self) -> bool {
        self.winner != NONE
    }

    pub fn players(&self) -> impl Iterator<Item = usize> + use<> {
        let alive = self.alive;
        (0..self.np as usize).filter(move |&i| alive[i])
    }

    pub fn after(&self, p: usize) -> usize {
        let n = self.np as usize;
        (1..=n).map(|d| (p + d) % n).find(|&i| self.alive[i]).unwrap_or(p)
    }

    pub fn owns(&self, p: usize, sp: usize) -> bool {
        self.owner[sp] == p as u8
    }

    pub fn owned<'a>(&'a self, p: usize) -> impl Iterator<Item = usize> + 'a {
        (0..SPACES).filter(move |&i| self.owner[i] == p as u8)
    }

    pub fn in_group(&self, r: &Rules, p: usize, g: usize) -> usize {
        r.groups[g].iter().filter(|&&i| self.owns(p, i)).count()
    }

    pub fn has_set(&self, r: &Rules, p: usize, g: usize) -> bool {
        r.groups[g].iter().all(|&i| self.owns(p, i))
    }

    pub fn built(&self, r: &Rules, g: usize) -> bool {
        r.groups[g].iter().any(|&i| self.level[i] > 0)
    }

    pub fn rent(&self, r: &Rules, sp: usize, dice: i32) -> i32 {
        match self.owner[sp] {
            NONE => 0,
            o => self.rent_with(r, sp, dice, self.in_group(r, o as usize, r.board[sp].group), self.joined(r, sp)),
        }
    }

    /// Does a variant count this deed as part of a set, whoever has the rest of its group?
    pub fn joined(&self, r: &Rules, sp: usize) -> bool {
        r.variant.joins(r, self) >> sp & 1 == 1
    }

    /// Rent when the owner is known to hold `held` of the group.
    #[inline(always)]
    pub fn rent_with(&self, r: &Rules, sp: usize, dice: i32, held: usize, joined: bool) -> i32 {
        if self.mort[sp] {
            return 0;
        }
        let s = &r.board[sp];
        match s.kind {
            Kind::Street => {
                let l = self.level[sp] as usize;
                if l == 0 && (joined || held == r.groups[s.group].len()) { 2 * s.rent[0] } else { s.rent[l] }
            }
            Kind::Rail => s.rent[held - 1],
            Kind::Utility => s.rent[held - 1] * dice,
            _ => 0,
        }
    }

    /// Cash plus everything the bank would hand over right now.
    pub fn liquid(&self, r: &Rules, p: usize) -> i32 {
        self.cash[p]
            + self
                .owned(p)
                .map(|i| {
                    let s = &r.board[i];
                    self.level[i] as i32 * s.house / 2 + if self.mort[i] { 0 } else { s.mortgage }
                })
                .sum::<i32>()
    }

    /// Ends the game when one player is left, or the variant has a winner.
    pub fn check_win(&mut self, r: &Rules) {
        if self.over() || self.debt.amount > 0 {
            return;
        }
        let mut left = self.players();
        if let (Some(p), None) = (left.next(), left.next()) {
            self.winner = p as u8;
        } else if let Some(p) = r.variant.ends(r, self) {
            self.winner = p;
        }
    }

    pub fn can_mortgage(&self, r: &Rules, sp: usize) -> bool {
        r.board[sp].ownable() && !self.mort[sp] && !self.locked(r, sp)
    }

    /// Its owner has houses on the set it's in, so it can't be mortgaged or traded.
    pub fn locked(&self, r: &Rules, sp: usize) -> bool {
        r.groups[r.board[sp].group].iter().any(|&i| self.level[i] > 0 && self.owner[i] == self.owner[sp]) || r.variant.locks(r, self, sp)
    }

    /// Marks `bit` as done this turn. `against` is what it would take back.
    fn mark(&mut self, bit: usize, against: usize) {
        self.did |= 1 << bit | if self.did >> against & 1 == 1 { UNDID } else { 0 };
    }

    /// Did anything since `forget` take back something from earlier this turn?
    pub fn undid(&self) -> bool {
        self.did & UNDID != 0
    }

    pub fn forget(&mut self) {
        self.did &= !UNDID;
    }

    /// Pays off a mortgage.
    pub fn redeem(&mut self, r: &Rules, sp: usize) {
        self.mark(sp, sp);
        self.cash[self.owner[sp] as usize] -= r.buyback(self, sp);
        self.mort[sp] = false;
    }

    pub fn mortgage(&mut self, r: &Rules, sp: usize) {
        self.mark(sp, sp);
        self.mort[sp] = true;
        self.cash[self.owner[sp] as usize] += r.board[sp].mortgage;
    }

    /// The next street a house goes on, following even building and bank stock.
    pub fn build_spot(&self, r: &Rules, p: usize, g: usize) -> Option<usize> {
        let set = &r.groups[g];
        if r.board[set[0]].kind != Kind::Street {
            return None;
        }
        let sp = if self.has_set(r, p, g) {
            if set.iter().any(|&i| self.mort[i]) {
                return None;
            }
            *set.iter().rev().min_by_key(|&&i| self.level[i])?
        } else {
            let joins = r.variant.joins(r, self);
            set.iter().rev().copied().filter(|&i| joins >> i & 1 == 1 && self.owns(p, i) && r.variant.may_build(r, self, i)).min_by_key(|&i| self.level[i])?
        };
        match self.level[sp] {
            0..=3 if self.houses > 0 => Some(sp),
            4 if self.hotels > 0 => Some(sp),
            _ => None,
        }
    }

    pub fn build(&mut self, r: &Rules, sp: usize) {
        self.mark(BUILT + r.board[sp].group, SOLD + r.board[sp].group);
        if self.level[sp] == 4 {
            self.houses += 4;
            self.hotels -= 1;
        } else {
            self.houses -= 1;
        }
        self.level[sp] += 1;
        self.cash[self.owner[sp] as usize] -= r.board[sp].house;
    }

    pub fn sell_spot(&self, r: &Rules, p: usize, g: usize) -> Option<usize> {
        r.groups[g].iter().copied().filter(|&i| self.level[i] > 0 && self.owns(p, i)).max_by_key(|&i| self.level[i])
    }

    /// Sells one level. A hotel falls further when the bank is short of houses.
    pub fn sell(&mut self, r: &Rules, sp: usize) {
        self.mark(SOLD + r.board[sp].group, BUILT + r.board[sp].group);
        let from = self.level[sp];
        let to = if from == 5 { self.houses.clamp(0, 4) as u8 } else { from - 1 };
        if from == 5 {
            self.hotels += 1;
            self.houses -= to as i8;
        } else {
            self.houses += 1;
        }
        self.level[sp] = to;
        self.cash[self.owner[sp] as usize] += (from - to) as i32 * r.board[sp].house / 2;
    }

    /// What `p` can sell or mortgage in a group for the least expected rent per
    /// dollar, as (rent lost, space, is it a house).
    fn cheapest(&self, r: &Rules, p: usize, g: usize) -> Option<(f32, usize, bool)> {
        let held = self.in_group(r, p, g);
        if held == 0 {
            return None;
        }
        let set = held == r.groups[g].len() && r.board[r.groups[g][0]].kind == Kind::Street;
        if let Some(sp) = self.sell_spot(r, p, g) {
            let s = &r.board[sp];
            let l = self.level[sp] as usize;
            return Some(((s.rent[l] - s.rent[l - 1]) as f32 * r.landing[sp] / (s.house as f32 / 2.0), sp, true));
        }
        let mut best: Option<(f32, usize, bool)> = None;
        for &sp in &r.groups[g] {
            if self.owns(p, sp) && !self.mort[sp] && !r.variant.locks(r, self, sp) {
                let loss = self.rent_with(r, sp, 7, held, false) as f32 * r.landing[sp] / r.board[sp].mortgage as f32 * if set { 4.0 } else { 1.0 };
                if best.is_none_or(|b| loss < b.0) {
                    best = Some((loss, sp, false));
                }
            }
        }
        best
    }

    /// Raises cash to `target`, giving up the least expected rent per dollar first.
    pub fn raise_cash(&mut self, r: &Rules, p: usize, target: i32, protect: Option<usize>) -> bool {
        if self.cash[p] >= target {
            return true;
        }
        // The best thing to give up in each group. Only the one just used changes.
        let mut offers: [Option<(f32, usize, bool)>; GROUPS] = [None; GROUPS];
        for g in (0..r.groups.len()).filter(|&g| Some(g) != protect) {
            offers[g] = self.cheapest(r, p, g);
        }
        while self.cash[p] < target {
            let mut best: Option<(f32, usize, bool)> = None;
            for x in offers.iter().flatten() {
                if best.is_none_or(|b| x.0 < b.0) {
                    best = Some(*x);
                }
            }
            let Some((_, sp, house)) = best else { return false };
            if house {
                self.sell(r, sp);
            } else {
                self.mortgage(r, sp);
            }
            if r.variant.joins(r, self) != 0 {
                for g in (0..r.groups.len()).filter(|&g| Some(g) != protect) {
                    offers[g] = self.cheapest(r, p, g);
                }
                continue;
            }
            let g = r.board[sp].group;
            offers[g] = self.cheapest(r, p, g);
        }
        true
    }

    /// Pays whatever is owed, selling assets if needed, or goes bankrupt.
    /// True if they did.
    pub fn settle(&mut self, r: &Rules) -> bool {
        if self.debt.amount == 0 {
            return false;
        }
        let d = self.debt;
        let p = d.who as usize;
        let ok = self.raise_cash(r, p, d.amount, None);
        let paid = if ok { d.amount } else { self.cash[p] };
        self.cash[p] -= paid;
        match d.to {
            NONE => {}
            POT => self.pot += paid,
            q => self.cash[q as usize] += paid,
        }
        self.debt = Debt::default();
        if !ok {
            self.bankrupt(r, p, d.to);
        }
        self.check_win(r);
        !ok
    }

    pub fn bankrupt(&mut self, r: &Rules, p: usize, to: u8) {
        self.alive[p] = false;
        self.jail[p] = 0;
        if self.next == p as u8 {
            self.next = self.after(p) as u8;
        }
        let heir = if (to as usize) < MAXP && r.variant.heir(r, self) == Heir::Creditor { to } else { NONE };
        for sp in 0..SPACES {
            if self.owner[sp] == p as u8 {
                self.owner[sp] = heir;
                if heir == NONE {
                    self.mort[sp] = false;
                }
            }
        }
        for c in &mut self.jail_cards {
            if *c == p as u8 {
                *c = heir;
            }
        }
        self.alive[p] = r.variant.starts_over(r, self, p);
    }

    /// Bank never creates or loses houses, nobody holds negative cash. For tests.
    pub fn check(&self, r: &Rules) -> Result<(), String> {
        let houses: i32 = self.level.iter().filter(|&&l| l < 5).map(|&l| l as i32).sum();
        let hotels = self.level.iter().filter(|&&l| l == 5).count() as i32;
        if houses + self.houses as i32 != r.houses as i32 || self.houses < 0 {
            return Err(format!("houses {houses} + bank {}", self.houses));
        }
        if hotels + self.hotels as i32 != r.hotels as i32 || self.hotels < 0 {
            return Err(format!("hotels {hotels} + bank {}", self.hotels));
        }
        if let Some(p) = (0..self.np as usize).find(|&p| self.cash[p] < 0) {
            return Err(format!("player {p} has {}", self.cash[p]));
        }
        for sp in 0..SPACES {
            if self.level[sp] > 0 {
                let g = r.board[sp].group;
                if self.owner[sp] == NONE || !(self.has_set(r, self.owner[sp] as usize, g) || self.joined(r, sp)) || self.mort[sp] {
                    return Err(format!("houses on {} without a clean set", r.board[sp].name));
                }
            }
        }
        Ok(())
    }
}
