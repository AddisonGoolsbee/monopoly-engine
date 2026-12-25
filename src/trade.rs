use crate::rules::{Rules, SPACES, TradeItem};
use crate::state::{MAXP, NONE, State};

/// Assets are board spaces, then the two jail cards.
pub const CARD0: usize = SPACES;
pub const ASSETS: usize = SPACES + 2;

/// A deal between any number of players: who gets what, all at once.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Deal {
    /// Assets changing hands, one bit each.
    pub moves: u64,
    pub from: [u8; ASSETS],
    pub to: [u8; ASSETS],
    /// Change in each player's cash. Adds up to zero.
    pub cash: [i32; MAXP],
}

pub fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            i
        })
    })
}

/// Players are counted from 1 when people read them.
pub fn name(p: usize) -> String {
    format!("P{}", p + 1)
}

pub fn seats(who: u8) -> impl Iterator<Item = usize> {
    bits(who as u64)
}

/// What `p` may put on the table. Streets in a built group are locked.
pub fn tradeable(r: &Rules, s: &State, p: usize) -> u64 {
    let mut m = 0;
    if r.allows(TradeItem::Property) {
        for sp in s.owned(p) {
            let g = r.board[sp].group;
            if s.locked >> g & 1 == 0 && !s.built(r, g) {
                m |= 1 << sp;
            }
        }
    }
    if r.allows(TradeItem::JailCard) {
        for (d, &c) in s.jail_cards.iter().enumerate() {
            if c == p as u8 {
                m |= 1 << (CARD0 + d);
            }
        }
    }
    m
}

impl Deal {
    /// The position if this deal never happens: its color groups stay where they
    /// are for good.
    pub fn never(&self, r: &Rules, s: &State) -> State {
        let groups = bits(self.moves).filter(|&x| x < SPACES).fold(0, |m, x| m | 1 << r.board[x].group);
        State { locked: s.locked | groups, ..*s }
    }

    pub const EMPTY: Deal = Deal { moves: 0, from: [NONE; ASSETS], to: [NONE; ASSETS], cash: [0; MAXP] };

    pub fn send(mut self, asset: usize, from: usize, to: usize) -> Self {
        self.moves |= 1 << asset;
        self.from[asset] = from as u8;
        self.to[asset] = to as u8;
        self
    }

    pub fn pay(mut self, from: usize, to: usize, amount: i32) -> Self {
        self.cash[from] -= amount;
        self.cash[to] += amount;
        self
    }

    /// Both deals at once. They must not move the same asset.
    pub fn and(mut self, d: &Deal) -> Self {
        for x in bits(d.moves) {
            self = self.send(x, d.from[x] as usize, d.to[x] as usize);
        }
        self
    }

    /// The same assets with no money attached.
    pub fn assets(self) -> Self {
        Deal { cash: [0; MAXP], ..self }
    }

    pub fn same_assets(&self, d: &Deal) -> bool {
        self.moves == d.moves && self.to == d.to
    }

    /// Everyone who has to agree, one bit each.
    pub fn members(&self) -> u8 {
        let mut m = 0;
        for x in bits(self.moves) {
            m |= 1 << self.from[x] | 1 << self.to[x];
        }
        for p in 0..MAXP {
            m |= ((self.cash[p] != 0) as u8) << p;
        }
        m
    }

    /// The state after the deal, or None when somebody cannot cover it.
    pub fn apply(&self, r: &Rules, s: &State) -> Option<State> {
        let mut t = *s;
        for p in 0..MAXP {
            t.cash[p] += self.cash[p];
        }
        for x in bits(self.moves) {
            let to = self.to[x];
            if x >= CARD0 {
                t.jail_cards[x - CARD0] = to;
                continue;
            }
            t.owner[x] = to;
            if t.mort[x] {
                t.cash[to as usize] -= r.board[x].buyback() - r.board[x].mortgage;
            }
        }
        if t.cash.iter().any(|&c| c < 0) {
            return None;
        }
        Some(t)
    }

    pub fn legal(&self, r: &Rules, s: &State) -> bool {
        let who = self.members();
        self.moves != 0
            && (2..=r.trade.max_players).contains(&who.count_ones())
            && seats(who).all(|p| s.alive[p])
            && bits(self.moves).all(|x| self.from[x] != self.to[x] && tradeable(r, s, self.from[x] as usize) >> x & 1 == 1)
            && self.cash.iter().sum::<i32>() == 0
            && (self.cash == [0; MAXP] || r.allows(TradeItem::Cash))
    }

    pub fn describe(&self, r: &Rules) -> String {
        let who = self.members();
        let two = who.count_ones() == 2;
        let mut out = vec![];
        for p in seats(who) {
            let mut gives = vec![];
            for q in seats(who) {
                let v: Vec<String> = bits(self.moves)
                    .filter(|&x| self.from[x] as usize == p && self.to[x] as usize == q)
                    .map(|x| if x >= CARD0 { "jail card".into() } else { r.board[x].name.clone() })
                    .collect();
                if !v.is_empty() {
                    gives.push(if two { v.join(" + ") } else { format!("{} to {}", v.join(" + "), name(q)) });
                }
            }
            if self.cash[p] < 0 {
                gives.push(format!("${}", -self.cash[p]));
            }
            if two {
                out.push(format!("{}'s {}", name(p), if gives.is_empty() { "nothing".into() } else { gives.join(" + ") }));
                continue;
            }
            let mut parts = vec![];
            if !gives.is_empty() {
                parts.push(format!("gives {}", gives.join(", ")));
            }
            if self.cash[p] > 0 {
                parts.push(format!("gets ${}", self.cash[p]));
            }
            out.push(format!("{} {}", name(p), if parts.is_empty() { "gives nothing".into() } else { parts.join(" and ") }));
        }
        out.join(if two { " for " } else { " | " })
    }
}
