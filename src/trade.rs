use crate::rules::{Rules, SPACES, TradeItem};
use crate::state::State;

/// Assets are board spaces, then the two jail cards.
pub const CARD0: usize = SPACES;

/// `cash` flows from `a` to `b`, negative for the other way.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Deal {
    pub a: usize,
    pub b: usize,
    pub give: u64,
    pub take: u64,
    pub cash: i32,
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

/// What `p` may put on the table. Streets in a built group are locked.
pub fn tradeable(r: &Rules, s: &State, p: usize) -> u64 {
    let mut m = 0;
    if r.allows(TradeItem::Property) {
        for sp in s.owned(p) {
            if !s.built(r, r.board[sp].group) {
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
    pub fn flip(self) -> Self {
        Deal { a: self.b, b: self.a, give: self.take, take: self.give, cash: -self.cash }
    }

    pub fn from(self, p: usize) -> Self {
        if self.a == p { self } else { self.flip() }
    }

    /// The state after the deal, or None when somebody cannot cover it.
    pub fn apply(&self, r: &Rules, s: &State) -> Option<State> {
        let mut t = *s;
        t.cash[self.a] -= self.cash;
        t.cash[self.b] += self.cash;
        for (m, to) in [(self.give, self.b), (self.take, self.a)] {
            for x in bits(m) {
                if x >= CARD0 {
                    t.jail_cards[x - CARD0] = to as u8;
                    continue;
                }
                t.owner[x] = to as u8;
                if t.mort[x] {
                    t.cash[to] -= r.board[x].buyback() - r.board[x].mortgage;
                }
            }
        }
        if t.cash[self.a] < 0 || t.cash[self.b] < 0 {
            return None;
        }
        t.deeds_version += 1;
        t.check_win(r);
        Some(t)
    }

    pub fn legal(&self, r: &Rules, s: &State) -> bool {
        self.a != self.b
            && s.alive[self.a]
            && s.alive[self.b]
            && self.give | self.take != 0
            && self.give & !tradeable(r, s, self.a) == 0
            && self.take & !tradeable(r, s, self.b) == 0
            && (self.cash == 0 || r.allows(TradeItem::Cash))
    }

    pub fn describe(&self, r: &Rules) -> String {
        let side = |m: u64, cash: i32| {
            let mut v: Vec<String> = bits(m)
                .map(|x| if x >= CARD0 { "jail card".into() } else { r.board[x].name.clone() })
                .collect();
            if cash > 0 {
                v.push(format!("${cash}"));
            }
            if v.is_empty() { "nothing".into() } else { v.join(" + ") }
        };
        format!("P{} gives {} for P{}'s {}", self.a, side(self.give, self.cash), self.b, side(self.take, -self.cash))
    }
}
