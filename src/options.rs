use crate::rules::{Kind, Rules, SPACES};
use crate::state::State;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
    Hold,
    Buy(usize),
    Decline(usize),
    Bid(usize, i32),
    PassBid(usize),
    Build { group: usize, houses: usize },
    Sell { group: usize, houses: usize },
    Mortgage(usize),
    Unmortgage(usize),
    PayJail,
    UseJailCard,
    /// A variant's own move.
    Other { kind: u8, at: u8, n: i32 },
}

impl Act {
    pub fn describe(&self, r: &Rules) -> String {
        let n = |sp: usize| r.board[sp].name.clone();
        let g = |g: usize| r.group_names[g].clone();
        match *self {
            Act::Hold => "holds".into(),
            Act::Buy(s) => format!("buys {}", n(s)),
            Act::Decline(s) => format!("declines {}", n(s)),
            Act::Bid(s, b) => format!("bids ${b} on {}", n(s)),
            Act::PassBid(s) => format!("passes on {}", n(s)),
            Act::Build { group, houses } => format!("builds {houses} on {}", g(group)),
            Act::Sell { group, houses } => format!("sells {houses} houses off {}", g(group)),
            Act::Mortgage(s) => format!("mortgages {}", n(s)),
            Act::Unmortgage(s) => format!("unmortgages {}", n(s)),
            Act::PayJail => "pays to leave jail".into(),
            Act::UseJailCard => "uses a jail card".into(),
            act @ Act::Other { .. } => r.variant.describe(r, act),
        }
    }
}

/// One legal choice and the state it leads to. Agents only need the state,
/// so new rules can add options without touching them.
#[derive(Clone)]
pub struct Opt {
    pub act: Act,
    pub state: State,
    /// The chance it goes wrong, and where that leads.
    pub risk: Option<Box<(f32, State)>>,
}

impl Opt {
    pub fn new(act: Act, state: State) -> Self {
        Opt { act, state, risk: None }
    }
}

/// Voluntary moves: build, sell, mortgage, unmortgage, leave jail.
pub fn manage(r: &Rules, s: &State, p: usize, before_roll: bool, out: &mut Vec<Opt>) {
    let mut now = *s;
    now.forget();
    let s = &now;
    out.clear();
    out.push(Opt::new(Act::Hold, *s));
    let undo = r.variant.can_undo();
    let mut add = |act, state: State| {
        if undo || !state.undid() {
            out.push(Opt::new(act, state));
        }
    };
    if before_roll && s.jail[p] > 0 {
        if let Some(d) = s.jail_cards.iter().position(|&c| c == p as u8) {
            let mut t = *s;
            t.jail_cards[d] = crate::state::NONE;
            t.jail[p] = 0;
            add(Act::UseJailCard, t);
        }
        let fine = r.variant.jail_fine(r, s, p);
        let mut t = *s;
        if r.variant.pays_first(s, p) && r.variant.pay_jail(r, &mut t, p, fine) {
            t.jail[p] = 0;
            add(Act::PayJail, t);
        }
    }
    let joins = r.variant.joins(r, s);
    for g in 0..r.groups.len() {
        let set = s.has_set(r, p, g);
        if (set || r.groups[g].iter().any(|&i| joins >> i & 1 == 1 && s.owns(p, i))) && r.board[r.groups[g][0]].kind == Kind::Street {
            let mut t = *s;
            for &sp in &r.groups[g] {
                if set && t.mort[sp] && r.variant.can_buy_back(s, sp) {
                    t.redeem(r, sp);
                }
            }
            let mut n = 0;
            let mut most = None;
            while let Some(sp) = t.build_spot(r, p, g) {
                t.build(r, sp);
                n += 1;
                if t.cash[p] < 0 && !t.raise_cash(r, p, 0, Some(g)) {
                    break;
                }
                // One house, full rounds, and as many as they can afford.
                let build = (Act::Build { group: g, houses: n }, t);
                if n == 1 || n % r.groups[g].len() == 0 {
                    add(build.0, build.1);
                    most = None;
                } else {
                    most = Some(build);
                }
            }
            if let Some((act, state)) = most {
                add(act, state);
            }
            let mut t = *s;
            let mut n = 0;
            while let Some(sp) = t.sell_spot(r, p, g) {
                t.sell(r, sp);
                n += 1;
                if n == 1 || n % r.groups[g].len() == 0 {
                    add(Act::Sell { group: g, houses: n }, t);
                }
            }
        }
    }
    for sp in 0..SPACES {
        if !s.owns(p, sp) {
            continue;
        }
        if s.mort[sp] {
            if s.cash[p] >= r.buyback(s, sp) && r.variant.can_buy_back(s, sp) {
                let mut t = *s;
                t.redeem(r, sp);
                add(Act::Unmortgage(sp), t);
            }
        } else if s.can_mortgage(r, sp) {
            let mut t = *s;
            t.mortgage(r, sp);
            add(Act::Mortgage(sp), t);
        }
    }
}

/// Ways to raise cash for a debt that is already in `s.debt`.
pub fn liquidate(r: &Rules, s: &State, p: usize, out: &mut Vec<Opt>) {
    out.clear();
    for g in 0..r.groups.len() {
        if let Some(sp) = s.sell_spot(r, p, g) {
            let mut t = *s;
            t.sell(r, sp);
            out.push(Opt::new(Act::Sell { group: g, houses: 1 }, t));
        } else {
            for &sp in &r.groups[g] {
                if s.owns(p, sp) && s.can_mortgage(r, sp) {
                    let mut t = *s;
                    t.mortgage(r, sp);
                    out.push(Opt::new(Act::Mortgage(sp), t));
                }
            }
        }
    }
}

pub fn buy(r: &Rules, s: &State, p: usize, sp: usize, out: &mut Vec<Opt>) {
    out.clear();
    out.push(Opt::new(Act::Decline(sp), *s));
    let mut t = *s;
    t.cash[p] -= r.board[sp].price;
    if t.cash[p] < 0 && (r.actions_before_roll || !t.raise_cash(r, p, 0, None)) {
        return;
    }
    t.owner[sp] = p as u8;
    out.push(Opt::new(Act::Buy(sp), t));
}
