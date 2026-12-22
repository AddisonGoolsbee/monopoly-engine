use crate::rules::{Kind, Rules, SPACES};
use crate::state::State;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
    Hold,
    Buy(usize),
    Decline(usize),
    BuyMortgaged(usize),
    Bid(usize, i32),
    PassBid(usize),
    Build { group: usize, houses: usize },
    Sell { group: usize, houses: usize },
    Mortgage(usize),
    Unmortgage(usize),
    PayJail,
    UseJailCard,
    CashOut,
}

impl Act {
    pub fn describe(&self, r: &Rules) -> String {
        let n = |sp: usize| r.board[sp].name.clone();
        let g = |g: usize| r.group_names[g].clone();
        match *self {
            Act::Hold => "holds".into(),
            Act::Buy(s) => format!("buys {}", n(s)),
            Act::Decline(s) => format!("declines {}", n(s)),
            Act::BuyMortgaged(s) => format!("takes mortgaged {} from its owner", n(s)),
            Act::Bid(s, b) => format!("bids ${b} on {}", n(s)),
            Act::PassBid(s) => format!("passes on {}", n(s)),
            Act::Build { group, houses } => format!("builds {houses} on {}", g(group)),
            Act::Sell { group, houses } => format!("sells {houses} houses off {}", g(group)),
            Act::Mortgage(s) => format!("mortgages {}", n(s)),
            Act::Unmortgage(s) => format!("unmortgages {}", n(s)),
            Act::PayJail => "pays to leave jail".into(),
            Act::UseJailCard => "uses a jail card".into(),
            Act::CashOut => "liquidates for the cash win".into(),
        }
    }
}

/// One legal choice and the state it leads to. Agents only need the state,
/// so new rules can add options without touching them.
#[derive(Clone, Copy)]
pub struct Opt {
    pub act: Act,
    pub state: State,
}

/// Voluntary moves: build, sell, mortgage, unmortgage, leave jail.
pub fn manage(r: &Rules, s: &State, p: usize, before_roll: bool, out: &mut Vec<Opt>) {
    out.clear();
    out.push(Opt { act: Act::Hold, state: *s });
    let mut add = |act, mut state: State| {
        state.check_win(r);
        out.push(Opt { act, state });
    };
    if before_roll && s.jail[p] > 0 {
        if let Some(d) = s.jail_cards.iter().position(|&c| c == p as u8) {
            let mut t = *s;
            t.jail_cards[d] = crate::state::NONE;
            t.jail[p] = 0;
            add(Act::UseJailCard, t);
        }
        if s.cash[p] >= r.jail_fine {
            let mut t = *s;
            t.cash[p] -= r.jail_fine;
            t.jail[p] = 0;
            if r.free_parking_pot {
                t.pot += r.jail_fine;
            }
            add(Act::PayJail, t);
        }
    }
    if r.money_victory > 0 && s.liquid(r, p) >= r.money_victory {
        let mut t = *s;
        if t.raise_cash(r, p, r.money_victory, None) {
            add(Act::CashOut, t);
        }
    }
    for g in 0..r.groups.len() {
        if s.has_set(r, p, g) && r.board[r.groups[g][0]].kind == Kind::Street {
            let mut t = *s;
            for &sp in &r.groups[g] {
                if t.mort[sp] {
                    t.mort[sp] = false;
                    t.cash[p] -= r.board[sp].buyback();
                }
            }
            let mut n = 0;
            while let Some(sp) = t.build_spot(r, p, g) {
                t.build(r, sp);
                n += 1;
                let mut paid = t;
                if paid.cash[p] < 0 && !paid.raise_cash(r, p, 0, Some(g)) {
                    break;
                }
                if paid.houses >= 0 {
                    add(Act::Build { group: g, houses: n }, paid);
                }
            }
            let mut t = *s;
            let mut n = 0;
            while let Some(sp) = t.sell_spot(r, g) {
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
            if s.cash[p] >= r.board[sp].buyback() {
                let mut t = *s;
                t.mort[sp] = false;
                t.cash[p] -= r.board[sp].buyback();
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
        if let Some(sp) = s.sell_spot(r, g) {
            if s.owns(p, sp) {
                let mut t = *s;
                t.sell(r, sp);
                out.push(Opt { act: Act::Sell { group: g, houses: 1 }, state: t });
            }
        } else {
            for &sp in &r.groups[g] {
                if s.owns(p, sp) && !s.mort[sp] {
                    let mut t = *s;
                    t.mortgage(r, sp);
                    out.push(Opt { act: Act::Mortgage(sp), state: t });
                }
            }
        }
    }
}

pub fn buy(r: &Rules, s: &State, p: usize, sp: usize, out: &mut Vec<Opt>) {
    out.clear();
    out.push(Opt { act: Act::Decline(sp), state: *s });
    let mut t = *s;
    t.cash[p] -= r.board[sp].price;
    if t.cash[p] < 0 && (r.actions_before_roll || !t.raise_cash(r, p, 0, None)) {
        return;
    }
    t.owner[sp] = p as u8;
    t.deeds_version += 1;
    out.push(Opt { act: Act::Buy(sp), state: t });
}

pub fn buy_mortgaged(r: &Rules, s: &State, p: usize, sp: usize, out: &mut Vec<Opt>) {
    out.clear();
    out.push(Opt { act: Act::Decline(sp), state: *s });
    let cost = r.board[sp].buyback();
    if s.cash[p] >= cost {
        let mut t = *s;
        t.cash[p] -= cost;
        t.owner[sp] = p as u8;
        t.mort[sp] = false;
        t.deeds_version += 1;
        out.push(Opt { act: Act::BuyMortgaged(sp), state: t });
    }
}
