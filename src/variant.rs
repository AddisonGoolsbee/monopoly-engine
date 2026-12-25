//! Where another ruleset plugs in. Every method here is the normal rule, so a
//! variant only writes the ones it changes. See `Rules::with`.

use crate::features::Facts;
use crate::game::Game;
use crate::options::{Act, Opt};
use crate::rules::{Heir, Rules};
use crate::state::{MAXP, NONE, POT, State};
use crate::trade::Deal;

/// Added up already, by player.
pub struct Totals {
    /// Cash, houses and deeds at full price.
    pub worth: [i32; MAXP],
    /// What selling every house and mortgaging every deed would bring in.
    pub raise: [i32; MAXP],
    pub deeds: [i32; MAXP],
    /// Houses, with a hotel as 5.
    pub houses: [i32; MAXP],
    /// Mortgaged deeds.
    pub pawned: [i32; MAXP],
}

#[derive(Clone, Copy, Default, PartialEq)]
pub struct Walk {
    pub one_die: bool,
    pub back: bool,
}

pub trait Variant: Send + Sync {
    /// Before the first turn.
    fn start(&self, _g: &mut Game) {}

    /// Before `p` trades, builds and rolls.
    fn turn(&self, _g: &mut Game, _p: usize) {}

    /// More choices for the menu `p` gets before rolling.
    fn moves(&self, _r: &Rules, _s: &State, _p: usize, _out: &mut Vec<Opt>) {}

    /// Can a player buy back a deed they mortgaged this turn, or sell houses they
    /// just built, or the other way around?
    fn can_undo(&self) -> bool {
        true
    }

    /// The menu `p` is about to pick from, to keep track of what people do.
    /// Changing the states changes what each choice leads to.
    fn notices(&self, _r: &Rules, _s: &State, _p: usize, _opts: &mut [Opt]) {}

    /// An exact amount of cash that wins for `p`, if there is one.
    fn goal(&self, _s: &State, _p: usize) -> Option<i32> {
        None
    }

    /// The odds that saying yes to `deal` hands somebody else the game, going by
    /// what `me` can see. `after` is where it leads and `gain` what it does for
    /// their odds otherwise.
    fn catch(&self, _r: &Rules, _s: &State, _after: &State, _deal: &Deal, _me: usize, _gain: f32) -> f32 {
        0.0
    }

    /// Moves `p` could make right now that someone else might pay for, or pay to
    /// put a stop to.
    fn favors(&self, _r: &Rules, _s: &State, _p: usize, _out: &mut Vec<Opt>) {}

    /// `p` is done trading and building and is about to roll.
    fn before_roll(&self, _g: &mut Game, _p: usize) {}

    /// How `p` moves this turn.
    fn walk(&self, _s: &State, _p: usize) -> Walk {
        Walk::default()
    }

    /// The dice are down and nobody has moved. With one die, `b` is 0.
    fn rolled(&self, _g: &mut Game, _p: usize, _a: usize, _b: usize) {}

    /// `p` is on a space and hasn't dealt with it yet. Moving them moves where
    /// they land.
    fn arrives(&self, _g: &mut Game, _p: usize) {}

    /// What `p` still has to pay of what they owe, after anyone else chips in.
    /// `repairs` is a card that charges by the house.
    fn owes(&self, _g: &mut Game, _p: usize, amount: i32, _to: u8, _repairs: bool) -> i32 {
        amount
    }

    /// Money for passing or landing on GO.
    fn salary(&self, r: &Rules, _s: &mut State, _p: usize, landed: bool) -> i32 {
        if landed { r.land_on_go } else { r.go_salary }
    }

    /// Can `p` pay to leave jail before rolling?
    fn pays_first(&self, _s: &State, _p: usize) -> bool {
        true
    }

    /// What it costs `p` to leave jail before rolling.
    fn jail_fine(&self, r: &Rules, _s: &State, _p: usize) -> i32 {
        r.jail_fine
    }

    /// Takes the cost of leaving jail. False if it can't be paid.
    fn pay_jail(&self, r: &Rules, s: &mut State, p: usize, fine: i32) -> bool {
        if s.cash[p] < fine {
            return false;
        }
        s.cash[p] -= fine;
        if self.pot(r, s) {
            s.pot += fine;
        }
        true
    }

    /// `p` is in jail and didn't roll doubles. True if that ends the turn.
    fn stuck(&self, g: &mut Game, p: usize) -> bool {
        if g.s.jail[p] < g.r.jail_turns {
            g.s.jail[p] += 1;
            return true;
        }
        g.charge(p, g.r.jail_fine, if self.pot(g.r, &g.s) { POT } else { NONE });
        g.s.over() || !g.s.alive[p]
    }

    /// Does `p` get rent right now?
    fn collects(&self, _s: &State, _p: usize) -> bool {
        true
    }

    /// `p` has landed and dealt with the space.
    fn landed(&self, _g: &mut Game, _p: usize, _dice: i32) {}

    /// Do fees go to whoever lands on Free Parking?
    fn pot(&self, r: &Rules, _s: &State) -> bool {
        r.free_parking_pot
    }

    /// Does a deed nobody buys get auctioned?
    fn auctions(&self, r: &Rules, _s: &State) -> bool {
        r.auction
    }

    /// Where a bankrupt player's deeds go.
    fn heir(&self, r: &Rules, _s: &State) -> Heir {
        r.bankrupt_deeds
    }

    /// What paying off a mortgage costs on top of it.
    fn interest(&self, r: &Rules, _s: &State, sp: usize) -> i32 {
        r.board[sp].interest()
    }

    /// Can the owner pay off this mortgage?
    fn can_buy_back(&self, _s: &State, _sp: usize) -> bool {
        true
    }

    /// Deeds that count as part of a full set without having the whole group,
    /// one bit each. Runs for every position.
    fn joins(&self, _r: &Rules, _s: &State) -> u64 {
        0
    }

    /// Can a deed from `joins` get a house now?
    fn may_build(&self, _r: &Rules, _s: &State, _sp: usize) -> bool {
        true
    }

    /// Is this deed stuck because of houses on others it's joined with?
    fn locks(&self, _r: &Rules, _s: &State, _sp: usize) -> bool {
        false
    }

    /// Do players know things the others don't?
    fn hides(&self) -> bool {
        false
    }

    /// The position with everything `me` doesn't know blanked out.
    fn seen(&self, s: &State, _me: usize) -> State {
        *s
    }

    /// What `me` goes by when looking for deals, and whose search it is. Players
    /// with the same answer share one, so only split it when what `me` knows
    /// changes which deeds they want. `MAXP` is everyone's.
    fn looks(&self, s: &State, _me: usize) -> (State, usize) {
        (*s, MAXP)
    }

    /// Lowest bid in an auction.
    fn auction_from(&self, _r: &Rules, _sp: usize) -> i32 {
        10
    }

    /// `p` just went bankrupt and lost everything. True if they get to stay in.
    fn starts_over(&self, _r: &Rules, _s: &mut State, _p: usize) -> bool {
        false
    }

    /// A winner other than the last player standing.
    fn ends(&self, _r: &Rules, _s: &State) -> Option<u8> {
        None
    }

    /// What the net should know about each player that a normal game doesn't
    /// have. Return true after filling in `out`, which starts at zero. This runs
    /// for every position the net looks at, so keep it quick.
    fn facts(&self, _r: &Rules, _s: &State, _t: &Totals, _out: &mut Facts) -> bool {
        false
    }

    /// Is this act's position only what the player hopes for, not done yet?
    fn is_plan(&self, _act: Act) -> bool {
        false
    }

    /// Words for an `Act::Other`, after the player's name. Empty if it's not
    /// worth a line.
    fn describe(&self, _r: &Rules, act: Act) -> String {
        format!("{act:?}")
    }

    /// How a gamble went, after the player's name.
    fn result(&self, _r: &Rules, _act: Act, won: bool) -> String {
        if won { "gets away with it".into() } else { "loses the gamble".into() }
    }
}

pub struct Normal;
impl Variant for Normal {}
