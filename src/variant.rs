//! Where another ruleset plugs in. Every method here is the normal rule, so a
//! variant only writes the ones it changes. See `Rules::with`.

use crate::features::EXTRA;
use crate::game::Game;
use crate::options::{Act, Opt};
use crate::rules::Rules;
use crate::state::{MAXP, NONE, POT, State};

/// Added up already, by player.
pub struct Totals {
    /// Cash, houses and deeds at full price.
    pub worth: [i32; MAXP],
    /// What selling every house and mortgaging every deed would bring in.
    pub raise: [i32; MAXP],
}

pub trait Variant: Send + Sync {
    /// Before the first turn.
    fn start(&self, _g: &mut Game) {}

    /// Before `p` trades, builds and rolls.
    fn turn(&self, _g: &mut Game, _p: usize) {}

    /// More choices for the menu `p` gets before rolling.
    fn moves(&self, _r: &Rules, _s: &State, _p: usize, _out: &mut Vec<Opt>) {}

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

    /// `p` is in jail and didn't roll doubles. True if that ends the turn.
    fn stuck(&self, g: &mut Game, p: usize) -> bool {
        if g.s.jail[p] < g.r.jail_turns {
            g.s.jail[p] += 1;
            return true;
        }
        g.charge(p, g.r.jail_fine, if g.r.free_parking_pot { POT } else { NONE });
        g.s.over() || !g.s.alive[p]
    }

    /// Does `p` get rent right now?
    fn collects(&self, _s: &State, _p: usize) -> bool {
        true
    }

    /// `p` has landed and dealt with the space.
    fn landed(&self, _g: &mut Game, _p: usize, _dice: i32) {}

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
    /// have. Return true after filling in `out`. This runs for every position
    /// the net looks at, so keep it quick.
    fn facts(&self, _r: &Rules, _s: &State, _t: &Totals, _out: &mut [[f32; EXTRA]; MAXP]) -> bool {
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
