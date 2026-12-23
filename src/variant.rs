//! Where another ruleset plugs in. Every method here is the normal rule, so a
//! variant only writes the ones it changes. See `Rules::with`.

use crate::features::EXTRA;
use crate::game::Game;
use crate::options::{Act, Opt};
use crate::rules::Rules;
use crate::state::{NONE, POT, State};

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
    fn pays_first(&self) -> bool {
        true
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

    /// A winner other than the last player standing.
    fn ends(&self, _r: &Rules, _s: &State) -> Option<u8> {
        None
    }

    /// What the net should know about `p` that a normal game doesn't have.
    fn facts(&self, _r: &Rules, _s: &State, _p: usize) -> Option<[f32; EXTRA]> {
        None
    }

    /// Words for an `Act::Other`, after the player's name.
    fn describe(&self, _r: &Rules, act: Act) -> String {
        format!("{act:?}")
    }
}

pub struct Normal;
impl Variant for Normal {}
