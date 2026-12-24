//! Haggling moves nobody made. At some of the things players say, the game is
//! copied and played to the end once for every other thing they could have
//! said, with the same dice each time. Regret is how much better a move does
//! than what the player does on average.
//!
//! Games always go to the end. Stopping early and asking the main net who's
//! winning would only repeat what it already believes.
//!
//! This checks a net, it doesn't train one. Learning from it was tried and
//! gained nothing, since regrets were already about zero.

use crate::agent::{Agent, Brain, outcome};
use crate::game::Game;
use crate::beat::mean;
use crate::haggle::{ASKS, Facts, MOVES, TAKE, WALK};
use crate::net::Net;
use crate::rng::Rng;
use crate::rules::Rules;
use crate::state::MAXP;
use crate::train::spread;
use std::sync::Arc;

/// One thing said, and how every move there would have turned out.
#[derive(Clone)]
pub struct Weighed {
    pub facts: Facts,
    pub open: u16,
    pub odds: [f32; MOVES],
    /// Share of the win each move led to, less the luck of the dice.
    pub won: [f32; MOVES],
}

impl Weighed {
    /// How much better each move does than a player who'd pick with `odds`.
    pub fn regret(&self, odds: &[f32; MOVES]) -> [f32; MOVES] {
        let usual: f32 = odds.iter().zip(self.won).map(|(o, w)| o * w).sum();
        std::array::from_fn(|m| if self.open >> m & 1 == 1 { self.won[m] - usual } else { 0.0 })
    }
}

/// Plays a game with `nets` in the seats, and weighs everything said in about
/// one turn out of `every`.
pub fn weigh(r: &Rules, nets: &[Arc<Net>], every: usize, seed: u64) -> Vec<Weighed> {
    let mut rng = Rng::new(seed);
    let agents = nets.iter().enumerate().map(|(p, n)| Agent::new(Brain::Net(n.clone()), p, 0.0, Rng::new(rng.next()))).collect();
    let mut g = Game::new(r, agents, Rng::new(rng.next()));
    r.variant.start(&mut g);
    g.luck = Some((nets[0].clone(), [0.0; MAXP]));
    let mut out = vec![];
    while !g.s.over() && g.s.rolls < r.max_rolls {
        if rng.below(every) != 0 {
            g.step();
            continue;
        }
        let from = g.fork();
        g.agents.iter_mut().for_each(|a| a.clock = Some(0));
        g.step();
        for p in 0..nets.len() {
            g.agents[p].clock = None;
            for (i, x) in std::mem::take(&mut g.agents[p].said).into_iter().enumerate() {
                let at = from.agents[p].spoke + i;
                let odds = nets[p].haggler.odds(&x.facts, x.open);
                let won = std::array::from_fn(|m| {
                    if x.open >> m & 1 == 0 {
                        return 0.0;
                    }
                    let mut f = from.fork();
                    f.agents[p].force = Some((at, m));
                    f.go_on();
                    outcome(&f.s)[p] - f.luck.as_ref().unwrap().1[p]
                });
                out.push(Weighed { facts: x.facts, open: x.open, odds, won });
            }
        }
    }
    out
}

/// How much a player would gain or lose by always making one move.
pub fn show(r: &Rules, net: &Arc<Net>, games: usize, threads: usize, seed: u64) {
    let nets = vec![net.clone(); r.players];
    let all: Vec<Weighed> = spread(threads, games, |i| weigh(r, &nets, 5, seed ^ (i as u64) << 20)).into_iter().flatten().collect();
    println!("points of win odds per decision, over {} of them, from always:", all.len());
    for m in 0..MOVES {
        let gains: Vec<f32> = all.iter().filter(|x| x.open >> m & 1 == 1).map(|x| x.regret(&x.odds)[m]).collect();
        let (gain, off) = mean(&gains);
        let what = match m {
            TAKE => "taking the deal".to_string(),
            WALK => "walking away".to_string(),
            _ => format!("asking for {:.0}%", ASKS[m] * 100.0),
        };
        println!("{what:<16} {:+.2} +-{:.2}", gain * 100.0, off * 100.0);
    }
}
