//! What a ruleset is like to play: how long it goes, how many hard choices it
//! gives you, whether you can come back, and how wild it gets. All of it is
//! read off the net's odds, so the net has to be trained on the rules.

use crate::agent::{Agent, Brain, Habit, outcome, value, worth};
use crate::game::{Event, Game};
use crate::net::Net;
use crate::options::{Act, Opt};
use crate::report::table;
use crate::rng::Rng;
use crate::rules::Rules;
use crate::state::{DRAW, MAXP, State};
use crate::train::spread;
use std::sync::Arc;

/// Kinds of `Act::Other` counted.
pub const KINDS: usize = 16;

/// Averages per game, unless it says otherwise.
#[derive(Clone, Debug, Default)]
pub struct Feel {
    pub games: f64,
    pub rolls: f64,
    /// Rolls in a typical game, and in one longer than 90% of them.
    pub median: u32,
    pub long: u32,
    pub draws: f64,
    pub deals: f64,
    /// Choices per player where the best two different moves are within a point.
    pub close: f64,
    /// Turns that moved someone's odds by 10 points or more.
    pub swings: f64,
    /// Times somebody new became the favorite.
    pub leads: f64,
    /// Share of games won by someone who had been under 10%.
    pub back: f64,
    /// Win rate of whoever was poorest halfway through.
    pub last: f64,
    /// Share of the game left once the winner is past 90% for good.
    pub over: f64,
    /// Share of games that ended with more than one player still in.
    pub early: f64,
    /// How often each `Act::Other` was on offer, and taken.
    pub other: [[f64; 2]; KINDS],
}

/// Moves of the same kind count as one choice. None is housekeeping.
fn kind(a: Act) -> Option<usize> {
    Some(match a {
        Act::Hold | Act::Decline(_) | Act::PassBid(_) => 0,
        Act::Buy(_) => 1,
        Act::PayJail | Act::UseJailCard => 2,
        Act::Bid(..) => 3,
        Act::Build { group, .. } => 10 + group,
        Act::Other { kind, at, .. } => 100 + kind as usize * 64 + at as usize,
        Act::Sell { .. } | Act::Mortgage(_) | Act::Unmortgage(_) => return None,
    })
}

fn is_close(net: &Net, r: &Rules, p: usize, opts: &[Opt]) -> bool {
    let mut best: Vec<(usize, f32)> = vec![];
    for (k, o) in opts.iter().filter_map(|o| kind(o.act).map(|k| (k, o))) {
        let v = worth(net, r, o)[p];
        match best.iter_mut().find(|b| b.0 == k) {
            Some(b) => b.1 = b.1.max(v),
            None => best.push((k, v)),
        }
    }
    best.sort_by(|a, b| b.1.total_cmp(&a.1));
    best.len() > 1 && best[0].1 - best[1].1 < 0.01
}

fn total(r: &Rules, s: &State, p: usize) -> i32 {
    s.cash[p] + s.owned(p).map(|i| r.board[i].price + s.level[i] as i32 * r.board[i].house).sum::<i32>()
}

fn one(r: &Rules, net: &Arc<Net>, seed: u64) -> Feel {
    let (agents, rng) = table(r, net, seed);
    let mut x = Feel { games: 1.0, ..Feel::default() };
    let mut odds: Vec<[f32; MAXP]> = vec![];
    let mut poorest: Vec<usize> = vec![];
    let mut watch = |s: &State, p: usize, e: Event| match e {
        Event::Rolled(..) => {
            odds.push(value(net, r, s));
            poorest.push(s.players().min_by_key(|&p| total(r, s, p)).unwrap());
        }
        Event::Choice(o, i) => {
            for k in 0..KINDS {
                let is = |a: Act| matches!(a, Act::Other { kind, .. } if kind as usize == k);
                if o.iter().any(|o| is(o.act)) {
                    x.other[k][0] += 1.0;
                    x.other[k][1] += is(o[i].act) as u8 as f64;
                }
            }
            if s.debt.amount == 0 && is_close(net, r, p, o) {
                x.close += 1.0 / r.players as f64;
            }
        }
        _ => {}
    };
    let mut g = Game::new(r, agents, rng);
    g.on_event = Some(&mut watch);
    g.play();
    let (s, deals) = (g.s, g.tally.deals);
    drop(g);
    odds.push(outcome(&s));
    (x.rolls, x.median, x.deals) = (s.rolls as f64, s.rolls, deals as f64);
    for w in odds.windows(2) {
        x.swings += (0..MAXP).any(|p| (w[1][p] - w[0][p]).abs() >= 0.1) as u8 as f64;
    }
    // A point clear, so two even players don't swap the lead every roll.
    let mut lead = usize::MAX;
    for v in &odds {
        let top = (0..MAXP).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        if lead == usize::MAX {
            lead = top;
        } else if top != lead && v[top] > v[lead] + 0.01 {
            lead = top;
            x.leads += 1.0;
        }
    }
    if s.winner == DRAW {
        x.draws = 1.0;
        return x;
    }
    let w = s.winner as usize;
    x.early = (s.players().count() > 1) as u8 as f64;
    x.back = odds.iter().any(|v| v[w] < 0.1) as u8 as f64;
    x.last = (poorest[poorest.len() / 2] == w) as u8 as f64;
    let sure = odds.iter().rev().take_while(|v| v[w] >= 0.9).count();
    x.over = (sure - 1) as f64 / odds.len() as f64;
    x
}

pub fn feel(r: &Rules, net: &Arc<Net>, games: usize, threads: usize, seed: u64) -> Feel {
    let all = spread(threads, games, |i| one(r, net, seed * 1_000_003 + i as u64));
    let mut rolls: Vec<u32> = all.iter().map(|x| x.median).collect();
    rolls.sort_unstable();
    let n = games as f64;
    let mean = |f: &dyn Fn(&Feel) -> f64| all.iter().map(f).sum::<f64>() / n;
    let won = 1.0 - mean(&|x| x.draws);
    Feel {
        games: n,
        rolls: mean(&|x| x.rolls),
        median: rolls[games / 2],
        long: rolls[games * 9 / 10],
        draws: mean(&|x| x.draws),
        deals: mean(&|x| x.deals),
        close: mean(&|x| x.close),
        swings: mean(&|x| x.swings),
        leads: mean(&|x| x.leads),
        back: mean(&|x| x.back) / won,
        last: mean(&|x| x.last) / won,
        over: mean(&|x| x.over) / won,
        early: mean(&|x| x.early),
        other: std::array::from_fn(|k| [0, 1].map(|j| mean(&|x| x.other[k][j]))),
    }
}

/// Win rate of a player stuck in a habit at a table of players who aren't.
/// Below a fair share means the choice is worth thinking about.
pub fn stubborn(r: &Rules, net: &Arc<Net>, habit: Habit, games: usize, threads: usize, seed: u64) -> (f32, f32) {
    let wins: f32 = spread(threads, games, |i| {
        let seat = i % r.players;
        let mut rng = Rng::new(seed ^ (i as u64) << 20);
        let mut agents: Vec<Agent> = (0..r.players).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(rng.next()))).collect();
        agents[seat].habit = Some(habit);
        let mut g = Game::new(r, agents, Rng::new(rng.next()));
        g.play();
        outcome(&g.s)[seat]
    })
    .iter()
    .sum();
    let p = wins / games as f32;
    (p, 1.96 * (p * (1.0 - p) / games as f32).sqrt())
}

pub fn show(f: &Feel) {
    println!("## Feel");
    println!("close calls: {:.1} per player, where the best two moves are within a point", f.close);
    println!("big swings: {:.1} turns that move someone's odds 10+ points", f.swings);
    println!("lead changes: {:.1}", f.leads);
    println!("comebacks: {:.0}% of winners had been under 10%, and the poorest player at halftime wins {:.0}%", f.back * 100.0, f.last * 100.0);
    println!("already decided: the last {:.0}% of the game", f.over * 100.0);
}
