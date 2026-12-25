//! What a ruleset is like to play: how long it goes, how many hard choices it
//! gives you, whether you can come back, and how wild it gets. All of it is
//! read off the net's odds, so the net has to be trained on the rules.

use crate::agent::{Agent, Brain, Habit, outcome, value, worth};
use crate::game::{Event, Game};
use crate::net::Net;
use crate::options::{Act, Opt};
use crate::report::table;
use crate::rng::Rng;
use crate::rules::{Kind, Rules};
use crate::state::{DRAW, MAXP, NONE, State};
use crate::trade::{CARD0, bits};
use crate::train::spread;
use std::io::Write;
use std::sync::Arc;

/// Kinds of `Act::Other` counted.
pub const KINDS: usize = 16;
/// Nobody is past this yet while a game is open.
const SURE: f32 = 0.95;
/// How far through the open part of the game to look at the eventual winner's odds.
pub const MARKS: [f64; 4] = [0.25, 0.5, 0.75, 0.9];

/// Averages per game, unless it says otherwise.
#[derive(Clone, Debug, Default)]
pub struct Feel {
    pub games: f64,
    /// Rolls in a typical game, and in one longer than 90% of them.
    pub median: f64,
    pub long: f64,
    /// Rolls while anybody can still win, and after someone is past 95%.
    pub open: f64,
    pub closed: f64,
    /// Games stopped because nobody could finish.
    pub stuck: f64,
    /// Agency: choices per player where the best two different moves are within
    /// a point, per 100 open rolls. Longer games don't score higher.
    pub close: f64,
    pub deals: f64,
    /// Deals struck as "pay me and I'll buy it for you".
    pub bought_for: f64,
    /// By color group: how often it's bought when landed on with the cash, and
    /// how often one of its deeds is traded.
    pub buys: Vec<f64>,
    pub trades: Vec<f64>,
    /// The next three are while open, per 100 open rolls.
    /// Turns that moved someone's odds by 10 points or more.
    pub swings: f64,
    /// Times somebody new became the favorite.
    pub leads: f64,
    /// Times a player climbed from under 10% to over 25%.
    pub rallies: f64,
    /// Winners who had been under 10%.
    pub back: f64,
    /// The winner's odds at each of `MARKS`. Low until late is a tense game.
    pub path: [f64; 4],
    /// Share of games that ended with more than one player still in.
    pub early: f64,
    /// Every kind of move, by `BUY`, `BUILD` and so on, then each `Act::Other`.
    pub moves: Vec<Move>,
    /// While open, per 100 open rolls, as are the next three: landings that would
    /// have cost rent if the owner could collect.
    pub let_off: f64,
    /// The same for houses and hotels only: landings, and the rent they saved.
    pub dodges: f64,
    pub dodged: f64,
    /// Rolls while some rival's houses can't charge anybody.
    pub amnesty: f64,
    /// Share of the deeds outside a full set that are mortgaged.
    pub loose: f64,
    /// By group: full sets made per game, and how many of those by someone who
    /// wasn't the favorite.
    pub sets: Vec<[f64; 2]>,
}

impl Feel {
    /// Color groups worth buying at least half the time.
    pub fn worthwhile(&self) -> usize {
        self.buys.iter().filter(|&&b| b >= 0.5).count()
    }

    /// Points lost per 100 open rolls by never thinking about any kind of move.
    pub fn autopilot(&self) -> f64 {
        100.0 * self.moves.iter().map(|m| m.autopilot()).sum::<f64>() / self.open.max(1.0)
    }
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

/// Which row of `Feel::moves` an act belongs to. The rest are `Act::Other`.
pub const BUY: usize = 0;
pub const BUILD: usize = 1;
pub const MORTGAGE: usize = 2;
pub const UNMORTGAGE: usize = 3;
pub const JAIL: usize = 4;
pub const OTHERS: usize = 5;

fn row(a: Act) -> Option<usize> {
    Some(match a {
        Act::Buy(_) => BUY,
        Act::Build { .. } => BUILD,
        Act::Mortgage(_) => MORTGAGE,
        Act::Unmortgage(_) => UNMORTGAGE,
        Act::PayJail | Act::UseJailCard => JAIL,
        Act::Other { kind, .. } => OTHERS + kind as usize,
        _ => return None,
    })
}

/// How one kind of move goes, per game while open.
#[derive(Clone, Copy, Debug, Default)]
pub struct Move {
    pub offered: f64,
    pub taken: f64,
    /// Points of win odds lost by always making it, and by never making it.
    pub always: f64,
    pub never: f64,
}

impl Move {
    /// What not thinking costs: the better of always and never.
    pub fn autopilot(&self) -> f64 {
        self.always.min(self.never)
    }
}

/// Counts every kind of move on offer. True if it's a close call.
fn weigh(net: &Net, r: &Rules, p: usize, opts: &[Opt], picked: usize, moves: &mut [Move]) -> bool {
    let odds: Vec<f32> = opts.iter().map(|o| worth(net, r, o)[p]).collect();
    let mut seen = [false; OTHERS + KINDS];
    for k in opts.iter().filter_map(|o| row(o.act)) {
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        let best = |yes: bool| opts.iter().zip(&odds).filter(|(o, _)| (row(o.act) == Some(k)) == yes).map(|x| *x.1).fold(f32::NEG_INFINITY, f32::max);
        let gain = (best(true) - best(false)) as f64 * 100.0;
        let m = &mut moves[k];
        m.offered += 1.0;
        m.taken += (row(opts[picked].act) == Some(k)) as u8 as f64;
        m.always += (-gain).max(0.0);
        m.never += gain.max(0.0);
    }
    let mut best: Vec<(usize, f32)> = vec![];
    for (k, v) in opts.iter().zip(&odds).filter_map(|(o, v)| kind(o.act).map(|k| (k, *v))) {
        match best.iter_mut().find(|b| b.0 == k) {
            Some(b) => b.1 = b.1.max(v),
            None => best.push((k, v)),
        }
    }
    best.sort_by(|a, b| b.1.total_cmp(&a.1));
    best.len() > 1 && best[0].1 - best[1].1 < 0.01
}

/// Counts for one game. `offers` is [bought, offered] by group.
#[derive(Default)]
struct One {
    f: Feel,
    offers: Vec<[f64; 2]>,
    loose: [f64; 2],
    won: bool,
}

fn one(r: &Rules, net: &Arc<Net>, seed: u64) -> One {
    let (agents, rng) = table(r, net, seed);
    let groups = r.groups.len();
    let mut x = Feel { trades: vec![0.0; groups], moves: vec![Move::default(); OTHERS + KINDS], sets: vec![[0.0; 2]; groups], ..Feel::default() };
    let mut offers = vec![[0.0; 2]; groups];
    let mut loose = [0.0; 2];
    let mut odds: Vec<[f32; MAXP]> = vec![];
    let mut open = true;
    let mut holder = vec![NONE; groups];
    // The last menu counted. The same one comes back after every move on it.
    let mut menu = (u32::MAX, 0);
    let mut watch = |s: &State, p: usize, e: Event| match e {
        Event::Rolled(..) => {
            let v = value(net, r, s);
            open = v.iter().all(|&v| v < SURE);
            x.amnesty += (open && s.players().any(|q| q != p && !r.variant.collects(s, q) && s.owned(q).any(|i| s.level[i] > 0))) as u8 as f64;
            let before = odds.last().unwrap_or(&v);
            for g in (0..groups).filter(|&g| r.board[r.groups[g][0]].kind == Kind::Street) {
                let o = s.owner[r.groups[g][0]];
                let now = if o != NONE && s.has_set(r, o as usize, g) { o } else { NONE };
                if now != NONE && now != holder[g] {
                    x.sets[g][0] += 1.0;
                    x.sets[g][1] += before.iter().any(|&b| b > before[now as usize]) as u8 as f64;
                }
                holder[g] = now;
            }
            odds.push(v);
            for &i in r.deeds.iter().filter(|&&i| s.owner[i] != NONE) {
                let b = &r.board[i];
                if b.kind != Kind::Street || !s.has_set(r, s.owner[i] as usize, b.group) {
                    loose[0] += s.mort[i] as u8 as f64;
                    loose[1] += 1.0;
                }
            }
        }
        Event::Choice(o, i) => {
            if let Some(Act::Buy(sp)) = o.get(1).map(|o| o.act) {
                let x = &mut offers[r.board[sp].group];
                x[0] += matches!(o[i].act, Act::Buy(_)) as u8 as f64;
                x[1] += 1.0;
            }
            if s.debt.amount > 0 || !open {
                return;
            }
            if o[0].act == Act::Hold && std::mem::replace(&mut menu, (s.rolls, p)) == (s.rolls, p) {
                return;
            }
            x.close += weigh(net, r, p, o, i, &mut x.moves) as u8 as f64 / r.players as f64;
        }
        Event::Landed(sp) if r.board[sp].ownable() => {
            let o = s.owner[sp];
            let free = open && o != NONE && o as usize != p && !s.mort[sp] && !r.variant.collects(s, o as usize);
            x.let_off += free as u8 as f64;
            if free && s.level[sp] > 0 {
                x.dodges += 1.0;
                x.dodged += s.rent(r, sp, 0) as f64;
            }
        }
        Event::BuysFor(_) => x.bought_for += 1.0,
        Event::Deal(d) => {
            let mut seen = [false; 16];
            for sp in bits(d.moves).filter(|&x| x < CARD0) {
                seen[r.board[sp].group] = true;
            }
            for (t, s) in x.trades.iter_mut().zip(seen) {
                *t += s as u8 as f64;
            }
        }
        _ => {}
    };
    let mut g = Game::new(r, agents, rng);
    g.on_event = Some(&mut watch);
    g.play();
    let (s, deals) = (g.s, g.tally.deals);
    drop(g);
    let end = outcome(&s);
    (x.median, x.deals) = (s.rolls as f64, deals as f64);
    x.open = odds.iter().filter(|v| v.iter().all(|&v| v < SURE)).count() as f64;
    x.closed = odds.len() as f64 - x.open;
    let live = |v: &[f32; MAXP]| v.iter().all(|&v| v < SURE);
    for (i, v) in odds.iter().enumerate().filter(|(_, v)| live(v)) {
        let next = odds.get(i + 1).unwrap_or(&end);
        x.swings += (0..MAXP).any(|p| (next[p] - v[p]).abs() >= 0.1) as u8 as f64;
    }
    // A point clear, so two even players don't swap the lead every roll.
    let mut lead = usize::MAX;
    for v in odds.iter().filter(|v| live(v)) {
        let top = (0..MAXP).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        if lead == usize::MAX {
            lead = top;
        } else if top != lead && v[top] > v[lead] + 0.01 {
            lead = top;
            x.leads += 1.0;
        }
    }
    for p in 0..r.players {
        let mut down = false;
        let mut was = true;
        for v in odds.iter().chain([&end]) {
            // One that only happens once it's decided doesn't count.
            let counts = std::mem::replace(&mut was, live(v));
            if v[p] < 0.1 {
                down = true;
            } else if down && v[p] > 0.25 {
                down = false;
                x.rallies += counts as u8 as f64;
            }
        }
    }
    let won = s.winner != DRAW;
    x.stuck = !won as u8 as f64;
    if won {
        let w = s.winner as usize;
        x.early = (s.players().count() > 1) as u8 as f64;
        x.back = odds.iter().any(|v| v[w] < 0.1) as u8 as f64;
        let open: Vec<_> = odds.iter().filter(|v| live(v)).collect();
        x.path = MARKS.map(|m| open[(open.len() as f64 * m) as usize][w] as f64);
    }
    One { f: x, offers, loose, won }
}

pub fn feel(r: &Rules, net: &Arc<Net>, games: usize, threads: usize, seed: u64) -> Feel {
    let mut all = spread(threads, games, |i| one(r, net, seed * 1_000_003 + i as u64));
    let stuck = all.iter().filter(|x| !x.won).count() as f64 / games as f64;
    all.retain(|x| x.won);
    let games = all.len();
    eprintln!("never ends {:.2}%, open and closed below are finished games only", 100.0 * stuck);
    let mut rolls: Vec<f64> = all.iter().map(|x| x.f.median).collect();
    rolls.sort_unstable_by(f64::total_cmp);
    let n = games as f64;
    let sum = |f: &dyn Fn(&One) -> f64| all.iter().map(f).sum::<f64>();
    let mean = |f: &dyn Fn(&Feel) -> f64| sum(&|x| f(&x.f)) / n;
    let won = sum(&|x| x.won as u8 as f64).max(1.0);
    let rate = |f: &dyn Fn(&Feel) -> f64| 100.0 * mean(f) / mean(&|x| x.open).max(1.0);
    Feel {
        games: n,
        median: rolls[games / 2],
        long: rolls[games * 9 / 10],
        open: mean(&|x| x.open),
        closed: mean(&|x| x.closed),
        stuck: mean(&|x| x.stuck),
        close: rate(&|x| x.close),
        deals: mean(&|x| x.deals),
        bought_for: mean(&|x| x.bought_for),
        buys: (0..r.groups.len()).map(|g| sum(&|x| x.offers[g][0]) / sum(&|x| x.offers[g][1]).max(1.0)).collect(),
        trades: (0..r.groups.len()).map(|g| mean(&|x| x.trades[g])).collect(),
        swings: rate(&|x| x.swings),
        leads: rate(&|x| x.leads),
        rallies: rate(&|x| x.rallies),
        back: mean(&|x| x.back) * n / won,
        path: std::array::from_fn(|i| mean(&|x| x.path[i]) * n / won),
        early: mean(&|x| x.early),
        moves: (0..OTHERS + KINDS)
            .map(|k| Move {
                offered: mean(&|x| x.moves[k].offered),
                taken: mean(&|x| x.moves[k].taken),
                always: mean(&|x| x.moves[k].always),
                never: mean(&|x| x.moves[k].never),
            })
            .collect(),
        let_off: rate(&|x| x.let_off),
        dodges: rate(&|x| x.dodges),
        dodged: rate(&|x| x.dodged),
        amnesty: rate(&|x| x.amnesty),
        loose: sum(&|x| x.loose[0]) / sum(&|x| x.loose[1]).max(1.0),
        sets: (0..r.groups.len()).map(|g| [0, 1].map(|j| mean(&|x| x.sets[g][j]))).collect(),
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
    println!("open: {:.0} rolls while anyone can still win, then {:.0} after someone is past {:.0}%", f.open, f.closed, SURE * 100.0);
    println!("games that never end: {:.1}%", f.stuck * 100.0);
    println!("close calls: {:.1} per player per 100 open rolls, where the best two moves are within a point", f.close);
    println!("autopilot costs: {:.1} points per 100 open rolls from never thinking about any move", f.autopilot());
    println!("color groups worth buying: {} of {}", f.worthwhile(), f.buys.len());
    println!("winner's odds a quarter, half and three quarters through the open part: {}", f.path[..3].iter().map(|x| format!("{:.0}%", x * 100.0)).collect::<Vec<_>>().join(", "));
    println!("comebacks: {:.2} climbs from under 10% to over 25% per 100 open rolls, and {:.0}% of winners had been under 10%", f.rallies, f.back * 100.0);
    println!("big swings: {:.1} turns per 100 open rolls that move someone's odds 10+ points", f.swings);
    println!("lead changes: {:.1} per 100 open rolls", f.leads);
}

/// Adds a line to `runs/scores.tsv`, so every training run can be compared.
pub fn log(what: &str, f: &Feel) -> std::io::Result<()> {
    let path = std::path::Path::new("runs/scores.tsv");
    std::fs::create_dir_all("runs")?;
    let new = !path.exists();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    if new {
        writeln!(file, "when\twhat\topen\tdecided\tnever ends %\tclose calls per 100 open rolls\tautopilot per 100 open rolls\tgroups\todds at half of open %\todds at 3/4 of open %\tclimbs per 100 open rolls\twinners once under 10%\tswings per 100 open rolls\tlead changes per 100 open rolls")?;
    }
    let when = std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_secs());
    writeln!(
        file,
        "{when}\t{what}\t{:.0}\t{:.0}\t{:.2}\t{:.1}\t{:.1}\t{}\t{:.0}\t{:.0}\t{:.2}\t{:.0}\t{:.1}\t{:.1}",
        f.open, f.closed, f.stuck * 100.0, f.close, f.autopilot(), f.worthwhile(), f.path[1] * 100.0, f.path[2] * 100.0, f.rallies, f.back * 100.0, f.swings, f.leads
    )
}
