mod agent;
mod features;
mod game;
mod net;
mod options;
mod report;
mod rng;
mod rules;
mod state;
#[cfg(test)]
mod tests;
mod trade;
mod train;

use agent::{Agent, Brain};
use clap::{Parser, Subcommand};
use game::Game;
use net::Net;
use rng::Rng;
use rules::Rules;
use std::sync::Arc;

#[derive(Parser)]
#[command(about = "Monopoly rules lab: change a rules file, retrain, see how the game plays")]
struct Cli {
    #[arg(long, global = true, default_value = "rules/remix.toml")]
    rules: String,
    #[arg(long, global = true, default_value_t = std::thread::available_parallelism().map_or(4, |n| n.get()))]
    threads: usize,
    #[arg(long, global = true, default_value_t = 1)]
    seed: u64,
    /// Table size, overriding the rules file. For training see --tables
    #[arg(long, global = true, value_parser = clap::value_parser!(u8).range(2..=6))]
    players: Option<u8>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Learn by self-play
    Train {
        #[arg(long)]
        out: String,
        /// Start from another model, the fast way after a rule change
        #[arg(long)]
        from: Option<String>,
        #[arg(long, default_value_t = 10.0)]
        minutes: f32,
        #[arg(long, default_value_t = 256)]
        games: usize,
        #[arg(long, default_value_t = 0.001)]
        lr: f32,
        #[arg(long, default_value_t = 0.8)]
        lambda: f32,
        #[arg(long, default_value_t = 0.01)]
        explore: f32,
        /// Table sizes to train on, all mixed together
        #[arg(long, value_delimiter = ',', default_value = "2,3,4,5", value_parser = clap::value_parser!(u8).range(2..=6))]
        tables: Vec<u8>,
        #[arg(long, default_value_t = 0.4)]
        keep: f32,
        #[arg(long, default_value_t = 4.0)]
        passes: f32,
    },
    /// One seat of A against a table of B. Each is a model path, "bot" or "random"
    Duel {
        a: String,
        b: String,
        #[arg(long, default_value_t = 2000)]
        games: usize,
    },
    /// How the players behave under these rules
    Report {
        model: String,
        #[arg(long, default_value_t = 2000)]
        games: usize,
    },
    /// Print one game move by move
    Watch { model: String },
    /// Games per second
    Bench {
        who: String,
        #[arg(long, default_value_t = 2000)]
        games: usize,
    },
}

fn brain(s: &str) -> Result<Brain, String> {
    Ok(match s {
        "bot" => Brain::Bot,
        "random" => Brain::Random,
        path => Brain::Net(Arc::new(Net::load(path)?)),
    })
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run(c: Cli) -> Result<(), String> {
    let mut r = Rules::load(&c.rules)?;
    if let Some(n) = c.players {
        r = r.seat(n as usize);
    }
    match c.cmd {
        Cmd::Train { out, from, minutes, games, lr, lambda, explore, tables, keep, passes } => {
            let start = from.map(|f| Net::load(&f)).transpose()?;
            let o = train::Opts { minutes, threads: c.threads, games, lr, lambda, explore, seed: c.seed, out, tables: tables.iter().map(|&n| n as usize).collect(), keep, passes };
            train::train(&r, start, &o);
        }
        Cmd::Duel { a, b, games } => {
            let (p, e) = train::duel(&r, &brain(&a)?, &brain(&b)?, games, c.threads, c.seed);
            println!("{a} wins {:.1}% +-{:.1} (fair {:.1}%)", p * 100.0, e * 100.0, 100.0 / r.players as f32);
        }
        Cmd::Report { model, games } => report::report(&r, &Arc::new(Net::load(&model)?), games, c.threads, c.seed),
        Cmd::Watch { model } => report::watch(&r, &Arc::new(Net::load(&model)?), c.seed),
        Cmd::Bench { who, games } => {
            let b = brain(&who)?;
            let t = std::time::Instant::now();
            let rolls: u32 = train::spread(c.threads, games, |i| {
                let mut rng = Rng::new(c.seed + i as u64);
                let agents = (0..r.players).map(|p| Agent::new(b.clone(), p, 0.0, Rng::new(rng.next()))).collect();
                let mut g = Game::new(&r, agents, Rng::new(rng.next()));
                g.play();
                g.s.rolls
            })
            .iter()
            .sum();
            let s = t.elapsed().as_secs_f64();
            println!("{:.0} games/s, {:.0} rolls/game, {} threads", games as f64 / s, rolls as f64 / games as f64, c.threads);
        }
    }
    Ok(())
}
