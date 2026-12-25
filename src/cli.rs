use clap::{Parser, Subcommand};
use crate::agent::{Agent, Brain};
use crate::feel::{feel, log, show};
use crate::game::Game;
use crate::net::Net;
use crate::rng::Rng;
use crate::rules::Rules;
use crate::{beat, regret, report, train, view};
use std::sync::Arc;

const MODEL: &str = "models/config.bin";
/// Games played to score a net after training.
const SCORED: usize = 2000;

#[derive(Parser)]
#[command(about = "Monopoly rules lab: change config.toml, retrain, see how the game plays")]
struct Cli {
    #[arg(long, global = true, default_value = "config.toml")]
    config: String,
    #[arg(long, global = true, default_value_t = std::thread::available_parallelism().map_or(4, |n| n.get()))]
    threads: usize,
    #[arg(long, global = true, default_value_t = 1)]
    seed: u64,
    /// Table size, overriding the config. For training see --tables
    #[arg(long, global = true, value_parser = clap::value_parser!(u8).range(2..=6))]
    players: Option<u8>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Learn by self-play
    Train {
        #[arg(long, default_value = MODEL)]
        out: String,
        /// Start from another model, the fast way after a rule change
        #[arg(long)]
        from: Option<String>,
        #[arg(long, default_value_t = 10.0)]
        minutes: f32,
        #[arg(long, default_value_t = 512)]
        games: usize,
        #[arg(long, default_value_t = 0.001)]
        lr: f32,
        #[arg(long, default_value_t = 0.8)]
        lambda: f32,
        #[arg(long, default_value_t = 0.01)]
        explore: f32,
        /// 1 grades haggling only on who won. Lower leans on the odds along the way
        #[arg(long, default_value_t = train::PATIENCE)]
        patience: f32,
        #[arg(long, default_value_t = 32)]
        width: usize,
        #[arg(long)]
        deep: bool,
        #[arg(long)]
        shared: bool,
        #[arg(long)]
        left: bool,
        #[arg(long)]
        slim: bool,
        #[arg(long, default_value_t = 0.0)]
        bots: f32,
        /// Nets to play against now and then, like ones `beat` made
        #[arg(long, value_delimiter = ',')]
        rivals: Vec<String>,
        /// Train for this many games instead of by the clock
        #[arg(long)]
        total: Option<usize>,
        /// Table sizes to train on, all mixed together
        #[arg(long, value_delimiter = ',', default_value = "2,3,4,5", value_parser = clap::value_parser!(u8).range(2..=6))]
        tables: Vec<u8>,
        #[arg(long, default_value_t = 0.4)]
        keep: f32,
        #[arg(long, default_value_t = 2.0)]
        passes: f32,
    },
    /// One seat of A against a table of B. Each is a model path, "bot" or "random"
    Duel {
        a: String,
        b: String,
        #[arg(long, default_value_t = 2000)]
        games: usize,
    },
    /// How beatable a net is: trains a challenger against it, then scores that
    Beat {
        #[arg(default_value = MODEL)]
        model: String,
        /// Games the challenger trains for. More finds more, so compare nets at the same number
        #[arg(long, default_value_t = 300_000)]
        games: usize,
        /// Fresh games to score it on
        #[arg(long, default_value_t = 40_000)]
        scored: usize,
        #[arg(long, default_value = "runs/challenger.bin")]
        out: String,
        /// Score this challenger instead of training one
        #[arg(long)]
        with: Option<String>,
    },
    /// Whether players are leaving anything on the table when they haggle: plays
    /// out every move they could have made
    Regret {
        #[arg(default_value = MODEL)]
        model: String,
        #[arg(long, default_value_t = 1000)]
        games: usize,
    },
    /// How the players behave under these rules
    Report {
        #[arg(default_value = MODEL)]
        model: String,
        #[arg(long, default_value_t = 2000)]
        games: usize,
    },
    /// Print one game move by move
    Watch {
        #[arg(default_value = MODEL)]
        model: String,
    },
    /// Write one game as a page you can step through
    View {
        #[arg(default_value = MODEL)]
        model: String,
        /// Open it in the browser
        #[arg(long)]
        open: bool,
    },
    /// Games per second
    Bench {
        who: String,
        #[arg(long, default_value_t = 2000)]
        games: usize,
    },
}

/// Any net can play any rules, just not well, so this only warns.
fn load(r: &Rules, path: &str) -> Result<Net, String> {
    let net = Net::load(path)?;
    if net.rules != r.id {
        eprintln!("note: {path} was trained on different rules. To retrain: train --from {path}");
    }
    Ok(net)
}

fn brain(r: &Rules, s: &str) -> Result<Brain, String> {
    Ok(match s {
        "bot" => Brain::Bot,
        "random" => Brain::Random,
        path => Brain::Net(Arc::new(load(r, path)?)),
    })
}

/// The whole command line. `rules` reads a config file, so another ruleset can
/// use every command here with its own config.
pub fn main(rules: impl Fn(&str) -> Result<Rules, String>) {
    main_with(rules, |_| None)
}

/// `main` for a ruleset that makes its own nets. `net` gets the config path,
/// and its answer plays whenever no model is named.
pub fn main_with(rules: impl Fn(&str) -> Result<Rules, String>, net: impl Fn(&str) -> Option<Result<Net, String>>) {
    if let Err(e) = run(Cli::parse(), rules, net) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run(c: Cli, rules: impl Fn(&str) -> Result<Rules, String>, own: impl Fn(&str) -> Option<Result<Net, String>>) -> Result<(), String> {
    if !std::path::Path::new(&c.config).exists() {
        return Err(format!("no {}. Start with: cp config.example.toml config.toml", c.config));
    }
    let mut r = rules(&c.config)?;
    if let Some(n) = c.players {
        r = r.seat(n as usize);
    }
    let load = |r: &Rules, path: &str| match own(&c.config).filter(|_| path == MODEL) {
        Some(net) => net,
        None => load(r, path),
    };
    match c.cmd {
        Cmd::Train { out, from, minutes, games, lr, lambda, explore, patience, width, deep, shared, left, slim, bots, rivals, total, tables, keep, passes } => {
            let start = from.map(|f| Net::load(&f)).transpose()?;
            let rivals = rivals.iter().map(|f| Net::load(f).map(Arc::new)).collect::<Result<_, _>>()?;
            let o = train::Opts { luck: false, shape: crate::net::Shape { width, deep, shared, left, slim }, bots, rivals, total, minutes, threads: c.threads, games, lr, lambda, explore, patience, seed: c.seed, out, tables: tables.iter().map(|&n| n as usize).collect(), keep, passes };
            let net = Arc::new(train::train(&r, start, &o));
            let f = feel(&r, &net, SCORED, c.threads, 5);
            show(&f);
            log(&format!("train {} {minutes} min", o.out), &f).map_err(|e| format!("runs/scores.tsv: {e}"))?;
        }
        Cmd::Duel { a, b, games } => {
            let (p, e) = train::duel(&r, &brain(&r, &a)?, &brain(&r, &b)?, games, c.threads, c.seed);
            println!("{a} wins {:.1}% +-{:.1} (fair {:.1}%)", p * 100.0, e * 100.0, 100.0 / r.players as f32);
        }
        Cmd::Beat { model, games, scored, out, with } => {
            let champ = Arc::new(load(&r, &model)?);
            let o = train::Opts { threads: c.threads, seed: c.seed, luck: true, ..train::Opts::default() };
            let x = match &with {
                Some(path) => load(&r, path)?,
                None => {
                    let x = beat::challenge(&r, &champ, games, &o);
                    x.save(&out).map_err(|e| format!("{out}: {e}"))?;
                    x
                }
            };
            let (p, e) = beat::score(&r, &x, &champ, scored, c.threads, c.seed ^ 0xF4E5);
            println!("{model}: the challenger wins {:.1}% +-{:.1} (fair {:.1}%)", p * 100.0, e * 100.0, 100.0 / r.players as f32);
        }
        Cmd::Regret { model, games } => regret::show(&r, &Arc::new(load(&r, &model)?), games, c.threads, c.seed),
        Cmd::Report { model, games } => report::report(&r, &Arc::new(load(&r, &model)?), games, c.threads, c.seed),
        Cmd::Watch { model } => report::watch(&r, &Arc::new(load(&r, &model)?), c.seed),
        Cmd::View { model, open } => {
            let path = view::view(&r, &Arc::new(load(&r, &model)?), c.seed, &model)?;
            println!("{path}");
            if open && !std::process::Command::new("open").arg(&path).status().map_err(|e| format!("open: {e}"))?.success() {
                return Err(format!("could not open {path}"));
            }
        }
        Cmd::Bench { who, games } => {
            let b = brain(&r, &who)?;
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
