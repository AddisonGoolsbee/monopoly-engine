use crate::agent::{Agent, Brain, outcome, value};
use crate::features::{Features, extract};
use crate::game::Game;
use crate::net::{Adam, Net, PARAMS};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::state::{DRAW, MAXP, State};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Runs `f(0..n)` across threads and returns results in order.
pub fn spread<T: Send>(threads: usize, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return out;
                        }
                        out.push((i, f(i)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

pub struct Opts {
    pub minutes: f32,
    pub threads: usize,
    pub games: usize,
    pub lr: f32,
    pub lambda: f32,
    pub explore: f32,
    pub seed: u64,
    pub out: String,
    /// Table sizes to mix, one game each in turn.
    pub tables: Vec<usize>,
    /// Share of positions kept from each game.
    pub keep: f32,
    pub passes: f32,
}

struct Sample {
    s: State,
    y: [f32; MAXP],
}

struct Played {
    samples: Vec<Sample>,
    /// (style, wins above a fair share) per seat that used the current net.
    seats: Vec<(usize, f32)>,
    rolls: u32,
    deals: u32,
    draw: bool,
}

fn self_play(r: &Rules, net: &Arc<Net>, old: &[Arc<Net>], o: &Opts, explore: f32, seed: u64) -> Played {
    let mut rng = Rng::new(seed);
    let guest = (!old.is_empty() && rng.unit() < 0.2).then(|| (rng.below(r.players), old[rng.below(old.len())].clone()));
    let agents = (0..r.players)
        .map(|p| {
            let brain = match &guest {
                Some((q, n)) if *q == p => n.clone(),
                _ => net.clone(),
            };
            Agent::new(Brain::Net(brain), p, explore, Rng::new(rng.next()))
        })
        .collect();
    let mut g = Game::new(r, agents, Rng::new(rng.next()));
    g.trail = Some(vec![]);
    g.play();
    let trail = g.trail.take().unwrap();
    let last = outcome(&g.s);
    let mut y = last;
    let mut samples: Vec<Sample> = Vec::with_capacity(trail.len());
    let mut ahead = last;
    for s in trail.into_iter().rev() {
        for i in 0..MAXP {
            y[i] = (1.0 - o.lambda) * ahead[i] + o.lambda * y[i];
        }
        ahead = value(net, r, &s);
        if rng.unit() < o.keep {
            samples.push(Sample { s, y });
        }
    }
    let seats = g
        .agents
        .iter()
        .filter(|a| guest.as_ref().is_none_or(|x| x.0 != a.me))
        .map(|a| (a.style, last[a.me] - 1.0 / r.players as f32))
        .collect();
    Played { samples, seats, rolls: g.s.rolls, deals: g.tally.deals, draw: g.s.winner == DRAW }
}

fn learn(r: &Rules, net: &mut Net, adam: &mut Adam, batch: &[&Sample], threads: usize, lr: f32) -> f32 {
    let size = batch.len().div_ceil(threads);
    let w = &*net;
    let parts: Vec<(Vec<f32>, f32)> = std::thread::scope(|s| {
        let hs: Vec<_> = batch
            .chunks(size)
            .map(|c| {
                s.spawn(move || {
                    let mut g = vec![0.0; PARAMS];
                    let mut f = Features::default();
                    let mut loss = 0.0;
                    for x in c {
                        extract(r, &x.s, &mut f);
                        loss += w.backward(&f, &x.y, &mut g);
                    }
                    (g, loss)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![0.0; PARAMS];
    let mut loss = 0.0;
    for (pg, l) in parts {
        for (a, b) in g.iter_mut().zip(&pg) {
            *a += b;
        }
        loss += l;
    }
    let k = 1.0 / batch.len() as f32;
    for x in &mut g {
        *x *= k;
    }
    adam.step(&mut net.w, &g, lr);
    net.refresh();
    loss * k
}

/// Win rate of one seat of `a` against a table of `b`. Fair share is 1/players.
pub fn duel(r: &Rules, a: &Brain, b: &Brain, games: usize, threads: usize, seed: u64) -> (f32, f32) {
    let wins: f32 = spread(threads, games, |i| {
        let seat = i % r.players;
        let mut rng = Rng::new(seed ^ (i as u64) << 20);
        let agents = (0..r.players)
            .map(|p| Agent::new(if p == seat { a.clone() } else { b.clone() }, p, 0.0, Rng::new(rng.next())))
            .collect();
        let mut g = Game::new(r, agents, Rng::new(rng.next()));
        g.play();
        outcome(&g.s)[seat]
    })
    .iter()
    .sum();
    let p = wins / games as f32;
    (p, 1.96 * (p * (1.0 - p) / games as f32).sqrt())
}

pub fn train(r: &Rules, start: Option<Net>, o: &Opts) -> Net {
    let tables: Vec<Rules> = o.tables.iter().map(|&n| r.seat(n)).collect();
    let mut net = start.unwrap_or_else(|| Net::new(o.seed));
    net.rules = r.id;
    let mut adam = Adam::default();
    let mut rng = Rng::new(o.seed ^ 0xABCD);
    let mut pool: Vec<Sample> = vec![];
    let cap = 400_000;
    let mut write = 0;
    let mut old: Vec<Arc<Net>> = vec![];
    let mut past: Vec<(f32, Arc<Net>)> = vec![];
    let begin = Instant::now();
    let mut report = 0.0;
    let mut iter = 0;
    println!("{:>6} {:>9} {:>7} {:>6} {:>6} {:>6} {:>6}  (fair {:.0}%)", "min", "games", "games/s", "loss", "rolls", "deals", "draw%", 100.0 / r.players as f32);
    loop {
        let t = begin.elapsed().as_secs_f32() / 60.0;
        let done = (t / o.minutes).min(1.0);
        if t >= report || done >= 1.0 {
            let now = Arc::new(net.clone());
            let brain = Brain::Net(now.clone());
            let (p, e) = duel(r, &brain, &Brain::Bot, 400, o.threads, 99);
            print!("{t:>6.1} {:>9}  vs bot {:.1}% +-{:.1}", net.games, p * 100.0, e * 100.0);
            if let Some((then, n)) = past.iter().rev().find(|x| x.0 <= t / 2.0) {
                let (p, e) = duel(r, &brain, &Brain::Net(Arc::clone(n)), 600, o.threads, 99);
                print!("  vs itself at {then:.1} min {:.1}% +-{:.1}", p * 100.0, e * 100.0);
            }
            println!();
            past.push((t, now));
            net.save(&o.out).unwrap();
            report = if t < 1.0 { t + 0.5 } else { t + (o.minutes / 15.0).max(1.0) };
        }
        if done >= 1.0 {
            return net;
        }
        let anneal = 1.0 - done;
        let explore = o.explore * (0.15 + 0.85 * anneal);
        let shared = Arc::new(net.clone());
        if iter % 40 == 39 {
            old.push(shared.clone());
        }
        let seed = rng.next();
        let clock = Instant::now();
        let played = spread(o.threads, o.games, |i| self_play(&tables[i % tables.len()], &shared, &old, o, explore, seed.wrapping_add(i as u64)));
        let speed = o.games as f32 / clock.elapsed().as_secs_f32();
        net.games += o.games as u64;
        let n = o.games as f32;
        let rolls = played.iter().map(|p| p.rolls as f32).sum::<f32>() / n;
        let deals = played.iter().map(|p| p.deals as f32).sum::<f32>() / n;
        let draws = played.iter().filter(|p| p.draw).count() as f32 / n * 100.0;
        learn_styles(&mut net, played.iter().flat_map(|p| &p.seats));
        let mut fresh = 0;
        for x in played.into_iter().flat_map(|p| p.samples) {
            fresh += 1;
            if pool.len() < cap {
                pool.push(x);
            } else {
                pool[write] = x;
                write = (write + 1) % cap;
            }
        }
        let size = 1024;
        let steps = ((fresh as f32 * o.passes) as usize / size).max(1);
        let mut loss = 0.0;
        for _ in 0..steps {
            let batch: Vec<&Sample> = (0..size).map(|_| &pool[rng.below(pool.len())]).collect();
            loss += learn(r, &mut net, &mut adam, &batch, o.threads, o.lr * (0.05 + 0.95 * anneal));
        }
        iter += 1;
        if iter % 10 == 0 {
            println!("{:>6.1} {:>9} {speed:>7.0} {:>6.3} {rolls:>6.0} {deals:>6.1} {draws:>6.1}", begin.elapsed().as_secs_f32() / 60.0, net.games, loss / steps as f32);
        }
    }
}

/// Styles that win get played more. Nobody decides what fair haggling is.
fn learn_styles<'a>(net: &mut Net, seats: impl Iterator<Item = &'a (usize, f32)>) {
    let mut won = vec![(0.0f32, 0.0f32); net.styles.len()];
    for &(i, w) in seats {
        won[i].0 += w;
        won[i].1 += 1.0;
    }
    for (w, (sum, n)) in net.styles.iter_mut().zip(won) {
        if n > 0.0 {
            *w *= (sum / n * (n / (n + 20.0))).exp();
        }
    }
    let total: f32 = net.styles.iter().sum();
    for w in &mut net.styles {
        *w = (*w / total).max(0.004);
    }
    let total: f32 = net.styles.iter().sum();
    net.styles.iter_mut().for_each(|w| *w /= total);
}
