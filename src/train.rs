use crate::agent::{Agent, Brain, outcome, value};
use crate::features::{Features, extract};
use crate::game::Game;
use crate::net::{Adam, Net, PARAMS};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::state::{DRAW, MAXP, NONE, State};
use std::sync::{Arc, Barrier, Mutex, RwLock};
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

/// Training stops a game here, since very long ones teach little.
pub(crate) const CUT: u32 = 600;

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

pub(crate) struct Sample {
    pub s: State,
    pub y: [f32; MAXP],
}

pub(crate) struct Played {
    pub samples: Vec<Sample>,
    /// (style, wins above a fair share) per seat that used the current net.
    pub seats: Vec<(usize, f32)>,
    pub rolls: u32,
    deals: u32,
    draw: bool,
}

pub(crate) fn self_play(r: &Rules, net: &Arc<Net>, old: &[Arc<Net>], o: &Opts, lambda: f32, explore: f32, seed: u64) -> Played {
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
    // Cut short is not a tie. Learn from what the net makes of the position.
    let last = if g.s.winner == DRAW { value(net, r, &State { winner: NONE, ..g.s }) } else { outcome(&g.s) };
    let mut y = last;
    let mut samples: Vec<Sample> = Vec::with_capacity(trail.len());
    let mut ahead = last;
    for s in trail.into_iter().rev() {
        for i in 0..MAXP {
            y[i] = (1.0 - lambda) * ahead[i] + lambda * y[i];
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

/// Samples a thread takes at a time. Small, so slow cores don't hold up the rest.
const CHUNK: usize = 32;

/// Runs `steps` updates on random batches from `pool`. Returns the mean loss.
fn learn(r: &Rules, net: &mut Net, avg: &mut Net, adam: &mut Adam, pool: &[Sample], rng: &mut Rng, steps: usize, threads: usize, lr: f32) -> f32 {
    let size = 1024;
    let picks: Vec<u32> = (0..steps * size).map(|_| rng.below(pool.len()) as u32).collect();
    let shared = RwLock::new(net);
    let grads: Vec<Mutex<(Vec<f32>, f32)>> = (0..threads).map(|_| Mutex::new((vec![0.0; PARAMS], 0.0))).collect();
    let next = AtomicUsize::new(0);
    let gate = Barrier::new(threads);
    let mut loss = 0.0;
    let work = |t: usize, batch: &[u32]| {
        let w = shared.read().unwrap();
        let mut mine = grads[t].lock().unwrap();
        let (g, loss) = &mut *mine;
        let mut f = Features::default();
        loop {
            let at = next.fetch_add(CHUNK, Ordering::Relaxed);
            if at >= size {
                return;
            }
            for &i in &batch[at..at + CHUNK] {
                let x = &pool[i as usize];
                extract(r, &x.s, &mut f);
                *loss += w.backward(&f, &x.y, g);
            }
        }
    };
    std::thread::scope(|scope| {
        for t in 1..threads {
            let (work, gate, picks) = (&work, &gate, &picks);
            scope.spawn(move || {
                for batch in picks.chunks_exact(size) {
                    gate.wait();
                    work(t, batch);
                    gate.wait();
                }
            });
        }
        let mut sum = vec![0.0; PARAMS];
        for batch in picks.chunks_exact(size) {
            next.store(0, Ordering::Relaxed);
            gate.wait();
            work(0, batch);
            gate.wait();
            sum.fill(0.0);
            for g in &grads {
                let mut g = g.lock().unwrap();
                for (a, b) in sum.iter_mut().zip(&mut g.0) {
                    *a += *b / size as f32;
                    *b = 0.0;
                }
                loss += std::mem::take(&mut g.1) / size as f32;
            }
            let mut w = shared.write().unwrap();
            Net::finish(&mut sum);
            adam.step(&mut w.w, &sum, lr);
            w.refresh();
            for (a, w) in avg.w.iter_mut().zip(&w.w) {
                *a += (w - *a) * 0.015;
            }
        }
    });
    loss / steps as f32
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
    let tables: Vec<Rules> = o.tables.iter().map(|&n| Rules { max_rolls: CUT, ..r.seat(n) }).collect();
    let fresh_start = start.is_none();
    let mut net = start.unwrap_or_else(|| Net::new(o.seed));
    net.rules = r.id;
    let mut adam = Adam::new(PARAMS);
    // The average of recent weights plays. It's steadier than the latest ones.
    let mut avg = net.clone();
    let mut rng = Rng::new(o.seed ^ 0xABCD);
    let mut pool: Vec<Sample> = vec![];
    // About two rounds of games. Older positions teach what a weaker net thought.
    let cap = 120_000;
    let mut write = 0;
    let mut old: Vec<Arc<Net>> = if fresh_start { vec![] } else { vec![Arc::new(net.clone())] };
    let mut past: Vec<(f32, Arc<Net>)> = vec![];
    let begin = Instant::now();
    let mut report = 0.0;
    let mut iter = 0;
    println!("{:>6} {:>9} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6}  (fair {:.0}%)", "min", "games", "games/s", "study", "loss", "rolls", "deals", "draw%", 100.0 / r.players as f32);
    loop {
        let t = begin.elapsed().as_secs_f32() / 60.0;
        let done = (t / o.minutes).min(1.0);
        if t >= report || done >= 1.0 {
            let now = Arc::new(avg.clone());
            let brain = Brain::Net(now.clone());
            let (p, e) = duel(r, &Brain::Bot, &brain, 400, o.threads, 99);
            print!("{t:>6.1} {:>9}  a bot wins {:.1}% +-{:.1}", net.games, p * 100.0, e * 100.0);
            if let Some((then, n)) = past.iter().rev().find(|x| x.0 <= t / 2.0) {
                let (p, e) = duel(r, &brain, &Brain::Net(Arc::clone(n)), 600, o.threads, 99);
                print!("  vs itself at {then:.1} min {:.1}% +-{:.1}", p * 100.0, e * 100.0);
            }
            println!();
            past.push((t, now));
            avg.save(&o.out).unwrap();
            report = if t < 1.0 { t + 0.5 } else { t + (o.minutes / 15.0).max(1.0) };
        }
        if done >= 1.0 {
            return avg;
        }
        let anneal = 1.0 - done;
        let explore = o.explore * (0.15 + 0.85 * anneal);
        let shared = Arc::new(avg.clone());
        if iter % 40 == 39 {
            old.push(shared.clone());
        }
        // A net that knows nothing learns faster from who won than from its own guesses.
        let lambda = if fresh_start { o.lambda + (1.0 - o.lambda) * (1.0 - done / 0.6).max(0.0) } else { o.lambda };
        let seed = rng.next();
        let clock = Instant::now();
        let played = spread(o.threads, o.games, |i| self_play(&tables[i % tables.len()], &shared, &old, o, lambda, explore, seed.wrapping_add(i as u64)));
        let play = clock.elapsed().as_secs_f32();
        net.games += o.games as u64;
        let n = o.games as f32;
        let rolls = played.iter().map(|p| p.rolls as f32).sum::<f32>() / n;
        let deals = played.iter().map(|p| p.deals as f32).sum::<f32>() / n;
        let draws = played.iter().filter(|p| p.draw).count() as f32 / n * 100.0;
        learn_styles(&mut net.styles, played.iter().flat_map(|p| &p.seats));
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
        let steps = ((fresh as f32 * o.passes) as usize / 1024).max(1);
        let clock = Instant::now();
        let loss = learn(r, &mut net, &mut avg, &mut adam, &pool, &mut rng, steps, o.threads, o.lr * (0.05 + 0.95 * anneal));
        let study = clock.elapsed().as_secs_f32();
        net.refresh();
        avg.refresh();
        (avg.games, avg.styles) = (net.games, net.styles);
        iter += 1;
        if iter % 10 == 0 {
            println!("{:>6.1} {:>9} {:>7.0} {study:>6.2} {loss:>6.3} {rolls:>6.0} {deals:>6.1} {draws:>6.1}", begin.elapsed().as_secs_f32() / 60.0, net.games, o.games as f32 / (play + study));
        }
    }
}

/// Styles that win get played more. Nobody decides what fair haggling is.
pub(crate) fn learn_styles<'a>(styles: &mut [f32], seats: impl Iterator<Item = &'a (usize, f32)>) {
    let mut won = vec![(0.0f32, 0.0f32); styles.len()];
    for &(i, w) in seats {
        won[i].0 += w;
        won[i].1 += 1.0;
    }
    for (w, (sum, n)) in styles.iter_mut().zip(won) {
        if n > 0.0 {
            *w *= (sum / n * (n / (n + 20.0))).exp();
        }
    }
    let total: f32 = styles.iter().sum();
    for w in styles.iter_mut() {
        *w = (*w / total).max(0.004);
    }
    let total: f32 = styles.iter().sum();
    styles.iter_mut().for_each(|w| *w /= total);
}
