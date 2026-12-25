use crate::agent::{Agent, Brain, outcome, value};
use crate::features::{Features, extract};
use crate::game::Game;
use crate::haggle::{ASKS, Haggler, Said, TAKE, WEIGHTS};
use crate::net::{Adam, LOCKS, Net, PARAMS};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::search::QUICK;
use crate::state::{DRAW, MAXP, NONE, State};
use std::sync::{Arc, Barrier, Mutex, RwLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::ops::Range;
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

/// How much haggling is graded on who won, against the odds along the way.
pub const PATIENCE: f32 = 0.98;

pub struct Opts {
    pub minutes: f32,
    pub threads: usize,
    pub games: usize,
    pub lr: f32,
    pub lambda: f32,
    pub explore: f32,
    /// `PATIENCE`, unless testing another.
    pub patience: f32,
    /// Take the luck of the dice out of what games teach.
    pub luck: bool,
    /// Only learn what positions are worth when some groups can't be traded.
    pub never: bool,
    /// Share of games where that comes up, next to normal ones.
    pub locks: f32,
    /// Nets that show up as an opponent in some of the games.
    pub rivals: Vec<Arc<Net>>,
    /// Games to train for, instead of minutes.
    pub total: Option<usize>,
    pub seed: u64,
    pub out: String,
    /// Table sizes to mix, one game each in turn.
    pub tables: Vec<usize>,
    /// Share of positions kept from each game.
    pub keep: f32,
    pub passes: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { minutes: 10.0, threads: 1, games: 512, lr: 0.001, lambda: 0.8, explore: 0.01, patience: PATIENCE, luck: false, never: false, locks: 0.0, rivals: vec![], total: None, seed: 1, out: String::new(), tables: vec![2, 3, 4, 5], keep: 0.4, passes: 2.0 }
    }
}

pub(crate) struct Sample {
    pub s: State,
    pub y: [f32; MAXP],
    /// The one seat whose odds matter, if not everyone's.
    pub only: Option<usize>,
}

pub(crate) struct Played {
    pub samples: Vec<Sample>,
    /// Everything said by players using the current net, graded.
    pub said: Vec<Said>,
    pub rolls: u32,
    offers: u32,
    deals: u32,
    draw: bool,
    /// Everyone's share of the win.
    pub won: [f32; MAXP],
}

pub(crate) fn self_play(r: &Rules, net: &Arc<Net>, old: &[Arc<Net>], o: &Opts, lambda: f32, explore: f32, seed: u64) -> Played {
    let mut rng = Rng::new(seed);
    if !o.rivals.is_empty() && rng.unit() < 0.4 {
        let me = rng.below(r.players);
        let rival = o.rivals[rng.below(o.rivals.len())].against(me, net);
        let agents = (0..r.players)
            .map(|p| Agent::new(Brain::Net(if p == me { rival.clone() } else { net.clone() }), p, if p == me { 0.0 } else { explore }, Rng::new(rng.next())))
            .collect();
        return learn_from(r, net, agents, !(1 << me), None, o, lambda, rng);
    }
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
    let learns = guest.map_or(u8::MAX, |x: (usize, Arc<Net>)| !(1 << x.0));
    learn_from(r, net, agents, learns, None, o, lambda, rng)
}

/// Plays one game and grades it with `net`. `learns` has a bit for every seat
/// whose haggling counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn learn_from(r: &Rules, net: &Arc<Net>, agents: Vec<Agent>, learns: u8, only: Option<usize>, o: &Opts, lambda: f32, mut rng: Rng) -> Played {
    let mut g = Game::new(r, agents, Rng::new(rng.next()));
    g.trail = Some(vec![]);
    g.book.effort = QUICK;
    r.variant.start(&mut g);
    if o.never || rng.unit() < o.locks {
        g.trail = None;
        let from = 10 + rng.below(150) as u32;
        while !g.s.over() && g.s.rolls < from {
            g.step();
        }
        let mut groups: Vec<usize> = (0..r.groups.len()).filter(|&x| !g.s.built(r, x) && r.groups[x].iter().any(|&sp| g.s.owner[sp] != NONE)).collect();
        rng.shuffle(&mut groups);
        // Deals are mostly over groups more than one player has a piece of.
        groups.sort_by_key(|&x| {
            let has = r.groups[x].iter().filter(|&&sp| g.s.owner[sp] != NONE).fold(0u8, |m, &sp| m | 1 << g.s.owner[sp]);
            has.count_ones() < 2
        });
        groups.truncate(1 + rng.below(2));
        g.s.locked = groups.iter().fold(0, |m, x| m | 1 << x);
        g.trail = Some(vec![]);
    }
    g.luck = o.luck.then(|| (net.clone(), [0.0; MAXP]));
    g.go_on();
    let trail = g.trail.take().unwrap();
    let end = g.luck.as_ref().map_or([0.0; MAXP], |x| x.1);
    // Cut short is not a tie. Learn from what the net makes of the position.
    let won = if g.s.winner == DRAW { value(net, r, &State { winner: NONE, ..g.s }) } else { outcome(&g.s) };
    // Everything below is odds less the luck so far, so the dice don't count.
    let fair = |v: [f32; MAXP], luck: &[f32; MAXP]| -> [f32; MAXP] { std::array::from_fn(|i| v[i] - luck[i]) };
    let last = fair(won, &end);
    let mut y = last;
    let mut samples: Vec<Sample> = Vec::with_capacity(trail.len());
    let mut ahead = last;
    // Haggling is graded on how the game went from there. Leaning a little on
    // later odds takes out some of the luck.
    let mut then = vec![last; trail.len() + 1];
    for (at, s) in trail.into_iter().enumerate().rev() {
        then[at] = std::array::from_fn(|i| ahead[i] + o.patience * (then[at + 1][i] - ahead[i]));
        for i in 0..MAXP {
            y[i] = (1.0 - lambda) * ahead[i] + lambda * y[i];
        }
        let luck = &g.lucks[at];
        ahead = fair(value(net, r, &s), luck);
        if rng.unit() < o.keep {
            samples.push(Sample { s, y: std::array::from_fn(|i| y[i] + luck[i]), only });
        }
    }
    let mut said = vec![];
    for a in g.agents.iter_mut().filter(|a| learns >> a.me & 1 == 1) {
        // The position they spoke in is the one before `at`.
        said.extend(a.said.drain(..).map(|x| Said { grade: then[x.at - 1][a.me] + x.luck - x.before, ..x }));
    }
    Played { samples, said, rolls: g.s.rolls, offers: g.tally.offers, deals: g.tally.deals, draw: g.s.winner == DRAW, won: last }
}

/// Samples a thread takes at a time. Small, so slow cores don't hold up the rest.
const CHUNK: usize = 32;

/// Runs `steps` updates on random batches from `pool`. Returns the mean loss.
pub(crate) fn learn(r: &Rules, net: &mut Net, avg: &mut Net, adam: &mut Adam, pool: &[Sample], rng: &mut Rng, steps: usize, threads: usize, lr: f32, part: Range<usize>) -> f32 {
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
                *loss += w.backward(&f, &x.y, x.only, g);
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
            sum[..part.start].fill(0.0);
            sum[part.end..].fill(0.0);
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
    let mut talk = Adam::new(WEIGHTS);
    let mut said: Vec<Said> = vec![];
    let before = net.games;
    let mut look = Look::default();
    let mut looked = 0.0;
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
    Look::head();
    loop {
        let t = begin.elapsed().as_secs_f32() / 60.0;
        let done = o.total.map_or(t / o.minutes, |n| (net.games - before) as f32 / n as f32).min(1.0);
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
        let mut played = spread(o.threads, o.games, |i| self_play(&tables[i % tables.len()], &shared, &old, o, lambda, explore, seed.wrapping_add(i as u64)));
        let play = clock.elapsed().as_secs_f32();
        net.games += o.games as u64;
        played.iter().for_each(|p| look.add(p));
        said.extend(played.iter_mut().flat_map(|p| p.said.drain(..)));
        if o.never {
            said.clear();
        }
        learn_haggling(&mut net.haggler, &mut talk, &mut said, anneal, &mut rng);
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
        let loss = if o.lr > 0.0 { learn(r, &mut net, &mut avg, &mut adam, &pool, &mut rng, steps, o.threads, o.lr * (0.05 + 0.95 * anneal), if o.never { LOCKS } else { 0..PARAMS }) } else { 0.0 };
        let study = clock.elapsed().as_secs_f32();
        net.refresh();
        avg.refresh();
        (avg.games, avg.haggler) = (net.games, net.haggler.clone());
        assert!(loss.is_finite() && net.w.iter().chain(&net.haggler.w).all(|x| x.is_finite()), "training blew up");
        look.loss += loss;
        look.rounds += 1.0;
        look.secs += play + study;
        iter += 1;
        let now = begin.elapsed().as_secs_f32();
        if now - looked >= 15.0 {
            looked = now;
            std::mem::take(&mut look).show(now / 60.0, net.games);
        }
    }
}

/// Things said between two rounds of learning to haggle. One game says little
/// about any of them, so it takes a lot.
const ENOUGH: usize = 16_384;

/// Learns to haggle once enough has been said.
pub(crate) fn learn_haggling(h: &mut Haggler, adam: &mut Adam, said: &mut Vec<Said>, anneal: f32, rng: &mut Rng) {
    if said.len() >= ENOUGH {
        h.learn(adam, said, 0.002 * (0.1 + 0.9 * anneal), 0.003 + 0.007 * anneal, rng);
        said.clear();
    }
}

/// What players said since the last look, and how the games went.
#[derive(Default)]
pub(crate) struct Look {
    games: f32,
    rolls: f32,
    offers: f32,
    deals: f32,
    cut: f32,
    pub loss: f32,
    pub rounds: f32,
    pub secs: f32,
    asks: Vec<f32>,
    opens: f32,
    answers: [f32; 3],
}

impl Look {
    pub fn head() {
        println!("{:>6} {:>9} {:>7} {:>6} {:>6} {:>5} {:>7} {:>6} {:>6} {:>5} {:<5} {:>5} {:>7} {:>5}", "min", "games", "games/s", "loss", "rolls", "cut%", "offers", "deals", "opens", "asks", "", "takes", "counters", "walks");
    }

    pub fn add(&mut self, p: &Played) {
        self.games += 1.0;
        self.rolls += p.rolls as f32;
        self.offers += p.offers as f32;
        self.deals += p.deals as f32;
        self.cut += p.draw as u8 as f32;
        for x in &p.said {
            let ask = ASKS.get(x.did);
            if x.facts[0] == 1.0 {
                self.opens += 1.0;
                self.asks.extend(ask);
            } else {
                self.answers[if x.did == TAKE { 0 } else if ask.is_some() { 1 } else { 2 }] += 1.0;
            }
        }
    }

    pub fn show(&self, minutes: f32, games: u64) {
        let n = self.asks.len().max(1) as f32;
        let mean = self.asks.iter().sum::<f32>() / n;
        let sd = (self.asks.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt();
        let all = self.answers.iter().sum::<f32>().max(1.0) / 100.0;
        let [yes, counter, no] = self.answers.map(|x| x / all);
        let g = self.games;
        println!(
            "{minutes:>6.2} {games:>9} {:>7.0} {:>6.3} {:>6.0} {:>5.1} {:>7.1} {:>6.1} {:>5.0}% {:>4.0}% +-{:<3.0} {yes:>4.0}% {counter:>6.0}% {no:>4.0}%",
            g / self.secs, self.loss / self.rounds, self.rolls / g, 100.0 * self.cut / g, self.offers / g, self.deals / g, 100.0 * self.asks.len() as f32 / self.opens.max(1.0), mean * 100.0, sd * 100.0
        );
    }
}
