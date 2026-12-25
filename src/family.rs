//! One net for a whole family of rulesets, so trying a mix of rules takes no
//! training.
//!
//! It's a normal net plus a patch for each rule. For a given ruleset, the
//! patches of the rules that are on get added to the weights, and out comes a
//! plain `Net` that plays as fast as any other. Everything is trained together,
//! on games under many different mixes.

use crate::haggle::{Haggler, Said, WEIGHTS};
use crate::net::{Adam, Net, adam_step, PARAMS};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::train::{CUT, Opts, Played, Sample, learn_haggling, self_play, spread};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

/// How far each rule is turned on, in the order of `Family::names`. 0 is off.
pub type Mix = Vec<f32>;

/// Samples that share a ruleset within a batch, and batches of those per step.
const CHUNK: usize = 64;
const CHUNKS: usize = 16;
/// Weights a thread updates at a time.
const PART: usize = 4096;

#[derive(Clone)]
pub struct Family {
    pub names: Vec<String>,
    /// The base net, then one patch per rule.
    w: Vec<f32>,
    /// Shared by every ruleset.
    haggler: Haggler,
    games: u64,
}

fn blend(out: &mut [f32], w: &[f32], mix: &[f32]) {
    out.copy_from_slice(&w[..PARAMS]);
    for (patch, &on) in w[PARAMS..].chunks_exact(PARAMS).zip(mix) {
        if on != 0.0 {
            for (o, p) in out.iter_mut().zip(patch) {
                *o = p.mul_add(on, *o);
            }
        }
    }
}

impl Family {
    pub fn new(base: &Net, names: &[&str]) -> Self {
        let mut w = base.w.clone();
        w.resize(PARAMS * (1 + names.len()), 0.0);
        Family { names: names.iter().map(|n| n.to_string()).collect(), w, haggler: base.haggler.clone(), games: base.games }
    }

    /// The same family for another list of rules. New ones start blank.
    pub fn fit(self, names: &[&str]) -> Self {
        let mut w = self.w[..PARAMS].to_vec();
        for n in names {
            match self.names.iter().position(|x| x == n) {
                Some(i) => w.extend(&self.w[PARAMS * (i + 1)..PARAMS * (i + 2)]),
                None => w.resize(w.len() + PARAMS, 0.0),
            }
        }
        Family { names: names.iter().map(|n| n.to_string()).collect(), w, ..self }
    }

    pub fn net(&self, r: &Rules, mix: &[f32]) -> Net {
        assert_eq!(mix.len(), self.names.len());
        let mut net = Net::new(0);
        blend(&mut net.w, &self.w, mix);
        net.refresh();
        (net.haggler, net.games, net.rules) = (self.haggler.clone(), self.games, r.id);
        net
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(f, "{} {} {}", PARAMS, self.games, self.names.join(" "))?;
        for x in self.haggler.w.iter().chain(&self.w) {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let mut b = vec![];
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut b)).map_err(|e| format!("{path}: {e}"))?;
        let bad = || format!("{path}: not a rule family this version can read");
        let end = b.iter().position(|&c| c == b'\n').ok_or_else(bad)?;
        let head = std::str::from_utf8(&b[..end]).map_err(|_| bad())?;
        let mut head = head.split(' ').filter(|x| !x.is_empty());
        let params: usize = head.next().and_then(|x| x.parse().ok()).ok_or_else(bad)?;
        let games = head.next().and_then(|x| x.parse().ok()).ok_or_else(bad)?;
        let names: Vec<String> = head.map(String::from).collect();
        let x: Vec<f32> = b[end + 1..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        if params != PARAMS || x.len() != WEIGHTS + PARAMS * (1 + names.len()) {
            return Err(bad());
        }
        let (talk, w) = x.split_at(WEIGHTS);
        Ok(Family { names, w: w.to_vec(), haggler: Haggler { w: talk.to_vec() }, games })
    }

    /// Learns every ruleset in `tables` at once.
    pub fn train(self, tables: &[(Rules, Mix)], o: &Opts) -> Family {
        let tables: Vec<(Rules, &Mix)> = tables.iter().map(|(r, m)| (Rules { max_rolls: CUT, ..r.clone() }, m)).collect();
        let mut now = self;
        let mut avg = now.clone();
        let mut adam = Adam::new(now.w.len());
        let mut talk = Adam::new(WEIGHTS);
        let mut said: Vec<Said> = vec![];
        let mut rng = Rng::new(o.seed ^ 0xFA_417);
        let mut pools: Vec<Vec<Sample>> = tables.iter().map(|_| vec![]).collect();
        let cap = 400_000 / tables.len();
        let mut writes = vec![0; tables.len()];
        let all = o.patches.is_empty();
        let live: Vec<bool> = std::iter::once(all).chain(now.names.iter().map(|n| all || o.patches.contains(n))).collect();
        let before = now.games;
        let begin = Instant::now();
        let mut iter = 0;
        loop {
            let done = o.total.map_or(begin.elapsed().as_secs_f32() / 60.0 / o.minutes, |n| (now.games - before) as f32 / n as f32);
            if done >= 1.0 {
                avg.save(&o.out).unwrap();
                return avg;
            }
            let anneal = 1.0 - done;
            let explore = o.explore * (0.15 + 0.85 * anneal);
            let picked: Vec<usize> = (0..o.games / 8).map(|_| rng.below(tables.len())).collect();
            let nets: Vec<Arc<Net>> = spread(o.threads, picked.len(), |i| Arc::new(avg.net(&tables[picked[i]].0, tables[picked[i]].1)));
            let seed = rng.next();
            let clock = Instant::now();
            let mut played: Vec<Played> = spread(o.threads, picked.len() * 8, |i| {
                self_play(&tables[picked[i / 8]].0, &nets[i / 8], &[], o, o.lambda, explore, seed.wrapping_add(i as u64))
            });
            let play = clock.elapsed().as_secs_f32();
            now.games += played.len() as u64;
            said.extend(played.iter_mut().flat_map(|p| p.said.drain(..)));
            // Every rule shares the haggler, so it stays put too.
            if all {
                learn_haggling(&mut now.haggler, &mut talk, &mut said, anneal, &mut rng);
            } else {
                said.clear();
            }
            let rolls = played.iter().map(|p| p.rolls as f32).sum::<f32>() / played.len() as f32;
            let mut fresh = 0;
            for (i, x) in played.into_iter().enumerate().flat_map(|(i, p)| p.samples.into_iter().map(move |x| (i, x))) {
                fresh += 1;
                let t = picked[i / 8];
                if pools[t].len() < cap {
                    pools[t].push(x);
                } else {
                    pools[t][writes[t]] = x;
                    writes[t] = (writes[t] + 1) % cap;
                }
            }
            let ready: Vec<usize> = (0..tables.len()).filter(|&t| !pools[t].is_empty()).collect();
            let steps = ((fresh as f32 * o.passes) as usize / (CHUNK * CHUNKS)).max(1);
            let clock = Instant::now();
            let loss = learn(&tables, &mut now, &mut avg, &mut adam, &pools, &ready, &live, &mut rng, steps, o.threads, o.lr * (0.05 + 0.95 * anneal));
            let study = clock.elapsed().as_secs_f32();
            (avg.games, avg.haggler) = (now.games, now.haggler.clone());
            iter += 1;
            if iter % 20 == 0 {
                println!("{:>5.1} min {:>8} games {:>6.0}/s  study {study:.2}s  loss {loss:.3}  rolls {rolls:.0}", begin.elapsed().as_secs_f32() / 60.0, now.games, o.games as f32 / (play + study));
            }
        }
    }
}

/// Weights every thread can reach. Between two waits at the gate they are either
/// only read, or each thread writes its own part.
struct Shared(*mut f32, usize);
unsafe impl Sync for Shared {}
impl Shared {
    fn new(v: &mut [f32]) -> Self {
        Shared(v.as_mut_ptr(), v.len())
    }
    unsafe fn all(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.0, self.1) }
    }
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: std::ops::Range<usize>) -> &mut [f32] {
        assert!(at.end <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at.start), at.len()) }
    }
}

#[allow(clippy::too_many_arguments)]
fn learn(tables: &[(Rules, &Mix)], now: &mut Family, avg: &mut Family, adam: &mut Adam, pools: &[Vec<Sample>], ready: &[usize], live: &[bool], rng: &mut Rng, steps: usize, threads: usize, lr: f32) -> f32 {
    let n = now.w.len();
    let size = (CHUNK * CHUNKS) as f32;
    let jobs: Vec<(usize, u64)> = (0..steps * CHUNKS).map(|_| (ready[rng.below(ready.len())], rng.next())).collect();
    let mut grads: Vec<Vec<f32>> = (0..threads).map(|_| vec![0.0; n]).collect();
    let grads: Vec<Shared> = grads.iter_mut().map(|g| Shared::new(g)).collect();
    let (w, a) = (Shared::new(&mut now.w), Shared::new(&mut avg.w));
    let (m, v) = (Shared::new(&mut adam.m), Shared::new(&mut adam.v));
    let first = adam.t;
    adam.t += steps as i32;
    let next: Vec<AtomicUsize> = (0..steps).map(|_| AtomicUsize::new(0)).collect();
    let gate = Barrier::new(threads);
    // Small parts, taken as they come, so slow cores don't hold up the rest.
    // What isn't learning would come out the same, so it's left out.
    let parts: Vec<std::ops::Range<usize>> = (0..n / PARAMS)
        .filter(|&k| live[k])
        .flat_map(|k| (k * PARAMS..(k + 1) * PARAMS).step_by(PART).map(move |at| at..(at + PART).min((k + 1) * PARAMS)))
        .collect();
    let taken: Vec<AtomicUsize> = (0..steps).map(|_| AtomicUsize::new(0)).collect();
    let losses = spread(threads, threads, |me| {
        let mut net = Net::new(0);
        let mut g = vec![0.0; PARAMS];
        let mut f = Default::default();
        let mut sum = vec![0.0f32; PART];
        let mut loss = 0.0;
        for step in 0..steps {
            let mine = unsafe { grads[me].part(0..n) };
            loop {
                let job = next[step].fetch_add(1, Ordering::Relaxed);
                if job >= CHUNKS {
                    break;
                }
                let (t, seed) = jobs[step * CHUNKS + job];
                let (r, mix) = &tables[t];
                blend(&mut net.w, unsafe { w.all() }, mix);
                net.refresh();
                g.fill(0.0);
                let mut rng = Rng::new(seed);
                for _ in 0..CHUNK {
                    let x = &pools[t][rng.below(pools[t].len())];
                    crate::features::extract(r, &x.s, &mut f);
                    loss += net.backward(&f, &x.y, x.only, &mut g);
                }
                Net::finish(&mut g);
                for (k, block) in mine.chunks_exact_mut(PARAMS).enumerate() {
                    let on = if k == 0 { 1.0 } else { mix[k - 1] };
                    if on != 0.0 && live[k] {
                        for (a, b) in block.iter_mut().zip(&g) {
                            *a = b.mul_add(on, *a);
                        }
                    }
                }
            }
            gate.wait();
            loop {
                let i = taken[step].fetch_add(1, Ordering::Relaxed);
                let Some(at) = parts.get(i).cloned() else { break };
                let sum = &mut sum[..at.len()];
                sum.fill(0.0);
                unsafe {
                    for g in &grads {
                        for (a, b) in sum.iter_mut().zip(g.part(at.clone())) {
                            *a += *b;
                            *b = 0.0;
                        }
                    }
                    sum.iter_mut().for_each(|x| *x /= size);
                    let w = w.part(at.clone());
                    adam_step(first + step as i32 + 1, w, sum, m.part(at.clone()), v.part(at.clone()), lr);
                    for (a, w) in a.part(at).iter_mut().zip(w) {
                        *a += (*w - *a) * 0.004;
                    }
                }
            }
            gate.wait();
        }
        loss
    });
    losses.iter().sum::<f32>() / size / steps as f32
}
