//! How beatable a net is. The net sits frozen in every seat but one, and a
//! challenger in the last seat trains against it, starting from the same
//! weights and knowing whose odds it's up against. However far it gets past a
//! fair share of the wins is how much the net can be taken advantage of.
//!
//! That's a least, not a most: a better challenger could always exist. So the
//! number only means something next to how many games the challenger trained.

use crate::agent::{Agent, Brain, outcome};
use crate::game::Game;
use crate::haggle::{Said, WEIGHTS};
use crate::net::{Adam, Net, PARAMS};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::state::MAXP;
use crate::train::{CUT, Look, Opts, Sample, learn, learn_from, learn_haggling, spread};
use std::sync::Arc;
use std::time::Instant;

/// The table with `x` in seat `me` and the frozen net everywhere else.
fn table(r: &Rules, x: &[Arc<Net>], champ: &Arc<Net>, me: usize, explore: f32, rng: &mut Rng) -> Vec<Agent> {
    (0..r.players)
        .map(|p| {
            let (net, explore) = if p == me { (&x[me], explore) } else { (champ, 0.0) };
            let mut a = Agent::new(Brain::Net(net.clone()), p, explore, Rng::new(rng.next()));
            // Random moves cost it far more games than they teach it anything.
            a.wild = 0.0;
            a
        })
        .collect()
}

fn seated(r: &Rules, x: &Net, champ: &Arc<Net>) -> Vec<Arc<Net>> {
    (0..r.players).map(|p| x.against(p, champ)).collect()
}

/// Trains a challenger for `total` games.
pub fn challenge(r: &Rules, champ: &Arc<Net>, total: usize, o: &Opts) -> Net {
    let cut = Rules { max_rolls: CUT, ..r.clone() };
    let mut net = Net::clone(champ);
    let mut avg = net.clone();
    let (mut adam, mut talk) = (Adam::new(PARAMS), Adam::new(WEIGHTS));
    let mut rng = Rng::new(o.seed ^ 0xBEA7);
    let mut said: Vec<Said> = vec![];
    let mut pool: Vec<Sample> = vec![];
    let (cap, mut write) = (120_000, 0);
    let (begin, mut looked) = (Instant::now(), 0.0);
    let (mut look, mut wins, mut done) = (Look::default(), vec![], 0);
    Look::head();
    while done < total {
        let anneal = 1.0 - done as f32 / total as f32;
        let explore = o.explore * 0.3 * (0.15 + 0.85 * anneal);
        let x = seated(r, &avg, champ);
        let seed = rng.next();
        let clock = Instant::now();
        let judge = Arc::new(avg.clone());
        let mut played = spread(o.threads, o.games, |i| {
            let mut rng = Rng::new(seed.wrapping_add(i as u64));
            let me = i % r.players;
            let agents = table(r, &x, champ, me, explore, &mut rng);
            learn_from(&cut, &judge, agents, 1 << me, Some(me), o, o.lambda, rng)
        });
        done += o.games;
        for (i, p) in played.iter_mut().enumerate() {
            look.add(p);
            wins.push(p.won[i % r.players]);
            said.append(&mut p.said);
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
        look.loss += learn(&cut, &mut net, &mut avg, &mut adam, &pool, &mut rng, steps, o.threads, o.lr * (0.05 + 0.95 * anneal), 0..PARAMS);
        look.rounds += 1.0;
        net.refresh();
        avg.refresh();
        avg.haggler = net.haggler.clone();
        assert!(net.w.iter().chain(&net.haggler.w).all(|x| x.is_finite()), "training blew up");
        look.secs += clock.elapsed().as_secs_f32();
        let now = begin.elapsed().as_secs_f32();
        if now - looked >= 15.0 || done >= total {
            looked = now;
            std::mem::take(&mut look).show(now / 60.0, done as u64);
            let (p, e) = mean(&wins);
            println!("        wins {:.1}% +-{:.1} of its training games", 100.0 * p, 100.0 * e);
            wins.clear();
        }
    }
    avg
}

/// The challenger's share of the wins over fresh games, less the luck of the
/// dice, and the error.
pub fn score(r: &Rules, x: &Net, champ: &Arc<Net>, games: usize, threads: usize, seed: u64) -> (f32, f32) {
    let x = seated(r, x, champ);
    mean(&spread(threads, games, |i| {
        let mut rng = Rng::new(seed ^ (i as u64) << 20);
        let me = i % r.players;
        let mut g = Game::new(r, table(r, &x, champ, me, 0.0, &mut rng), Rng::new(rng.next()));
        g.luck = Some((champ.clone(), [0.0; MAXP]));
        g.play();
        outcome(&g.s)[me] - g.luck.unwrap().1[me]
    }))
}

/// The mean and how far off it could be, 19 times out of 20.
pub fn mean(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f32;
    let m = v.iter().sum::<f32>() / n;
    (m, 1.96 * (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n / n).sqrt())
}
