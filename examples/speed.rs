//! Nanoseconds per position: reading the board, and the net itself.
use monopoly_engine::agent::{Agent, Brain};
use monopoly_engine::features::{Features, extract};
use monopoly_engine::{game::Game, net::Net, rng::Rng, rules::Rules};
use std::{hint::black_box, sync::Arc, time::Instant};

fn main() {
    let r = Rules::load("config.toml").unwrap();
    let net = Arc::new(Net::load("models/config.bin").unwrap());
    let mut seen = vec![];
    for i in 0..60 {
        let mut rng = Rng::new(i);
        let agents = (0..4).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(rng.next()))).collect();
        let mut g = Game::new(&r, agents, Rng::new(rng.next()));
        g.trail = Some(vec![]);
        g.play();
        seen.extend(g.trail.take().unwrap());
    }
    let mut f = Features::default();
    let mut sum = 0.0;
    let time = |name: &str, go: &mut dyn FnMut(&monopoly_engine::state::State)| {
        let mut best = f64::MAX;
        for _ in 0..15 {
            let t = Instant::now();
            seen.iter().for_each(&mut *go);
            best = best.min(t.elapsed().as_nanos() as f64 / seen.len() as f64);
        }
        println!("{name}: {best:.0} ns");
    };
    time("board", &mut |s| extract(&r, black_box(s), &mut f));
    time("both", &mut |s| {
        extract(&r, black_box(s), &mut f);
        sum += net.predict(&f)[0];
    });
    let used: usize = f.of.iter().map(|a| a.n).sum();
    println!("inputs in the last one: {used}, check {:.6}", sum / seen.len() as f32 / 15.0);
}
