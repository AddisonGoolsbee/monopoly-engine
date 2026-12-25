use monopoly_engine::{agent::*, beat::mean, game::Game, net::*, rng::Rng, rules::Rules, train::spread};
use std::sync::Arc;
/// acc CONFIG GAMES PLAYER BASE NETS...: how well each net calls games none of them played.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[1]).unwrap(); let n: usize = a[2].parse().unwrap(); let load = |p: &String| Arc::new(Net::load(p).unwrap());
    let who = load(&a[3]); let nets: Vec<_> = a[4..].iter().map(load).collect();
    let v: Vec<Option<Vec<f32>>> = spread(8, n, |i| {
        let mut rng = Rng::new(99_000 + i as u64); let ag = (0..4).map(|p| Agent::new(Brain::Net(who.clone()), p, 0.0, Rng::new(rng.next()))).collect();
        let mut g = Game::new(&r, ag, Rng::new(rng.next())); g.trail = Some(vec![]); g.play();
        if g.s.winner as usize >= 4 { return None; }
        let (w, t) = (g.s.winner as usize, g.trail.unwrap());
        Some(nets.iter().map(|net| t.iter().map(|s| -value(net, &r, s)[w].max(1e-6).ln()).sum::<f32>() / t.len() as f32).collect())
    });
    let v: Vec<_> = v.into_iter().flatten().collect();
    for (k, p) in a[4..].iter().enumerate() { let (m, _) = mean(&v.iter().map(|x| x[k]).collect::<Vec<_>>()); let (d, e) = mean(&v.iter().map(|x| x[k] - x[0]).collect::<Vec<_>>()); println!("{p}: loss {m:.4}, against the first {d:+.4} +-{e:.4}"); }
}
