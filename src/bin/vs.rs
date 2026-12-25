use monopoly_engine::{agent::*, beat::mean, game::Game, net::Net, rng::Rng, rules::Rules, state::{DRAW, MAXP}, train::spread};
use std::sync::Arc;
/// vs CONFIG GAMES A B: every seat split between two nets, dice luck taken out.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[1]).unwrap(); let n: usize = a[2].parse().unwrap();
    let net = |p: &str| (p != "bot").then(|| Arc::new(Net::load(p).unwrap()));
    let (x, y) = (net(&a[3]), net(&a[4]));
    let judge = x.clone().or(y.clone()).unwrap();
    let brain = |n: &Option<Arc<Net>>| n.clone().map_or(Brain::Bot, Brain::Net);
    let run = |seats: &(dyn Fn(usize) -> u8 + Sync), games: usize, seed: u64| spread(8, games, |i| {
        let mut rng = Rng::new(seed ^ (i as u64) << 20); let team = seats(i);
        let ag = (0..4).map(|p| Agent::new(brain(if team >> p & 1 == 1 { &x } else { &y }), p, 0.0, Rng::new(rng.next()))).collect();
        let mut g = Game::new(&r, ag, Rng::new(rng.next())); g.luck = Some((judge.clone(), [0.0; MAXP])); g.play();
        let (o, l) = (outcome(&g.s), g.luck.unwrap().1);
        let w: f32 = (0..4).filter(|p| team >> p & 1 == 1).map(|p| o[p] - l[p]).sum();
        [w, g.s.rolls as f32, g.tally.offers as f32, g.tally.counters as f32, g.tally.deals as f32, (g.s.winner == DRAW) as u8 as f32]
    });
    let col = |v: &[[f32; 6]], k: usize| mean(&v.iter().map(|x| x[k]).collect::<Vec<_>>());
    let say = |s: &str, v: &[[f32; 6]], flip: bool| { let (p, e) = col(v, 0); println!("{s}: {:.1}% +-{:.1}", 100. * if flip { 1. - p } else { p }, 100. * e); };
    say("one A among Bs (fair 25)", &run(&|i| 1 << (i % 4), n, 5), false);
    say("one B among As (fair 25)", &run(&|i| 15 ^ 1 << (i % 4), n, 6), true);
    say("two As v two Bs (fair 50)", &run(&|i| [0b0011, 0b0101, 0b1001, 0b1100, 0b1010, 0b0110][i % 6], n, 7), false);
    for (s, t) in [("A table", 15u8), ("B table", 0)] { if (t == 15 && x.is_none()) || (t == 0 && y.is_none()) { continue; }
        let v = run(&|_| t, n / 2, 8); println!("{s}: {:.0} rolls, {:.2} offers, {:.2} counters, {:.2} deals, never ends {:.1}% +-{:.1}", col(&v, 1).0, col(&v, 2).0, col(&v, 3).0, col(&v, 4).0, 100. * col(&v, 5).0, 100. * col(&v, 5).1); }
}
