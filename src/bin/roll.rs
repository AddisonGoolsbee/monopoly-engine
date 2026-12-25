use monopoly_engine::agent::{Agent, Brain, outcome, value};
use monopoly_engine::game::{Event, Game};
use monopoly_engine::net::Net;
use monopoly_engine::rng::Rng;
use monopoly_engine::rules::Rules;
use monopoly_engine::state::State;
use monopoly_engine::train::spread;
use std::sync::Arc;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[1]).unwrap();
    let net = Arc::new(Net::load(&a[2]).unwrap());
    let th = 8; let judge = Arc::new(Net::load(&a[5]).unwrap());
    let threes: Vec<usize> = (0..r.groups.len()).filter(|&g| r.groups[g].len() == 3).collect();
    let table = |rng: &mut Rng| -> Vec<Agent> { (0..4).map(|q| Agent::new(Brain::Net(net.clone()), q, 0.0, Rng::new(rng.next()))).collect() };
    let spots: Vec<(State, usize, usize, usize)> = spread(th, a[3].parse().unwrap(), |i| {
        let mut rng = Rng::new(i as u64 * 104729 + 3);
        let ag = table(&mut rng);
        let mut gm = Game::new(&r, ag, Rng::new(rng.next()));
        let (mut out, mut seen) = (vec![], 0u32);
        let mut w = |s: &State, _p: usize, e: Event| if let Event::Rolled(..) = e { for &g in &threes {
            let gr = &r.groups[g];
            if seen >> g & 1 == 1 || gr.iter().any(|&x| s.owner[x] as usize >= 4 || s.level[x] > 0 || s.mort[x]) { continue; }
            let c = |p: usize| gr.iter().filter(|&&x| s.owner[x] as usize == p).count();
            let (Some(t), Some(o)) = ((0..4).find(|&p| c(p) == 2), (0..4).find(|&p| c(p) == 1)) else { continue };
            seen |= 1 << g;
            if s.cash[t] >= 600 { out.push((*s, g, t, o)); }
        } };
        gm.on_event = Some(&mut w); gm.play(); drop(gm);
        out
    }).into_iter().flatten().collect();
    println!("{} spots", spots.len());
    let swap = |s: &State, g: usize, t: usize, o: usize| { let mut q = *s; for &x in &r.groups[g] { q.owner[x] = if s.owner[x] as usize == t { o } else { t } as u8; } q };
    let report = |n: &str, v: Vec<f32>| { let m = v.iter().sum::<f32>() / v.len() as f32; let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt(); println!("{n}: {m:.2} +-{:.2}", 1.96 * sd / (v.len() as f32).sqrt()); };
    report("net's guess", spots.iter().map(|&(s, g, t, o)| { let (u, v) = (value(&net, &r, &s), value(&net, &r, &swap(&s, g, t, o))); 50. * ((u[t] - v[t]) + (v[o] - u[o])) }).collect());
    report("net's guess, set locked", spots.iter().map(|&(s, g, t, o)| { let l = |mut s: State| { s.locked = 1 << g; value(&net, &r, &s) }; let (u, v) = (l(s), l(swap(&s, g, t, o))); 50. * ((u[t] - v[t]) + (v[o] - u[o])) }).collect());
    let reps: usize = a[4].parse().unwrap();
    for lock in [false, true] {
        let v = spread(th, spots.len() * reps, |i| {
            let (s, g, t, o) = spots[i % spots.len()];
            let q = &r;
            let play = |mut s: State| { if lock { s.locked = 1 << g; } let mut rng = Rng::new(i as u64 * 15485863 + 1); let ag = table(&mut rng); let mut gm = Game::new(q, ag, Rng::new(rng.next())); gm.s = s; gm.luck = Some((judge.clone(), [0.0; 6])); gm.play(); let (o, l) = (outcome(&gm.s), gm.luck.unwrap().1); std::array::from_fn::<f32, 6, _>(|i| o[i] - l[i]) };
            let (u, v) = (play(s), play(swap(&s, g, t, o)));
            50. * ((u[t] - v[t]) + (v[o] - u[o]))
        });
        report(if lock { "played out, set locked" } else { "played out, set tradeable" }, v);
    }
}
