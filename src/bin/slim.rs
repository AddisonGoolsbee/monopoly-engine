use monopoly_engine::{agent::*, beat::mean, features::*, game::Game, net::*, rng::Rng, rules::Rules, train::{Sample, learn, spread}};
use std::{ops::Range, sync::Arc};
/// slim CONFIG TEACHER GAMES STEPS [VARIANT...]: nets with fewer inputs learn to copy the teacher's odds.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[1]).unwrap(); let t = Arc::new(Net::load(&a[2]).unwrap());
    let (games, steps): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let sets: Vec<Vec<Sample>> = spread(8, games, |i| {
        let mut rng = Rng::new(5000 + i as u64); let ag = (0..4).map(|p| Agent::new(Brain::Net(t.clone()), p, 0.01, Rng::new(rng.next()))).collect();
        let mut g = Game::new(&r, ag, Rng::new(rng.next())); g.trail = Some(vec![]); g.play();
        let v = g.trail.unwrap(); v.into_iter().filter(|_| rng.unit() < 0.25).map(|s| Sample { y: value(&t, &r, &s), s, only: None }).collect()
    });
    let mut sets = sets.into_iter(); let test: Vec<Vec<Sample>> = sets.by_ref().take(games / 10).collect(); let pool: Vec<Sample> = sets.flatten().collect();
    // How well each of the 28 numbers can be worked out from the other 27.
    let mut f = Features::default(); let mut m = vec![vec![0.0f64; 28]; 28];
    for x in pool.iter().step_by(23) { extract(&r, &x.s, &mut f); for p in x.s.players() { let mut v = [0.0f64; 28]; let q = &f.of[p]; for k in 0..q.n { if (q.at[k] as usize) < 28 { v[q.at[k] as usize] = q.val[k] as f64; } } for i in 0..28 { for j in 0..28 { m[i][j] += v[i] * v[j]; } } } }
    let n0 = m[0][0]; let var: Vec<f64> = (0..28).map(|i| m[i][i] / n0 - (m[i][0] / n0).powi(2)).collect();
    let mut inv = m.clone(); for i in 0..28 { inv[i][i] += 1e-6 * n0; }
    let mut e: Vec<Vec<f64>> = (0..28).map(|i| (0..28).map(|j| (i == j) as u8 as f64).collect()).collect();
    for c in 0..28 { let d = inv[c][c]; for j in 0..28 { inv[c][j] /= d; e[c][j] /= d; } for i in 0..28 { if i != c { let k = inv[i][c]; for j in 0..28 { inv[i][j] -= k * inv[c][j]; e[i][j] -= k * e[c][j]; } } } }
    println!("{} positions. How much of each number the others already say:", pool.len());
    println!("{}", (1..28).map(|i| format!("{i}:{:.0}%", 100.0 * (1.0 - 1.0 / e[i][i] / n0 / var[i].max(1e-9)))).collect::<Vec<_>>().join(" "));
    let num = |v: &[usize]| -> Vec<Range<usize>> { v.iter().map(|&i| i..i + 1).collect() };
    let all: Vec<(&str, Vec<Range<usize>>, bool)> = vec![
        ("all inputs", vec![], false), ("houses by group", vec![LEVEL..GROUP], true), ("no space number", vec![POS..OWN], false),
        ("no single deeds", vec![OWN..MORT], false), ("no single mortgages", vec![MORT..LEVEL], false), ("no group facts", vec![GROUP..OTHER], false),
        ("numbers: one cash", num(&[2, 3, 4]), false), ("numbers: 16 left", num(&[2, 4, 8, 9, 12, 14, 15, 17, 19, 25, 26, 27]), false),
        ("slim: groups only", vec![POS..OWN, OWN..MORT, MORT..LEVEL, LEVEL..GROUP], true), ("slim: groups + space", vec![OWN..MORT, MORT..LEVEL, LEVEL..GROUP], true), ("slim: houses + 16 numbers", [vec![LEVEL..GROUP], num(&[2, 4, 8, 9, 12, 14, 15, 17, 19, 25, 26, 27])].concat(), true),
    ];
    for (k, (name, drop, town)) in all.into_iter().enumerate() {
        if a.len() > 5 && !a[5..].contains(&k.to_string()) { continue; }
        let mut net = Net::shaped(3, Shape { width: 32, deep: false, shared: false, left: false, slim: false });
        if town { let w = Net::new(4).w; for i in TOWN * 32..INPUTS * 32 { net.mask[i] = 1.0; net.w[i] = w[i]; } }
        for d in &drop { net.mask[d.start * 32..d.end * 32].fill(0.0); net.w[d.start * 32..d.end * 32].fill(0.0); }
        net.refresh(); let mut avg = net.clone(); let mut adam = Adam::new(PARAMS); let mut rng = Rng::new(1); let clock = std::time::Instant::now();
        for i in 0..20 { learn(&r, &mut net, &mut avg, &mut adam, &pool, &mut rng, steps / 20, 8, 0.002 * (1.0 - i as f32 / 20.0) + 0.00003); net.refresh(); }
        avg.refresh(); (avg.haggler, avg.rules, avg.games) = (t.haggler.clone(), t.rules, t.games);
        let v: Vec<f32> = spread(8, test.len(), |i| test[i].iter().map(|x| { let q = value(&avg, &r, &x.s); (0..4).map(|p| (q[p] - x.y[p]).abs()).sum::<f32>() / 4.0 }).sum::<f32>() / test[i].len().max(1) as f32);
        let (g, e) = mean(&v); let live = (0..INPUTS).filter(|i| avg.w[i * 32..(i + 1) * 32].iter().zip(&net.mask[i * 32..]).any(|(_, m)| *m > 0.0)).count();
        println!("{k:>2} {name:<28} {live:>4} inputs, off by {:.2} +-{:.2} points a player ({:.0}s)", 100.0 * g, 100.0 * e, clock.elapsed().as_secs_f32());
        avg.save(&format!("runs/slim{k}.bin")).unwrap();
    }
}
