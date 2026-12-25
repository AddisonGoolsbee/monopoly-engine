use monopoly_engine::{agent::*, features::*, game::Game, net::*, rng::Rng, rules::Rules, state::State};
use std::{hint::black_box, sync::Arc, time::Instant};
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" { fn cblas_sgemm(o: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, a: f32, x: *const f32, lx: i32, y: *const f32, ly: i32, b: f32, z: *mut f32, lz: i32); }
fn mm(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32]) { unsafe { cblas_sgemm(101, 111, 111, m as i32, n as i32, k as i32, 1.0, a.as_ptr(), k as i32, b.as_ptr(), n as i32, 0.0, c.as_mut_ptr(), n as i32) } }
/// Time per position: one at a time like now, and the pure matrix part in big batches.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[1]).unwrap(); let net = Arc::new(Net::load(&a[2]).unwrap());
    let mut all: Vec<State> = vec![];
    for i in 0..60 { let mut rng = Rng::new(i); let ag = (0..4).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(rng.next()))).collect(); let mut g = Game::new(&r, ag, Rng::new(rng.next())); g.trail = Some(vec![]); g.play(); all.extend(g.trail.unwrap()); }
    // Positions like the ones a player compares: one deed or some cash different.
    let mut rng = Rng::new(7); let mut v = vec![];
    for s in &all { for _ in 0..12 { let mut t = *s; let x = r.deeds[rng.below(28)]; if t.owner[x] < 4 { t.owner[x] = rng.below(4) as u8; } t.cash[rng.below(4)] += rng.below(200) as i32; v.push(t); } }
    let n = v.len();
    let mut m = Memory::default(); let t = Instant::now(); for s in &v { black_box(net.odds(&r, s, &mut m)); } let one = t.elapsed().as_nanos() as f64 / n as f64;
    let mut f = Features::default(); let t = Instant::now(); for s in &v { extract(&r, s, &mut f); black_box(&f); } let read = t.elapsed().as_nanos() as f64 / n as f64;
    let b = 4096; let rows = b * 4;
    let (x, w1, w2, w3) = (vec![0.5f32; rows * INPUTS], vec![0.01f32; INPUTS * 32], vec![0.01f32; 64 * 32], vec![0.01f32; 32]);
    let (mut h, c, mut h2, mut z) = (vec![0.0f32; rows * 32], vec![0.5f32; rows * 64], vec![0.0f32; rows * 32], vec![0.0f32; rows]);
    let time = |f: &mut dyn FnMut()| { f(); let t = Instant::now(); for _ in 0..40 { f(); } t.elapsed().as_nanos() as f64 / 40.0 / b as f64 };
    let first = time(&mut || mm(rows, INPUTS, 32, &x, &w1, &mut h));
    let rest = time(&mut || { mm(rows, 64, 32, &c, &w2, &mut h2); mm(rows, 32, 1, &h2, &w3, &mut z) });
    println!("{n} positions, ns each: now, everything {one:.0} | batched: reading the position {read:.0} + first layer {first:.0} + the rest {rest:.0} = {:.0}", read + first + rest);
}
