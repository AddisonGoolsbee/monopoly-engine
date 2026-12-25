use monopoly_engine::{agent::*, game::Game, net::Net, rng::Rng, rules::Rules, search::QUICK, train::spread};
use std::{sync::Arc, time::Instant};
#[repr(C)] #[derive(Default)] struct Usage { user: [i64; 2], sys: [i64; 2], rest: [i64; 14] }
unsafe extern "C" { fn getrusage(who: i32, u: *mut Usage) -> i32; }
unsafe extern "C" { fn proc_pid_rusage(pid: i32, flavor: i32, u: *mut u64) -> i32; }
/// Cycles so far. They don't change with clock speed, so they're steadier than time.
fn cycles() -> f64 { let mut u = [0u64; 64]; unsafe { proc_pid_rusage(std::process::id() as i32, 4, u.as_mut_ptr()) }; u[32] as f64 }
fn cpu() -> f64 { let mut u = Usage::default(); unsafe { getrusage(0, &mut u) }; u.user[0] as f64 + (u.user[1] & 0xFFFF_FFFF) as f64 / 1e6 + u.sys[0] as f64 + (u.sys[1] & 0xFFFF_FFFF) as f64 / 1e6 }
/// same CONFIG NET GAMES THREADS: a fingerprint of every game, and the time each took. Real play, then the way training plays.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[1]).unwrap(); let net = Arc::new(Net::load(&a[2]).unwrap());
    let (n, th): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    for train in [false, true] { if !train && std::env::var("ONLY").is_ok() { continue; }
        let (t, c, y) = (Instant::now(), cpu(), cycles());
        let v = spread(th, n, |i| {
            let q = r.seat(if train { 2 + i % 4 } else { 4 });
            let q = Rules { max_rolls: if train { 600 } else { q.max_rolls }, ..q };
            let mut rng = Rng::new(31 + i as u64);
            let ag = (0..q.players).map(|p| Agent::new(Brain::Net(net.clone()), p, if train { 0.01 } else { 0.0 }, Rng::new(rng.next()))).collect();
            let mut g = Game::new(&q, ag, Rng::new(rng.next()));
            if train { g.trail = Some(vec![]); g.book.effort = QUICK; }
            g.play();
            let mut h = g.s.key() ^ g.tally.deals as u64 ^ (g.tally.offers as u64) << 20;
            for s in g.trail.iter().flatten() { h = (h ^ s.key()).wrapping_mul(0x9E37_79B9_7F4A_7C15); }
            (h, g.s.rolls, g.tally.deals)
        });
        let (t, c) = (t.elapsed().as_secs_f64(), cpu() - c);
        let h = v.iter().fold(0u64, |h, x| (h ^ x.0).wrapping_mul(0x100_0000_01b3).rotate_left(7));
        let y = cycles() - y;
        println!("{} {h:016x} rolls {} deals {} | Mcycles {:.3} | cpu {:.3} ms a game, {:.0} games/s wall", if train { "train" } else { "play " }, v.iter().map(|x| x.1 as u64).sum::<u64>(), v.iter().map(|x| x.2 as u64).sum::<u64>(), y / 1e6 / n as f64, 1000.0 * c / n as f64, n as f64 / t);
    }
}
