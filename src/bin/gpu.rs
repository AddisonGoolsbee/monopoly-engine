//! gpu check|play|self CONFIG NET GAMES [CREWS EACH]
use monopoly_engine::agent::{Agent, Brain};
use monopoly_engine::game::Game;
use monopoly_engine::net::Net;
use monopoly_engine::rng::Rng;
use monopoly_engine::rules::Rules;
use monopoly_engine::{gpu, train};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

fn cpu() -> f64 {
    let mut u = unsafe { std::mem::zeroed::<libc::rusage>() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    t(u.ru_utime) + t(u.ru_stime)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = Rules::load(&a[2]).unwrap();
    let net = Arc::new(Net::load(&a[3]).unwrap());
    let n: usize = a[4].parse().unwrap();
    let num = |i: usize, d: usize| a.get(i).map_or(d, |x| x.parse().unwrap());
    let (crews, each, threads) = (num(5, 2), num(6, 128), num(7, 8));
    let game = |i: usize| {
        if a[1] == "self" {
            return train::sample_game(&r, &net, i as u64);
        }
        let mut rng = Rng::new(1 + i as u64);
        let agents = (0..r.players).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(rng.next()))).collect();
        let mut g = Game::new(&r, agents, Rng::new(rng.next()));
        g.play();
        (g.s.rolls, g.tally.deals)
    };
    if a[1] == "speed" {
        return gpu::speed(&r, &net);
    }
    if a[1] == "check" {
        gpu::check(&r, &net, n);
        return;
    }
    let (t, c) = (std::time::Instant::now(), cpu());
    let out = if crews == 0 { train::spread(threads, n, game) } else { gpu::spread(&r, &[&net], threads, crews, each, n, game) };
    let (t, c) = (t.elapsed().as_secs_f64(), cpu() - c);
    let mean = |f: &dyn Fn(&(u32, u32)) -> u32| out.iter().map(|x| f(x) as f64).sum::<f64>() / n as f64;
    println!("{:>6.0} games/s  {:.2} CPU ms a game  rolls {:.1}  deals {:.2}", n as f64 / t, c * 1000.0 / n as f64, mean(&|x| x.0), mean(&|x| x.1));
    if crews > 0 {
        let (asked, batches) = (gpu::ASKED.load(Relaxed) as f64, gpu::BATCHES.load(Relaxed) as f64);
        println!("        {:.0} positions and {:.0} pauses a game, {:.0} a batch, threads waited {:.0}%", asked / n as f64, gpu::PAUSES.load(Relaxed) as f64 / n as f64, asked / batches, gpu::WAITED.load(Relaxed) as f64 / 1e9 / t / threads as f64 * 100.0);
    }
}
