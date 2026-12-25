//! A Monopoly engine whose players are a small neural net trained by self-play.
//! `net` is the net, `features` is what it sees, `train` is how it learns,
//! `agent` is how its answers become moves, `search` is how it finds trades.
//! `variant` is where another ruleset plugs in.

pub mod agent;
pub mod beat;
pub mod cli;
pub mod family;
pub mod features;
pub mod feel;
pub mod game;
pub mod gpu;
pub mod haggle;
pub mod net;
pub mod options;
pub mod regret;
pub mod report;
pub mod rng;
pub mod rules;
pub mod search;
pub mod state;
#[cfg(test)]
mod tests;
pub mod trade;
pub mod train;
pub mod variant;
pub mod view;
