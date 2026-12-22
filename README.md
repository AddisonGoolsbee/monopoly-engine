# monopoly-engine

A lab for testing Monopoly house rules. Edit a rules file, retrain the players, see how the game changes.

The players are a small neural net that learns only from self-play. There's no scripted strategy in it, so when the rules change the strategy changes with them.

### Use it

```
cargo build --release
alias mono=target/release/monopoly-engine

mono report models/remix.bin                 # what players do under rules/remix.toml
mono --seed 7 watch models/remix.bin         # read one game, trades and all
```

After a rule change, start from the old model instead of from zero:

```
cp rules/remix.toml rules/test.toml          # edit it
mono --rules rules/test.toml train --from models/remix.bin --out runs/test.bin --minutes 3
mono --rules rules/test.toml report runs/test.bin
mono --rules rules/test.toml duel runs/test.bin models/remix.bin    # did retraining matter?
```

`duel A B` puts one A at a table of B. `bot` and `random` work as names too.

### Rules

- `rules/remix.toml`: Remix Monopoly 2.5, core rules. Actions only before the roll, no free passes in trades, $400 for landing on GO, free parking pot, no auctions, double utilities, $4000 cash wins, first bankruptcy ends it, mortgaged deeds can be taken by whoever lands on them.
- `rules/classic.toml`: standard rules, for checking the players against known strategy.
- `rules/board.toml`, `rules/cards.toml`: prices, rents, cards.

Not in yet: remix jail rules, railroad travel, advanced rules, roles.

### How it works

- `game.rs` plays a game top to bottom. When someone has a choice it lists the options and the state each one leads to.
- The net (`net.rs`) looks at a state and gives everyone's odds of winning. Players pick the option with the best odds for them. It never sees what kind of action it was, so a new rule only has to add options.
- Trades: a player searches for swaps that raise the odds of both sides, then prices them in cash. The other side can take it, walk, or counter. How greedy to be is learned from who wins.
- `features.rs` turns a state into inputs. Rents and landing odds are computed from the rules file.

To add a rule, put a field in `rules.rs`, then use it in `game.rs` or `options.rs`. If it adds something new to track, add it to `State` and `features.rs`.

### Shortcuts taken

- Trades happen at the start of any player's turn or when someone owes money, not at any instant.
- No promises or future deals, only things that change hands now.
- When the bank wins from a bankruptcy its deeds go back up for sale, not to auction.
