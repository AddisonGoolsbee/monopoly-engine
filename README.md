# monopoly-engine

A Monopoly lab. The players are a small neural net that taught itself the game by playing against itself. Change the rules, retrain for a few minutes, and see what good play looks like under your rules.

Rust, no GPU, no Python. Games run on every core.

### Quick start

```
cargo build --release
alias mono=target/release/monopoly-engine

cp config.example.toml config.toml            # house rules, edit as you like
mono watch models/example.bin                 # one game, trades and all
mono view models/example.bin --open           # the same game step by step, in your browser
mono report models/example.bin                # what players do and how the game feels, over 2,000 games
```

`mono --seed 7 watch` plays a different game. The numbers in brackets are each player's odds of winning.

`view` writes one HTML page to `runs/`: the board with everyone's pieces, and next to it their odds, cash and properties at every step. Arrow keys step, space plays, T jumps to the next turn, D to the next deal.

### Your own rules

Edit `config.toml` (it's gitignored), then retrain. A net only knows the rules it was trained on, so **every rule change needs a retrain**. If you forget, it prints a note.

```
mono train --from models/example.bin --total 60000 --explore 0.005    # small change
mono train --total 240000                                             # from zero, for big ones
mono watch
mono report
```

`--total` counts games, about 60,000 a minute on an M1 Pro. That writes `models/config.bin`, which `watch` and `report` use by default. Changing only `players` doesn't need a retrain, since training mixes 2, 3, 4 and 5 player tables.

To see if a retrain mattered, `mono duel models/config.bin models/example.bin` puts one new player at a table of old ones.

The example config is my table's house rules: $400 for landing on GO, a Free Parking pot, no auctions, actions only before you roll, a bankrupt player's deeds go back on the market, and no free passes in trades. Each one is a switch, with the official value noted next to it. Prices, rents and cards are in `rules/`. Point `board` and `cards` at your own files to change them.

### The neural net

One net plays every seat. Its weights are in `models/example.bin`, trained on `config.example.toml`: 15,808 numbers, 63 KB.

It answers one question: **given this position, what are each player's odds of winning?**

It has no list of moves and nobody told it any strategy. When a player has a choice, the engine lists the legal options, works out the position each one leads to, and asks the net about all of them. The player takes the one with the best odds. That goes for buying, building, mortgaging, jail and trades. A new rule only has to add options, and the net can judge them right away.

What it looks like (`src/net.rs`):

```
428 facts about a player  ->  32  ->  32  ->  score
                               ^
          the other players' 32s, added up
```

Every player goes through the same weights, and the scores turn into odds that add up to 100%. That's why the same net works at any table size.

What it sees (`src/features.rs`):

- cash, net worth, what could be raised by mortgaging and selling
- which deeds, houses and mortgages they have, and how close each color group is
- where they are, whose turn it is, jail
- rent they could owe on the next roll, the odds of not being able to pay, and what others could owe them
- the Free Parking pot

Rents and landing odds are worked out from your rules files, so those change when your rules do.

How it learns (`src/train.rs`):

1. Play 512 games against itself, with some random moves so it sees new things. Sometimes one seat is an older version.
2. Go back through each game. Every position gets a target: partly who won, partly what the net thought a bit later in that game. A brand new net only uses who won, since its own guesses are worthless.
3. Nudge the weights toward those targets, then repeat. The haggling net learns from the same games. The average of recent weights is what plays and gets saved, since it's steadier.

It starts out random and loses to a simple hand-written bot nearly every time. The first games are long and aimless, and it gets good in a few minutes.

### Trades

Nobody scripted what a good trade is. A trade is worth making if it raises everyone's odds of winning by at least 1 point. The search looks at so many deals that smaller gains are mostly the net being wrong.

Finding one is the hard part (`src/search.rs`). There are far too many possible deals to try, so the search:

1. asks the net about every small piece: one deed to one player, or a whole color group to one player
2. stacks the promising pieces into bigger deals, and only checks the best guesses with the net
3. finds the cash that splits the gain, and drops any deal the players can't pay for
4. remembers the good ones until a deed changes hands or someone's cash moves a lot

Deals can have any number of players, deeds, jail cards and cash. Then they haggle: anyone in the deal can accept, walk away or counter, and everyone has to agree to the same terms. Each counteroffer has a 15% chance of souring the deal, so holding out for more has a price.

How to haggle is learned too, by a second, tiny net (`src/haggle.rs`, about 1,500 weights). Each time a player opens or answers, it sees 34 facts: both sides' odds and cash, what the deal does for each of them, who finishes a set and how much of it they already had, what each could get elsewhere, who's in debt, and what's on the table. It picks one move: take it, walk away, or ask for 10% to 90% of the gain.

It's graded on how the game goes afterwards, compared to the player's odds before they spoke. The odds right after a deal are never the grade on their own, since then players would only learn to agree with what the main net already thinks. In training, some players spend a whole game more stubborn or softer than usual, so it finds out whether that pays.

Odds always add up to 100%, so players in a deal can only gain from the ones left out. Nets never trade in a 2 player game, and a deal never includes the whole table.

### How beatable is it?

Playing well against yourself doesn't mean nobody can take advantage of you. Two commands check that, both borrowed from poker bots:

- `mono beat MODEL` freezes a net and trains a challenger just to beat it, one seat against the rest (`src/beat.rs`). A fair share at 4 players is 25%. Against my own net, a challenger got to 27.1% ±0.2 after 200,000 games, partly by asking for more in trades. A better challenger could do more, so only compare nets at the same number of games.
- `mono regret MODEL` copies games in the middle of a haggle and plays out every move the player could have made, with the same dice (`src/regret.rs`). If something they rarely do would have paid off, it shows up here.

`beat` also takes the luck of the dice out of its scores: after every roll it subtracts how much better that roll was than the average one, going by the net's odds. That averages out to zero even if the net is wrong, and it does the work of almost 5 times as many games.

`mono train --rivals a.bin,b.bin` trains against challengers. The net learned to handle those ones, but a new challenger did about as well as before.

### Use it from another project

It's a library too, so a bigger ruleset can live in its own repo:

```toml
[dependencies]
monopoly-engine = { git = "https://github.com/AddisonGoolsbee/monopoly-engine" }
```

The engine only knows normal Monopoly and common house rules. Your own rules go in a `Variant` (`src/variant.rs`): every method on it is the normal rule, and you write the ones you want to change. It can change GO money, jail, rent and how the game ends, add choices, and tell the net new facts. Then every command works with your rules:

```rust
fn main() {
    monopoly_engine::cli::main(|config| Ok(Rules::load(config)?.with(Arc::new(MyRules), "my rules v1")));
}
```

A choice is only a name and the position it leads to, plus the odds of it going wrong if it's a gamble. The net can judge it right away, so you never write strategy.

### Many rulesets, one net

Training a net for every mix of rules gets slow. `src/family.rs` trains one net for all of them: normal weights plus a patch per rule. Add up the patches of the rules that are on and you get a plain net, so trying a new mix takes no training, only games.

### Shortcuts

- Trades happen at the start of a turn, when someone can't pay, or when someone lands on a free deed ("pay me $350 and I'll buy it for you"). Not at any moment.
- No promises ("I won't build there"). Only things that change hands now.
- About 3% of games with the example rules never end: two players with hotels collect more from GO than they lose in rent. They're stopped after 1,500 rolls and reported.

### License

MIT
