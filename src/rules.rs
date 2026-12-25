use crate::rng::Rng;
use crate::state::State;
use crate::variant::{Normal, Variant};
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

pub const SPACES: usize = 40;
pub const GROUPS: usize = 10;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct RuleFile {
    board: String,
    cards: String,
    players: usize,
    start_cash: i32,
    go_salary: i32,
    land_on_go: i32,
    free_parking_pot: bool,
    auction: bool,
    actions_before_roll: bool,
    jail_fine: i32,
    jail_turns: u8,
    houses: i8,
    hotels: i8,
    bankrupt_deeds: Heir,
    trade: TradeRules,
}

/// Who gets a bankrupt player's deeds and jail cards. The cash always goes to
/// whoever they owed.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Heir {
    Bank,
    Creditor,
    /// Sold off to the players still in, one at a time.
    Auction,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct TradeRules {
    pub allow: Vec<TradeItem>,
    pub anyone_can_offer: bool,
    pub offers_per_turn: u32,
    /// Most players in one deal.
    pub max_players: u32,
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum TradeItem {
    Property,
    Cash,
    JailCard,
}

#[derive(Deserialize, Debug)]
struct BoardFile {
    space: Vec<SpaceFile>,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct SpaceFile {
    name: String,
    kind: Kind,
    group: Option<String>,
    #[serde(default)]
    price: i32,
    /// Half the price unless given.
    mortgage: Option<i32>,
    #[serde(default)]
    house: i32,
    #[serde(default)]
    rent: Vec<i32>,
    #[serde(default)]
    amount: i32,
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Go,
    Street,
    Rail,
    Utility,
    Chest,
    Chance,
    Tax,
    Jail,
    Parking,
    GoToJail,
}

#[derive(Deserialize, Debug)]
struct CardFile {
    chance: Vec<Card>,
    chest: Vec<Card>,
}

#[derive(Deserialize, Clone, Copy, Default, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Card {
    pub go: Option<u8>,
    pub nearest: Option<Kind>,
    pub rent: i32,
    pub back: u8,
    pub jail: bool,
    pub jail_free: bool,
    pub money: i32,
    pub each: i32,
    pub per_house: i32,
    pub per_hotel: i32,
}

#[derive(Clone)]
pub struct Space {
    pub name: String,
    pub kind: Kind,
    pub group: usize,
    pub price: i32,
    pub mortgage: i32,
    pub house: i32,
    pub rent: [i32; 6],
    pub tax: i32,
}

impl Space {
    pub fn ownable(&self) -> bool {
        matches!(self.kind, Kind::Street | Kind::Rail | Kind::Utility)
    }
    /// The usual cost of paying off a mortgage, on top of it.
    pub fn interest(&self) -> i32 {
        (self.mortgage + 9) / 10
    }
}

#[derive(Clone)]
pub struct Rules {
    /// Changes with any rule except the table size, so a net knows what it was trained on.
    pub id: u64,
    pub players: usize,
    pub start_cash: i32,
    pub go_salary: i32,
    pub land_on_go: i32,
    pub free_parking_pot: bool,
    pub auction: bool,
    pub actions_before_roll: bool,
    pub jail_fine: i32,
    pub jail_turns: u8,
    pub houses: i8,
    pub hotels: i8,
    pub bankrupt_deeds: Heir,
    /// Not a rule. Stops a game nobody can finish.
    pub max_rolls: u32,
    pub trade: TradeRules,
    pub board: Vec<Space>,
    pub group_names: Vec<String>,
    pub groups: Vec<Vec<usize>>,
    /// Spaces that can be owned.
    pub deeds: Vec<usize>,
    pub jail_space: usize,
    pub parking: usize,
    pub decks: [Vec<Card>; 2],
    /// Chance that one roll ends on each space, measured by simulation.
    pub landing: [f32; SPACES],
    pub variant: Arc<dyn Variant>,
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

impl Rules {
    pub fn load(path: &str) -> Result<Self, String> {
        let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
        let err = |p: &Path, e: toml::de::Error| format!("{}: {e}", p.display());
        let path = Path::new(path);
        let dir = path.parent().unwrap_or(Path::new("."));
        let mut f: RuleFile = toml::from_str(&read(path)?).map_err(|e| err(path, e))?;
        let (bp, cp) = (dir.join(&f.board), dir.join(&f.cards));
        let b: BoardFile = toml::from_str(&read(&bp)?).map_err(|e| err(&bp, e))?;
        let c: CardFile = toml::from_str(&read(&cp)?).map_err(|e| err(&cp, e))?;
        let players = std::mem::take(&mut f.players);
        (f.board, f.cards) = Default::default();
        let id = fnv(&format!("{f:?}{b:?}{c:?}"));
        f.players = players;
        if b.space.len() != SPACES {
            return Err(format!("board needs {SPACES} spaces, has {}", b.space.len()));
        }
        if !(2..=crate::state::MAXP).contains(&f.players) {
            return Err(format!("players must be 2 to {}", crate::state::MAXP));
        }
        for deck in [&c.chance, &c.chest] {
            if deck.iter().filter(|c| c.jail_free).count() > 1 {
                return Err("one jail_free card per deck at most".into());
            }
        }
        let mut group_names: Vec<String> = vec![];
        let mut groups: Vec<Vec<usize>> = vec![];
        let mut board = vec![];
        for (i, s) in b.space.into_iter().enumerate() {
            let mut group = usize::MAX;
            if let Some(name) = s.group {
                group = group_names.iter().position(|g| *g == name).unwrap_or_else(|| {
                    group_names.push(name);
                    groups.push(vec![]);
                    groups.len() - 1
                });
                groups[group].push(i);
            }
            let mut rent = [0; 6];
            for (to, from) in rent.iter_mut().zip(&s.rent) {
                *to = *from;
            }
            board.push(Space {
                name: s.name,
                kind: s.kind,
                group,
                price: s.price,
                mortgage: s.mortgage.unwrap_or(s.price / 2),
                house: s.house,
                rent,
                tax: s.amount,
            });
        }
        if let Some(g) = groups.iter().position(|g| g.len() > crate::features::GROUP_MOST) {
            return Err(format!("{} has more than {} spaces", group_names[g], crate::features::GROUP_MOST));
        }
        if groups.len() > GROUPS {
            return Err(format!("at most {GROUPS} groups"));
        }
        let jail_space = board.iter().position(|s| s.kind == Kind::Jail).ok_or("board has no jail")?;
        let parking = board.iter().position(|s| s.kind == Kind::Parking).ok_or("board has no free parking")?;
        let deeds = (0..SPACES).filter(|&i| board[i].ownable()).collect();
        let mut r = Rules {
            id,
            deeds,
            players: f.players,
            start_cash: f.start_cash,
            go_salary: f.go_salary,
            land_on_go: f.land_on_go,
            free_parking_pot: f.free_parking_pot,
            auction: f.auction,
            actions_before_roll: f.actions_before_roll,
            jail_fine: f.jail_fine,
            jail_turns: f.jail_turns,
            houses: f.houses,
            hotels: f.hotels,
            bankrupt_deeds: f.bankrupt_deeds,
            max_rolls: 1500,
            trade: f.trade,
            board,
            group_names,
            groups,
            jail_space,
            parking,
            decks: [c.chance, c.chest],
            landing: [0.0; SPACES],
            variant: Arc::new(Normal),
        };
        r.landing = r.measure_landing();
        Ok(r)
    }

    /// The same rules with a variant on top. `settings` is anything that says
    /// how it's set up, so nets can tell setups apart.
    pub fn with(self, variant: Arc<dyn Variant>, settings: &str) -> Rules {
        Rules { id: self.id ^ fnv(settings), variant, ..self }
    }

    /// The same rules at a table of `n`.
    pub fn seat(&self, n: usize) -> Rules {
        Rules { players: n, ..self.clone() }
    }

    /// What paying off a mortgage costs right now.
    pub fn buyback(&self, s: &State, sp: usize) -> i32 {
        self.board[sp].mortgage + self.variant.interest(self, s, sp)
    }

    pub fn allows(&self, item: TradeItem) -> bool {
        self.trade.allow.contains(&item)
    }

    pub fn nearest(&self, from: usize, kind: Kind) -> usize {
        (1..=SPACES).map(|d| (from + d) % SPACES).find(|&i| self.board[i].kind == kind).unwrap_or(from)
    }

    fn measure_landing(&self) -> [f32; SPACES] {
        let mut rng = Rng::new(7);
        let mut hits = [0u32; SPACES];
        let rolls = 400_000;
        let mut pos = 0;
        for _ in 0..rolls {
            pos = (pos + rng.die() + rng.die()) % SPACES;
            hits[pos] += 1;
            let deck = match self.board[pos].kind {
                Kind::Chance => 0,
                Kind::Chest => 1,
                Kind::GoToJail => {
                    pos = self.jail_space;
                    continue;
                }
                _ => continue,
            };
            let c = self.decks[deck][rng.below(self.decks[deck].len())];
            let to = if let Some(g) = c.go {
                g as usize
            } else if let Some(k) = c.nearest {
                self.nearest(pos, k)
            } else if c.back > 0 {
                (pos + SPACES - c.back as usize) % SPACES
            } else if c.jail {
                pos = self.jail_space;
                continue;
            } else {
                continue;
            };
            pos = to;
            hits[pos] += 1;
        }
        std::array::from_fn(|i| hits[i] as f32 / rolls as f32)
    }
}
