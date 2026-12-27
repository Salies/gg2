//! Hardcoded mock data, shaped like the rows in data/games.db.
//! Ocarina of Time and Celeste are copied from the DB; the rest are written by hand
//! (values approximate).

pub const LEVELS: usize = 6;

pub struct Game {
    pub name: &'static str,
    pub alt_names: &'static [&'static str],
    pub rating: f64,
    pub platforms: &'static [&'static str],
    pub genres: &'static [&'static str],
    pub release_date: &'static str, // YYYY-MM-DD
    pub developers: &'static [&'static str],
    pub franchise: Option<Franchise>,
}

/// The franchise a game belongs to, and the names (main and alternative) of the
/// other games in it. Guessing one of those is a "right franchise" miss.
pub struct Franchise {
    pub name: &'static str,
    pub other_games: &'static [&'static str],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Correct,
    /// Another game in the same franchise as the answer.
    Franchise,
    Wrong,
}

impl Game {
    /// The tip shown with a level (1-indexed). Level 1 has none; then
    /// score, platforms, genres, release year, developer.
    pub fn tip(&self, level: usize) -> Option<String> {
        match level {
            2 => Some(format!("IGDB User Score: {}", self.rating.round())),
            3 => Some(format!("Platforms: {}", self.platforms.join(", "))),
            4 => Some(format!("Genres: {}", self.genres.join(", "))),
            5 => Some(format!("Original Release: {}", &self.release_date[..4])),
            6 => Some(format!("Developer: {}", self.developers.join(", "))),
            _ => None,
        }
    }

    /// Case-insensitive, ignoring surrounding whitespace, against the name or any alt name.
    pub fn matches(&self, guess: &str) -> bool {
        std::iter::once(&self.name)
            .chain(self.alt_names)
            .any(|name| same_name(name, guess))
    }

    /// Same matching rules as [`Game::matches`], against the franchise's other games.
    pub fn judge(&self, guess: &str) -> Verdict {
        if self.matches(guess) {
            Verdict::Correct
        } else if self
            .franchise
            .as_ref()
            .is_some_and(|f| f.other_games.iter().any(|name| same_name(name, guess)))
        {
            Verdict::Franchise
        } else {
            Verdict::Wrong
        }
    }
}

fn same_name(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

pub const GAMES: &[Game] = &[
    Game {
        name: "The Legend of Zelda: Ocarina of Time",
        alt_names: &[
            "Ocarina of Time",
            "OoT",
            "TLoZ: Ocarina of Time",
            "TLoZ: OoT",
            "Toki no Ocarina",
            "Zelda 64",
        ],
        rating: 91.65795612206978,
        platforms: &["Nintendo 64"],
        genres: &["Adventure", "Puzzle"],
        release_date: "1998-11-21",
        developers: &["Nintendo Entertainment Analysis & Development"],
        franchise: Some(Franchise {
            name: "The Legend of Zelda",
            other_games: &[
                "The Legend of Zelda",
                "Zelda II: The Adventure of Link",
                "The Legend of Zelda: A Link to the Past",
                "A Link to the Past",
                "The Legend of Zelda: Majora's Mask",
                "Majora's Mask",
                "The Legend of Zelda: The Wind Waker",
                "The Wind Waker",
                "The Legend of Zelda: Twilight Princess",
                "Twilight Princess",
                "The Legend of Zelda: Breath of the Wild",
                "Breath of the Wild",
                "BotW",
            ],
        }),
    },
    Game {
        name: "Celeste",
        alt_names: &["Celeste.exe"],
        rating: 89.00259941545339,
        platforms: &[
            "Linux",
            "Mac",
            "Nintendo Switch",
            "PC (Microsoft Windows)",
            "PlayStation 4",
            "Xbox One",
        ],
        genres: &["Adventure", "Indie", "Platform"],
        release_date: "2018-01-25",
        developers: &["Extremely OK Games"],
        franchise: None,
    },
    Game {
        name: "Beyond Good & Evil",
        alt_names: &["Beyond Good and Evil", "BG&E"],
        rating: 84.3,
        platforms: &["PlayStation 2", "Xbox", "PC (Microsoft Windows)"],
        genres: &["Adventure", "Puzzle"],
        release_date: "2003-11-11",
        developers: &["Ubisoft Montpellier"],
        franchise: Some(Franchise {
            name: "Beyond Good & Evil",
            other_games: &["Beyond Good & Evil 2", "Beyond Good and Evil 2", "BG&E 2"],
        }),
    },
    Game {
        name: "Hollow Knight",
        alt_names: &["HK"],
        rating: 90.4,
        platforms: &["Linux", "Mac", "PC (Microsoft Windows)"],
        genres: &["Adventure", "Indie", "Platform"],
        release_date: "2017-02-24",
        developers: &["Team Cherry"],
        franchise: Some(Franchise {
            name: "Hollow Knight",
            other_games: &["Hollow Knight: Silksong", "Silksong"],
        }),
    },
    Game {
        name: "Portal 2",
        alt_names: &["Portal II"],
        rating: 92.8,
        platforms: &["Mac", "PC (Microsoft Windows)", "PlayStation 3", "Xbox 360"],
        genres: &["Platform", "Puzzle", "Shooter"],
        release_date: "2011-04-18",
        developers: &["Valve"],
        franchise: Some(Franchise {
            name: "Portal",
            other_games: &["Portal", "Portal: Still Alive"],
        }),
    },
    Game {
        name: "Half-Life 2",
        alt_names: &["Half-Life II", "HL2"],
        rating: 91.9,
        platforms: &["PC (Microsoft Windows)"],
        genres: &["Shooter"],
        release_date: "2004-11-16",
        developers: &["Valve"],
        franchise: Some(Franchise {
            name: "Half-Life",
            other_games: &[
                "Half-Life",
                "HL1",
                "Half-Life: Opposing Force",
                "Half-Life 2: Episode One",
                "Half-Life 2: Episode Two",
                "Half-Life: Alyx",
            ],
        }),
    },
];

/// Finished rounds the sidebar starts with, mirroring uiMock (•••✓, ✨, ••••••✗, •✓),
/// except that Game 1's first two misses are Zelda games, so it shows !!•✓.
/// Each entry is the list of guesses in order; round N plays GAMES[N - 1].
pub const SEEDED_GUESSES: &[&[&str]] = &[
    &[
        "Majora's Mask",
        "Twilight Princess",
        "Banjo-Kazooie",
        "Ocarina of Time",
    ],
    &["Celeste"],
    &[
        "Jak and Daxter",
        "Prince of Persia: The Sands of Time",
        "Psychonauts",
        "Ico",
        "Rayman 3",
        "Okami",
    ],
    &["Ori and the Blind Forest", "Hollow Knight"],
];
