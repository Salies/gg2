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
}

impl Game {
    /// The tip shown with a level (1-indexed). Level 1 has none; then
    /// score, platforms, genres, release year, developer.
    pub fn tip(&self, level: usize) -> Option<String> {
        match level {
            2 => Some(format!("Score: {}", self.rating.round())),
            3 => Some(format!("Platforms: {}", self.platforms.join(", "))),
            4 => Some(format!("Genres: {}", self.genres.join(", "))),
            5 => Some(format!("Original Release: {}", &self.release_date[..4])),
            6 => Some(format!("Developer: {}", self.developers.join(", "))),
            _ => None,
        }
    }

    /// Case-insensitive, ignoring surrounding whitespace, against the name or any alt name.
    pub fn matches(&self, guess: &str) -> bool {
        let guess = guess.trim().to_lowercase();
        std::iter::once(&self.name)
            .chain(self.alt_names)
            .any(|name| name.trim().to_lowercase() == guess)
    }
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
    },
    Game {
        name: "Beyond Good & Evil",
        alt_names: &["Beyond Good and Evil", "BG&E"],
        rating: 84.3,
        platforms: &["PlayStation 2", "Xbox", "PC (Microsoft Windows)"],
        genres: &["Adventure", "Puzzle"],
        release_date: "2003-11-11",
        developers: &["Ubisoft Montpellier"],
    },
    Game {
        name: "Hollow Knight",
        alt_names: &["HK"],
        rating: 90.4,
        platforms: &["Linux", "Mac", "PC (Microsoft Windows)"],
        genres: &["Adventure", "Indie", "Platform"],
        release_date: "2017-02-24",
        developers: &["Team Cherry"],
    },
    Game {
        name: "Portal 2",
        alt_names: &["Portal II"],
        rating: 92.8,
        platforms: &["Mac", "PC (Microsoft Windows)", "PlayStation 3", "Xbox 360"],
        genres: &["Platform", "Puzzle", "Shooter"],
        release_date: "2011-04-18",
        developers: &["Valve"],
    },
    Game {
        name: "Half-Life 2",
        alt_names: &["Half-Life II", "HL2"],
        rating: 91.9,
        platforms: &["PC (Microsoft Windows)"],
        genres: &["Shooter"],
        release_date: "2004-11-16",
        developers: &["Valve"],
    },
];

/// Finished rounds the sidebar starts with, mirroring uiMock: •••✓, ✦, ••••••✗, •✓.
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
