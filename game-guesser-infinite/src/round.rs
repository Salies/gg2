//! A round: one game to guess, its tips, and the guesses made so far.

use crate::igdb::SearchResult;

pub const LEVELS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Correct,
    /// Another game in the same franchise as the answer.
    Franchise,
    Wrong,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Correct => "correct",
            Verdict::Franchise => "franchise",
            Verdict::Wrong => "wrong",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "correct" => Verdict::Correct,
            "franchise" => Verdict::Franchise,
            "wrong" => Verdict::Wrong,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Guess {
    pub igdb_id: u64,
    pub name: String,
    pub verdict: Verdict,
    /// The franchise it shares with the answer, for [`Verdict::Franchise`].
    pub shared_franchise: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Round {
    pub igdb_id: u64,
    pub number: u32,
    pub name: String,
    pub rating: f64,
    pub release_date: String, // YYYY-MM-DD
    pub platforms: Vec<String>,
    pub genres: Vec<String>,
    pub developers: Vec<String>,
    pub franchises: Vec<String>,
    pub guesses: Vec<Guess>,
}

impl Round {
    /// Judges a picked search result: correct if it's the same IGDB game, right franchise
    /// if it shares a franchise with the answer.
    pub fn judge(&self, pick: &SearchResult) -> Guess {
        let shared_franchise = (pick.id != self.igdb_id)
            .then(|| {
                self.franchises
                    .iter()
                    .find(|f| pick.franchises.contains(f))
                    .cloned()
            })
            .flatten();
        let verdict = if pick.id == self.igdb_id {
            Verdict::Correct
        } else if shared_franchise.is_some() {
            Verdict::Franchise
        } else {
            Verdict::Wrong
        };
        Guess {
            igdb_id: pick.id,
            name: pick.name.clone(),
            verdict,
            shared_franchise,
        }
    }

    pub fn won(&self) -> bool {
        self.guesses
            .last()
            .is_some_and(|g| g.verdict == Verdict::Correct)
    }

    pub fn finished(&self) -> bool {
        self.won() || self.guesses.len() >= LEVELS
    }

    /// Every guess except the winning one.
    pub fn misses(&self) -> impl Iterator<Item = &Guess> {
        self.guesses
            .iter()
            .filter(|g| g.verdict != Verdict::Correct)
    }

    /// Highest level that can be viewed.
    pub fn unlocked(&self) -> usize {
        if self.finished() {
            LEVELS
        } else {
            self.guesses.len() + 1
        }
    }

    /// The level being played, or the one the round ended on (game.current_screenshot_number).
    pub fn current_level(&self) -> usize {
        if self.finished() {
            self.guesses.len()
        } else {
            self.guesses.len() + 1
        }
    }

    /// The tip shown with a level (1-indexed). Level 1 has none; then
    /// score, platforms, genres, release year, developer.
    pub fn tip(&self, level: usize) -> Option<String> {
        match level {
            2 => Some(format!("IGDB Score: {}", self.rating.round())),
            3 => Some(format!("Platforms: {}", self.platforms.join(", "))),
            4 => Some(format!("Genres: {}", self.genres.join(", "))),
            5 => Some(format!("Original Release: {}", &self.release_date[..4])),
            6 => Some(format!("Developer: {}", self.developers.join(", "))),
            _ => None,
        }
    }

    /// Sidebar entry, e.g. "Game 1 - 🟡 🟡 ▪️ ✅", "Game 2 - ✨", "Game 5".
    /// One emoji per miss (▪️ wrong, 🟡 right franchise), then ✅ (won), ✨ (won first try) or ❌ (lost).
    pub fn label(&self) -> String {
        let mut marks: Vec<&str> = self
            .misses()
            .map(|g| {
                if g.verdict == Verdict::Franchise {
                    "🟡"
                } else {
                    "▪️"
                }
            })
            .collect();
        if self.won() {
            marks.push(if self.guesses.len() == 1 {
                "✨"
            } else {
                "✅"
            });
        } else if self.finished() {
            marks.push("❌");
        }
        if marks.is_empty() {
            format!("Game {}", self.number)
        } else {
            format!("Game {} - {}", self.number, marks.join(" "))
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn round() -> Round {
        Round {
            igdb_id: 1029,
            number: 1,
            name: "The Legend of Zelda: Ocarina of Time".into(),
            rating: 91.66,
            release_date: "1998-11-21".into(),
            platforms: vec!["Nintendo 64".into()],
            genres: vec!["Adventure".into(), "Puzzle".into()],
            developers: vec!["Nintendo EAD".into()],
            franchises: vec!["The Legend of Zelda".into()],
            guesses: vec![],
        }
    }

    pub fn pick(id: u64, name: &str, franchises: &[&str]) -> SearchResult {
        SearchResult {
            id,
            name: name.into(),
            year: None,
            franchises: franchises.iter().map(|f| f.to_string()).collect(),
        }
    }

    #[test]
    fn judging_and_labels() {
        let mut round = round();
        let majora = round.judge(&pick(1030, "Majora's Mask", &["The Legend of Zelda"]));
        assert_eq!(majora.verdict, Verdict::Franchise);
        assert_eq!(
            majora.shared_franchise.as_deref(),
            Some("The Legend of Zelda")
        );
        round.guesses.push(majora);
        round
            .guesses
            .push(round.judge(&pick(7, "Banjo-Kazooie", &["Banjo-Kazooie"])));
        assert_eq!((round.current_level(), round.unlocked()), (3, 3));
        let oot = round.judge(&pick(1029, "Ocarina of Time", &["The Legend of Zelda"]));
        assert_eq!(
            (oot.verdict, oot.shared_franchise.as_deref()),
            (Verdict::Correct, None)
        );
        round.guesses.push(oot);
        assert!(round.won() && round.finished());
        assert_eq!((round.current_level(), round.unlocked()), (3, LEVELS));
        assert_eq!(round.label(), "Game 1 - 🟡 ▪️ ✅");
    }

    #[test]
    fn tips_in_order() {
        let round = round();
        let tips: Vec<_> = (1..=LEVELS).map(|l| round.tip(l)).collect();
        assert_eq!(tips[0], None);
        assert_eq!(tips[1].as_deref(), Some("IGDB Score: 92"));
        assert_eq!(tips[4].as_deref(), Some("Original Release: 1998"));
    }
}
