//! The SQLite database: schema (initDb.js), stored games (fetchGame.mjs) and rounds.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result};
use rusqlite::{Connection, params};

use crate::igdb::{self, Game};
use crate::round::{Guess, Round, Verdict};

pub struct Db(Mutex<Connection>);

impl Db {
    /// Opens the DB, creating it and its tables if needed.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let conn =
            Connection::open(path).with_context(|| format!("can't open {}", path.display()))?;
        // also turns on foreign keys, which is per connection
        conn.execute_batch(include_str!("../create.sql"))?;
        Ok(Self(Mutex::new(conn)))
    }

    fn conn(&self) -> MutexGuard<'_, Connection> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// IGDB ids of the games already stored in the DB, or rejected
    pub fn excluded_ids(&self) -> Result<Vec<u64>> {
        let conn = self.conn();
        let mut stmt =
            conn.prepare("select igdb_id from game union all select igdb_id from rejected_game")?;
        let ids = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(ids)
    }

    pub fn reject_game(&self, igdb_id: u64, reason: &str) -> Result<()> {
        self.conn().execute(
            "insert or replace into rejected_game (igdb_id, rejected_reason) values (?, ?)",
            params![igdb_id, reason],
        )?;
        Ok(())
    }

    /// Writes a new game and returns it as a fresh round, numbered after the last one.
    pub fn insert_game(&self, game: &Game) -> Result<Round> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let release_date = igdb::iso_date(game.first_release_date); // unix timestamp -> YYYY-MM-DD (UTC)
        let number: u32 = tx.query_row(
            "select coalesce(max(game_number), 0) + 1 from game",
            [],
            |r| r.get(0),
        )?;
        tx.execute(
            "insert into game (
                igdb_id, game_number, game_name, game_cover_image_id, game_rating, game_rating_count,
                game_original_release_date, game_raw_screenshot_count
            ) values (?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                game.id,
                number,
                game.name,
                game.cover,
                game.total_rating,
                game.total_rating_count,
                release_date,
                game.screenshots.len(),
            ],
        )?;

        // insert one row per name into a (igdb_game_id, <column>) table
        for (table, names) in [
            (NameTable::Genre, &game.genres),
            (NameTable::Platform, &game.platforms),
            (NameTable::Developer, &game.developers),
            (NameTable::AltName, &game.alternative_names),
            (NameTable::SimilarGame, &game.similar_games),
            (NameTable::Franchise, &game.franchises),
        ] {
            let (table, column) = table.sql();
            let mut stmt = tx.prepare_cached(&format!(
                "insert into {table} (igdb_game_id, {column}) values (?, ?)"
            ))?;
            for name in names {
                stmt.execute(params![game.id, name])?;
            }
        }
        tx.commit()?;

        Ok(Round {
            igdb_id: game.id,
            number,
            name: game.name.clone(),
            rating: game.total_rating,
            release_date,
            platforms: game.platforms.clone(),
            genres: game.genres.clone(),
            developers: game.developers.clone(),
            franchises: game.franchises.clone(),
            guesses: Vec::new(),
        })
    }

    /// Records the next guess of a round and the level it reached.
    pub fn insert_guess(&self, round: &Round, guess: &Guess) -> Result<()> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute(
            "insert into guess (
                igdb_game_id, guess_number, guessed_igdb_id, guessed_name, verdict, shared_franchise_name
            ) values (?, ?, ?, ?, ?, ?)",
            params![
                round.igdb_id,
                round.guesses.len(),
                guess.igdb_id,
                guess.name,
                guess.verdict.as_str(),
                guess.shared_franchise,
            ],
        )?;
        tx.execute(
            "update game set current_screenshot_number = ? where igdb_id = ?",
            params![round.current_level(), round.igdb_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Every round, in order, with its tips and guesses. One query per table, not per game.
    pub fn load_rounds(&self) -> Result<Vec<Round>> {
        let conn = self.conn();
        let names = |table: NameTable| -> Result<HashMap<u64, Vec<String>>> {
            let (table, column) = table.sql();
            // rowid order = insertion order = IGDB's order
            let mut stmt = conn.prepare(&format!(
                "select igdb_game_id, {column} from {table} order by rowid"
            ))?;
            let mut map: HashMap<u64, Vec<String>> = HashMap::new();
            for row in stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))? {
                let (id, name) = row?;
                map.entry(id).or_default().push(name);
            }
            Ok(map)
        };
        let mut platforms = names(NameTable::Platform)?;
        let mut genres = names(NameTable::Genre)?;
        let mut developers = names(NameTable::Developer)?;
        let mut franchises = names(NameTable::Franchise)?;

        let mut guesses: HashMap<u64, Vec<Guess>> = HashMap::new();
        let mut stmt = conn.prepare(
            "select igdb_game_id, guessed_igdb_id, guessed_name, verdict, shared_franchise_name
             from guess order by igdb_game_id, guess_number",
        )?;
        for row in stmt.query_map([], |r| {
            let verdict: String = r.get(3)?;
            Ok((
                r.get::<_, u64>(0)?,
                Guess {
                    igdb_id: r.get(1)?,
                    name: r.get(2)?,
                    verdict: Verdict::parse(&verdict).unwrap_or(Verdict::Wrong),
                    shared_franchise: r.get(4)?,
                },
            ))
        })? {
            let (id, guess) = row?;
            guesses.entry(id).or_default().push(guess);
        }

        let mut stmt = conn.prepare(
            "select igdb_id, game_number, game_name, game_rating, game_original_release_date
             from game order by game_number",
        )?;
        let rounds = stmt
            .query_map([], |r| {
                let id: u64 = r.get(0)?;
                Ok(Round {
                    igdb_id: id,
                    number: r.get(1)?,
                    name: r.get(2)?,
                    rating: r.get(3)?,
                    release_date: r.get(4)?,
                    platforms: platforms.remove(&id).unwrap_or_default(),
                    genres: genres.remove(&id).unwrap_or_default(),
                    developers: developers.remove(&id).unwrap_or_default(),
                    franchises: franchises.remove(&id).unwrap_or_default(),
                    guesses: guesses.remove(&id).unwrap_or_default(),
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rounds)
    }
}

/// The (igdb_game_id, name) tables. Table and column names can't be bound as parameters,
/// so they come from here, never from data.
#[derive(Clone, Copy)]
enum NameTable {
    Genre,
    Platform,
    Developer,
    AltName,
    SimilarGame,
    Franchise,
}

impl NameTable {
    fn sql(self) -> (&'static str, &'static str) {
        match self {
            NameTable::Genre => ("genre", "genre_name"),
            NameTable::Platform => ("platform", "platform_name"),
            NameTable::Developer => ("developer", "developer_name"),
            NameTable::AltName => ("alt_name", "game_alt_name"),
            NameTable::SimilarGame => ("similar_game", "similar_game_name"),
            NameTable::Franchise => ("franchise", "franchise_name"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round::tests::pick;

    fn game() -> Game {
        Game {
            id: 26226,
            name: "Celeste".into(),
            cover: "co1abc".into(),
            screenshots: vec!["a".into(); 7],
            first_release_date: 1_516_838_400,
            total_rating: 89.0,
            total_rating_count: 900,
            genres: vec!["Platform".into(), "Indie".into()],
            platforms: vec!["PC (Microsoft Windows)".into(), "Nintendo Switch".into()],
            developers: vec!["Extremely OK Games".into()],
            alternative_names: vec!["Celeste.exe".into()],
            similar_games: vec![],
            franchises: vec!["Celeste".into()],
        }
    }

    #[test]
    fn round_trip() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ggi-db-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db = Db::open(&dir.join("games.db"))?;

        let mut round = db.insert_game(&game())?;
        assert_eq!(
            (round.number, round.release_date.as_str()),
            (1, "2018-01-25")
        );
        db.reject_game(42, "no usable screenshots")?;
        assert_eq!(db.excluded_ids()?, [26226, 42]);

        let guess = round.judge(&pick(99, "Celeste 64", &["Celeste"]));
        round.guesses.push(guess.clone());
        db.insert_guess(&round, &guess)?;

        let loaded = db.load_rounds()?;
        assert_eq!(loaded.len(), 1);
        let loaded = &loaded[0];
        assert_eq!(
            loaded.platforms,
            ["PC (Microsoft Windows)", "Nintendo Switch"]
        ); // IGDB order kept
        assert_eq!(loaded.guesses.len(), 1);
        assert_eq!(loaded.guesses[0].verdict, Verdict::Franchise);
        assert_eq!(
            loaded.guesses[0].shared_franchise.as_deref(),
            Some("Celeste")
        );
        drop(db);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
