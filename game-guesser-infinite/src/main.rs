//! Game Guesser Infinite: an endless, fully automated "guess the game from its screenshots".
//! Each new game is picked at random from IGDB's most rated, its screenshots are cropped
//! into 6 levels on the spot, and everything is kept in a local SQLite DB.

mod create;
mod db;
mod igdb;
mod levels;
mod round;
mod ui;

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// Everything lives inside the crate folder: .env, data/games.db and data/games/<igdb_id>/
static CRATE_DIR: &str = env!("CARGO_MANIFEST_DIR");
pub static DB_PATH: LazyLock<PathBuf> =
    LazyLock::new(|| Path::new(CRATE_DIR).join("data").join("games.db"));
pub static GAMES_DIR: LazyLock<PathBuf> =
    LazyLock::new(|| Path::new(CRATE_DIR).join("data").join("games"));

fn main() -> iced::Result {
    // TWITCH_CLIENT_ID and TWITCH_SECRET
    if let Err(e) = dotenvy::from_path(Path::new(CRATE_DIR).join(".env")) {
        eprintln!("couldn't load .env: {e}");
    }
    ui::run()
}
