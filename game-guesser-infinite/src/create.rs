//! Creating a new game (fetchGame.mjs): pick a random game on IGDB, download its images,
//! pick the levels, and store it.

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{Context, Result};
use futures::StreamExt;
use futures::stream::FuturesUnordered;
use tokio::io::AsyncWriteExt;

use crate::db::Db;
use crate::igdb::{Igdb, image_url};
use crate::levels::{self, Detectors, Picked};
use crate::round::Round;

/// The models are loaded once, on the first new game, and kept.
static DETECTORS: LazyLock<Arc<Mutex<Detectors>>> = LazyLock::new(Default::default);

#[derive(Debug, Clone)]
pub enum Progress {
    PickingGame,
    Downloading { done: usize, total: usize },
    LoadingModels,
    Cropping,
}

impl std::fmt::Display for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Progress::PickingGame => f.write_str("Picking a game…"),
            Progress::Downloading { done, total } => {
                write!(f, "Downloading images {done}/{total}…")
            }
            Progress::LoadingModels => f.write_str("Loading models…"),
            Progress::Cropping => f.write_str("Cropping levels…"),
        }
    }
}

pub fn game_dir(games_dir: &Path, igdb_id: u64) -> PathBuf {
    games_dir.join(igdb_id.to_string())
}

// mkdir games/<game_id>/raw and games/<game_id>/processed
async fn ensure_game_dirs(base: &Path) -> Result<()> {
    tokio::try_join!(
        tokio::fs::create_dir_all(base.join("raw")),
        tokio::fs::create_dir_all(base.join("processed"))
    )?;
    Ok(())
}

async fn download_file(http: &reqwest::Client, url: &str, dest: &Path) -> Result<()> {
    let response = http.get(url).send().await?;
    if !response.status().is_success() {
        anyhow::bail!("Download failed: {} ({url})", response.status());
    }
    let mut file = tokio::fs::File::create(dest).await?;
    let mut body = response.bytes_stream();
    while let Some(chunk) = body.next().await {
        file.write_all(&chunk?).await?;
    }
    file.flush().await?;
    Ok(())
}

/// Creates a new, playable game and returns its round. Games whose screenshots are all unusable
/// are remembered as rejected and replaced by another random one.
pub async fn create_game(
    igdb: &Igdb,
    db: &Arc<Db>,
    games_dir: &Path,
    mut report: impl FnMut(Progress),
) -> Result<Round> {
    let http = reqwest::Client::new();
    loop {
        report(Progress::PickingGame);
        let game = igdb.fetch_random_game(&db.excluded_ids()?).await?;
        let base = game_dir(games_dir, game.id);

        let result = async {
            ensure_game_dirs(&base).await?;

            // download images: the cover, then the screenshots (all at once)
            let raw = base.join("raw");
            let mut downloads: FuturesUnordered<_> =
                std::iter::once((image_url("t_cover_big", &game.cover), raw.join("cover.jpg")))
                    .chain(game.screenshots.iter().enumerate().map(|(i, id)| {
                        // no need to make it 1-indexed since these are raw
                        (
                            image_url("t_1080p", id),
                            raw.join(format!("screenshot_{i}.jpg")),
                        )
                    }))
                    .map(|(url, dest)| {
                        let http = &http;
                        async move { download_file(http, &url, &dest).await }
                    })
                    .collect();
            let total = downloads.len();
            report(Progress::Downloading { done: 0, total });
            let mut done = 0;
            while let Some(result) = downloads.next().await {
                result?;
                done += 1;
                report(Progress::Downloading { done, total });
            }

            report(Progress::LoadingModels);
            Detectors::load_missing(&DETECTORS).await;

            // pick the levels before writing to the db, so the db never has a game without its levels
            report(Progress::Cropping);
            let (detectors, id, name, alts, dir) = (
                DETECTORS.clone(),
                game.id,
                game.name.clone(),
                game.alternative_names.clone(),
                base.clone(),
            );
            tokio::task::spawn_blocking(move || {
                let mut detectors = detectors.lock().unwrap_or_else(|p| p.into_inner());
                levels::pick_levels(&mut detectors, id, &name, &alts, &dir)
            })
            .await
            .context("level picker crashed")?
        }
        .await;

        match result {
            Ok(Picked::Written) => {
                // write game data to the db, only after its images and levels are on disk
                return db.insert_game(&game);
            }
            Ok(Picked::NoUsableScreenshots(reason)) => {
                eprintln!("  rejected game {} ({}): {reason}", game.name, game.id);
                db.reject_game(game.id, &reason)?;
                let _ = tokio::fs::remove_dir_all(&base).await;
            }
            Err(e) => {
                // don't leave half-downloaded games behind
                let _ = tokio::fs::remove_dir_all(&base).await;
                return Err(e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// End to end, into a temporary folder: `cargo test -- --ignored --nocapture`
    /// (needs TWITCH_CLIENT_ID and TWITCH_SECRET, from the crate's .env or the environment).
    #[test]
    #[ignore = "hits IGDB, the image CDN and Hugging Face"]
    fn creates_a_playable_game() -> Result<()> {
        let _ = dotenvy::from_path(Path::new(env!("CARGO_MANIFEST_DIR")).join(".env"));
        let dir = std::env::temp_dir().join(format!("ggi-create-test-{}", std::process::id()));
        let db = Arc::new(Db::open(&dir.join("games.db"))?);
        let igdb = Igdb::from_env()?;
        let games_dir = dir.join("games");

        let round =
            tokio::runtime::Runtime::new()?.block_on(create_game(&igdb, &db, &games_dir, |p| {
                eprintln!("progress: {p}")
            }))?;
        eprintln!(
            "created {} ({}), round {}",
            round.name, round.igdb_id, round.number
        );

        let processed = game_dir(&games_dir, round.igdb_id).join("processed");
        for level in 1..=crate::round::LEVELS {
            let img = image::open(processed.join(format!("screenshot_{level}.jpg")))?;
            assert_eq!((img.width(), img.height()), (1920, 1080));
        }
        assert!(processed.join("manifest.json").exists());
        let rounds = db.load_rounds()?;
        assert_eq!((rounds.len(), rounds[0].igdb_id), (1, round.igdb_id));
        eprintln!("left in {} for inspection", dir.display());
        Ok(())
    }
}
