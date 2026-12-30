//! IGDB access: the random game picker (pullGame.mjs) and the guess search (searchGame.js).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::hash::Hash;

use anyhow::{Context, Result};
use rand::seq::SliceRandom;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use tokio::sync::OnceCell;

/// Default for TOP_N when it is not set in .env
const DEFAULT_TOP_N: u32 = 500;
const MIN_SCREENSHOTS: usize = 6;
const SEARCH_LIMIT: u32 = 20;

/// Build an image URL from IGDB's image id
pub fn image_url(size: &str, image_id: &str) -> String {
    format!("https://images.igdb.com/igdb/image/upload/{size}/{image_id}.jpg")
}

pub struct Igdb {
    http: reqwest::Client,
    client_id: String,
    secret: String,
    token: OnceCell<String>,
    /// How many of the top games (by total rating count) the random picker draws from
    top_n: u32,
}

/// A game as stored in the DB, cleaned up from IGDB's response.
#[derive(Debug, Clone)]
pub struct Game {
    pub id: u64,
    pub name: String,
    pub cover: String,
    pub screenshots: Vec<String>,
    pub first_release_date: i64,
    pub total_rating: f64,
    pub total_rating_count: u32,
    pub genres: Vec<String>,
    pub platforms: Vec<String>,
    pub developers: Vec<String>,
    pub alternative_names: Vec<String>,
    pub similar_games: Vec<String>,
    pub franchises: Vec<String>,
}

/// One result of the guess search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: u64,
    pub name: String,
    pub year: Option<i32>,
    pub franchises: Vec<String>,
}

impl std::fmt::Display for SearchResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.year {
            Some(year) => write!(f, "{} ({year})", self.name),
            None => f.write_str(&self.name),
        }
    }
}

impl Igdb {
    pub fn from_env() -> Result<Self> {
        let var = |name| std::env::var(name).with_context(|| format!("{name} is not set (.env)"));
        let top_n = match std::env::var("TOP_N") {
            Ok(value) => match value.trim().parse::<u32>() {
                Ok(n) if n > 0 => n,
                _ => anyhow::bail!("TOP_N must be a positive integer (.env), got {value:?}"),
            },
            Err(_) => DEFAULT_TOP_N,
        };
        Ok(Self {
            http: reqwest::Client::new(),
            client_id: var("TWITCH_CLIENT_ID")?,
            secret: var("TWITCH_SECRET")?,
            token: OnceCell::new(),
            top_n,
        })
    }

    // Get the Twitch app token on first use and reuse it for later calls
    // (if getting it fails, the cell stays empty and the next call retries)
    async fn access_token(&self) -> Result<&str> {
        #[derive(Deserialize)]
        struct Token {
            access_token: String,
        }

        let token = self
            .token
            .get_or_try_init(|| async {
                let url = format!(
                    "https://id.twitch.tv/oauth2/token?client_id={}&client_secret={}&grant_type=client_credentials",
                    self.client_id, self.secret
                );
                let token: Token =
                    self.http.post(url).send().await?.error_for_status()?.json().await?;
                anyhow::Ok(token.access_token)
            })
            .await?;
        Ok(token)
    }

    async fn igdb<T: DeserializeOwned>(&self, endpoint: &str, body: String) -> Result<T> {
        let response = self
            .http
            .post(format!("https://api.igdb.com/v4/{endpoint}"))
            .header("Client-ID", &self.client_id)
            .bearer_auth(self.access_token().await?)
            .body(body)
            .send()
            .await?
            .error_for_status()
            .with_context(|| format!("IGDB {endpoint} request failed"))?;
        Ok(response.json().await?)
    }

    // Fetch the game at a given offset within the top N by total rating count, skipping excluded ids
    async fn fetch_game_at(&self, offset: u32, exclude_clause: &str) -> Result<Option<RawGame>> {
        let games: Vec<RawGame> = self
            .igdb(
                "games",
                format!(
                    "fields name,cover.image_id,screenshots.image_id,first_release_date,total_rating,total_rating_count,
                      genres.name,release_dates.date,release_dates.platform.name,
                      involved_companies.company.name,involved_companies.developer,alternative_names.name,similar_games.name,franchise.name,franchises.name;
                    where screenshots != null & cover != null & total_rating != null & first_release_date != null & game_type = 0{exclude_clause};
                    sort total_rating_count desc;
                    limit 1;
                    offset {offset};"
                ),
            )
            .await?;
        Ok(games.into_iter().next())
    }

    /// Returns a random game from the top TOP_N (from .env, default DEFAULT_TOP_N) on IGDB (by total rating count)
    /// that has at least MIN_SCREENSHOTS screenshots and is not in `exclude_ids` (already stored or rejected).
    pub async fn fetch_random_game(&self, exclude_ids: &[u64]) -> Result<Game> {
        // Games already in the DB are left out of the query, so the top N is taken from the rest
        let mut exclude_clause = String::new();
        if let Some((first, rest)) = exclude_ids.split_first() {
            write!(exclude_clause, " & id != ({first}")?;
            for id in rest {
                write!(exclude_clause, ",{id}")?;
            }
            exclude_clause.push(')');
        }

        // Try the offsets in random order; if a game has too few screenshots, try the next one.
        // Each offset is tried once, so this ends after at most TOP_N requests.
        let mut offsets: Vec<u32> = (0..self.top_n).collect();
        offsets.shuffle(&mut rand::rng());
        for offset in offsets {
            if let Some(candidate) = self.fetch_game_at(offset, &exclude_clause).await?
                && candidate.screenshots.len() >= MIN_SCREENSHOTS
            {
                return candidate.clean();
            }
        }
        anyhow::bail!("None of the top {} games has {MIN_SCREENSHOTS}+ screenshots", self.top_n)
    }

    /// Main games matching `query`, for the guess picker.
    pub async fn search(&self, query: &str) -> Result<Vec<SearchResult>> {
        #[derive(Deserialize)]
        struct RawResult {
            id: u64,
            name: String,
            first_release_date: Option<i64>,
            franchise: Option<Named>,
            #[serde(default)]
            franchises: Vec<Named>,
        }

        let results: Vec<RawResult> = self
            .igdb(
                "games",
                format!(
                    r#"search "{}"; fields name,first_release_date,franchise.name,franchises.name; limit {SEARCH_LIMIT}; where game_type = 0 & version_parent = null;"#,
                    query.replace('"', r#"\""#)
                ),
            )
            .await?;
        Ok(results
            .into_iter()
            .map(|r| SearchResult {
                id: r.id,
                name: r.name,
                year: r.first_release_date.map(|t| civil_date(t).0),
                franchises: merge_franchises(r.franchise, r.franchises),
            })
            .collect())
    }
}

#[derive(Deserialize)]
struct Named {
    name: String,
}

#[derive(Deserialize)]
struct ImageRef {
    image_id: String,
}

#[derive(Deserialize)]
struct RawReleaseDate {
    date: Option<i64>,
    platform: Option<Named>,
}

#[derive(Deserialize)]
struct RawCompany {
    company: Named,
    developer: bool,
}

#[derive(Deserialize)]
struct RawGame {
    id: u64,
    name: String,
    cover: Option<ImageRef>,
    #[serde(default)]
    screenshots: Vec<ImageRef>,
    first_release_date: i64,
    total_rating: f64,
    #[serde(default)]
    total_rating_count: u32,
    #[serde(default)]
    genres: Vec<Named>,
    #[serde(default)]
    release_dates: Vec<RawReleaseDate>,
    #[serde(default)]
    involved_companies: Vec<RawCompany>,
    #[serde(default)]
    alternative_names: Vec<Named>,
    #[serde(default)]
    similar_games: Vec<Named>,
    franchise: Option<Named>,
    #[serde(default)]
    franchises: Vec<Named>,
}

impl RawGame {
    fn clean(self) -> Result<Game> {
        let names = |list: Vec<Named>| unique(list.into_iter().map(|n| n.name));
        let first_release_date = self.first_release_date;
        Ok(Game {
            id: self.id,
            name: self.name,
            // Image IDs only. Build a URL with image_url(size, id)
            cover: self.cover.context("game has no cover")?.image_id,
            screenshots: self.screenshots.into_iter().map(|s| s.image_id).collect(),
            first_release_date,
            total_rating: self.total_rating,
            total_rating_count: self.total_rating_count,
            // Keep only platforms released on the original release date, and only developer companies.
            // Names are deduped, since each one is part of a primary key in the DB
            platforms: unique(
                self.release_dates
                    .into_iter()
                    .filter(|r| r.date == Some(first_release_date))
                    .filter_map(|r| r.platform.map(|p| p.name)),
            ),
            developers: unique(
                self.involved_companies
                    .into_iter()
                    .filter(|c| c.developer)
                    .map(|c| c.company.name),
            ),
            genres: names(self.genres),
            alternative_names: names(self.alternative_names),
            similar_games: names(self.similar_games),
            franchises: merge_franchises(self.franchise, self.franchises),
        })
    }
}

// IGDB splits these into the main franchise and the other ones; merge them, main first
fn merge_franchises(main: Option<Named>, others: Vec<Named>) -> Vec<String> {
    unique(main.into_iter().chain(others).map(|f| f.name))
}

/// Dedupes, keeping the first occurrence of each item in order (like `[...new Set(items)]`).
fn unique<T: Eq + Hash + Clone>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut seen = HashSet::new();
    items
        .into_iter()
        .filter(|item| seen.insert(item.clone()))
        .collect()
}

/// Unix timestamp -> (year, month, day) in UTC.
pub fn civil_date(timestamp: i64) -> (i32, u32, u32) {
    // Howard Hinnant's days_from_civil, inverted
    let z = timestamp.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = (yoe + era * 400 + i64::from(month <= 2)) as i32;
    (year, month, day)
}

/// Unix timestamp -> YYYY-MM-DD (UTC)
pub fn iso_date(timestamp: i64) -> String {
    let (y, m, d) = civil_date(timestamp);
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(iso_date(0), "1970-01-01");
        assert_eq!(iso_date(911_606_400), "1998-11-21"); // Ocarina of Time
        assert_eq!(iso_date(951_782_400), "2000-02-29");
        assert_eq!(iso_date(-86_400), "1969-12-31");
    }

    #[test]
    fn unique_keeps_first_order() {
        assert_eq!(unique(["b", "a", "b", "c", "a"]), ["b", "a", "c"]);
    }
}
