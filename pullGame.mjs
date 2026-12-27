import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

process.loadEnvFile();

const TWITCH_CLIENT_ID = process.env.TWITCH_CLIENT_ID;
const TWITCH_SECRET = process.env.TWITCH_SECRET;
const TOP_N = 100;
const MIN_SCREENSHOTS = 6;
const DB_PATH = "data/games.db";

// Get the Twitch app token on first use and reuse it for later calls
let tokenPromise;
const getAccessToken = () =>
  (tokenPromise ??= fetch(
    `https://id.twitch.tv/oauth2/token?client_id=${TWITCH_CLIENT_ID}&client_secret=${TWITCH_SECRET}&grant_type=client_credentials`,
    { method: "POST" }
  )
    .then((r) => r.json())
    .then(({ access_token }) => access_token)
    .catch((err) => {
      tokenPromise = undefined; // let the next call retry
      throw err;
    }));

const igdb = async (endpoint, body) =>
  fetch(`https://api.igdb.com/v4/${endpoint}`, {
    method: "POST",
    headers: { "Client-ID": TWITCH_CLIENT_ID, Authorization: `Bearer ${await getAccessToken()}` },
    body,
  }).then((r) => r.json());

// IGDB ids of the games already stored in the DB
const readStoredIds = () => {
  const db = new DatabaseSync(DB_PATH);
  const ids = db.prepare("select igdb_id from game").all().map((r) => r.igdb_id);
  db.close();
  return ids;
};

// Fetch the game at a given offset within the top N by total rating count, skipping excluded ids
const fetchGameAt = async (offset, excludeIds) => {
  const excludeClause = excludeIds.length ? ` & id != (${excludeIds.join(",")})` : "";
  const [game] = await igdb(
    "games",
    `fields name,cover.image_id,screenshots.image_id,first_release_date,total_rating,total_rating_count,
      genres.name,release_dates.date,release_dates.platform.name,
      involved_companies.company.name,involved_companies.developer,alternative_names.name,similar_games.name,franchise.name,franchises.name;
    where screenshots != null & cover != null & total_rating != null & first_release_date != null & game_type = 0${excludeClause};
    sort total_rating_count desc;
    limit 1;
    offset ${offset};`
  );
  return game;
};

/**
 * Returns a random game from the top TOP_N on IGDB (by total rating count)
 * that has at least MIN_SCREENSHOTS screenshots and is not stored in the DB yet.
 */
export async function fetchRandomGame() {
  // Games already in the DB are left out of the query, so the top N is taken from the rest
  const excludeIds = readStoredIds();

  // Pick a random offset and fetch that game; if it has too few screenshots, try another.
  // Offsets already tried are skipped, so this ends after at most TOP_N requests.
  const tried = new Set();
  let game;
  while (tried.size < TOP_N) {
    const offset = Math.floor(Math.random() * TOP_N);
    if (tried.has(offset)) continue;
    tried.add(offset);

    const candidate = await fetchGameAt(offset, excludeIds);
    if (candidate?.screenshots?.length >= MIN_SCREENSHOTS) {
      game = candidate;
      break;
    }
  }

  if (!game) throw new Error(`None of the top ${TOP_N} games has ${MIN_SCREENSHOTS}+ screenshots`);

  // Keep only platforms released on the original release date, and only developer companies.
  // Names are deduped, since each one is part of a primary key in the DB
  game.platforms = [...new Set(game.release_dates?.filter((r) => r.date === game.first_release_date).map((r) => r.platform?.name))];
  game.developers = [...new Set(game.involved_companies?.filter((c) => c.developer).map((c) => c.company.name))];
  game.genres = [...new Set(game.genres?.map((g) => g.name))];
  game.alternative_names = [...new Set(game.alternative_names?.map((a) => a.name))];
  game.similar_games = [...new Set(game.similar_games?.map((g) => g.name))];
  // IGDB splits these into the main franchise and the other ones; merge them, main first
  game.franchises = [...new Set([game.franchise, ...(game.franchises ?? [])].filter(Boolean).map((f) => f.name))];
  // Image IDs only. Build a URL as https://images.igdb.com/igdb/image/upload/{size}/{id}.jpg
  game.cover = game.cover?.image_id;
  game.screenshots = game.screenshots?.map((s) => s.image_id);
  delete game.release_dates;
  delete game.involved_companies;
  delete game.franchise;

  return game;
}

// When run directly (node random-game.mjs), print a game; when imported, do nothing
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  console.dir(await fetchRandomGame(), { depth: null });
}

// const url = `https://images.igdb.com/igdb/image/upload/t_1080p/${id}.jpg`;
