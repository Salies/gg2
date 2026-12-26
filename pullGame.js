import { fileURLToPath } from "node:url";

process.loadEnvFile();

const TWITCH_CLIENT_ID = process.env.TWITCH_CLIENT_ID;
const TWITCH_SECRET = process.env.TWITCH_SECRET;
const TOP_N = 100;
const MIN_SCREENSHOTS = 6;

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

// IGDB returns protocol-relative URLs with a size segment ("//images.igdb.com/.../t_thumb/xyz.jpg").
// Make them absolute and force the requested size, whatever size segment came back.
const imageUrl = (url, size) => url && `https:${url.replace(/\/t_[a-z0-9_]+\//, `/${size}/`)}`;

// Fetch the game at a given offset within the top N by total rating count
const fetchGameAt = async (offset) => {
  const [game] = await igdb(
    "games",
    `fields name,cover.url,screenshots.url,first_release_date,total_rating,total_rating_count,
      genres.name,release_dates.date,release_dates.platform.name,
      involved_companies.company.name,involved_companies.developer;
    where screenshots != null & cover != null & game_type = 0;
    sort total_rating_count desc;
    limit 1;
    offset ${offset};`
  );
  return game;
};

/**
 * Returns a random game from the top TOP_N on IGDB (by total rating count)
 * that has at least MIN_SCREENSHOTS screenshots.
 */
export async function fetchRandomGame() {
  // Pick a random offset and fetch that game; if it has too few screenshots, try another.
  // Offsets already tried are skipped, so this ends after at most TOP_N requests.
  const tried = new Set();
  let game;
  while (tried.size < TOP_N) {
    const offset = Math.floor(Math.random() * TOP_N);
    if (tried.has(offset)) continue;
    tried.add(offset);

    const candidate = await fetchGameAt(offset);
    if (candidate?.screenshots?.length >= MIN_SCREENSHOTS) {
      game = candidate;
      break;
    }
  }

  if (!game) throw new Error(`None of the top ${TOP_N} games has ${MIN_SCREENSHOTS}+ screenshots`);

  // Keep only platforms released on the original release date, and only developer companies
  game.platforms = [...new Set(game.release_dates?.filter((r) => r.date === game.first_release_date).map((r) => r.platform?.name))];
  game.developers = game.involved_companies?.filter((c) => c.developer).map((c) => c.company.name);
  game.genres = game.genres?.map((g) => g.name);
  game.cover = imageUrl(game.cover?.url, "t_cover_big");
  game.screenshots = game.screenshots?.map((s) => imageUrl(s.url, "t_1080p"));
  delete game.release_dates;
  delete game.involved_companies;

  return game;
}

// When run directly (node random-game.mjs), print a game; when imported, do nothing
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  console.dir(await fetchRandomGame(), { depth: null });
}
