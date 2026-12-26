process.loadEnvFile();

const TWITCH_CLIENT_ID = process.env.TWITCH_CLIENT_ID;
const TWITCH_SECRET = process.env.TWITCH_SECRET;
const TOP_N = 100;

const { access_token } = await fetch(
  `https://id.twitch.tv/oauth2/token?client_id=${TWITCH_CLIENT_ID}&client_secret=${TWITCH_SECRET}&grant_type=client_credentials`,
  { method: "POST" }
).then((r) => r.json());

const igdb = (endpoint, body) =>
  fetch(`https://api.igdb.com/v4/${endpoint}`, {
    method: "POST",
    headers: { "Client-ID": TWITCH_CLIENT_ID, Authorization: `Bearer ${access_token}` },
    body,
  }).then((r) => r.json());

// IGDB returns protocol-relative URLs with a size segment ("//images.igdb.com/.../t_thumb/xyz.jpg").
// Make them absolute and force the requested size, whatever size segment came back.
const imageUrl = (url, size) => url && `https:${url.replace(/\/t_[a-z0-9_]+\//, `/${size}/`)}`;

// Random offset within the top N games by total rating count
const offset = Math.floor(Math.random() * TOP_N);

// Fetch the game at that offset with every field we need, in one request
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

if (!game) throw new Error(`No game found at offset ${offset}`);

// Keep only platforms released on the original release date, and only developer companies
game.platforms = [...new Set(game.release_dates?.filter((r) => r.date === game.first_release_date).map((r) => r.platform?.name))];
game.developers = game.involved_companies?.filter((c) => c.developer).map((c) => c.company.name);
game.genres = game.genres?.map((g) => g.name);
game.cover = imageUrl(game.cover?.url, "t_cover_big");
game.screenshots = game.screenshots?.map((s) => imageUrl(s.url, "t_1080p"));
delete game.release_dates;
delete game.involved_companies;

console.dir(game, { depth: null });
