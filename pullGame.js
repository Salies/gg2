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

// 1) Random offset within the top N games by IGDB page visits
const offset = Math.floor(Math.random() * TOP_N);

// 2) Fetch only the game at that offset
const [{ id: game_id }] = await igdb(
    "games",
    `fields name,screenshots.url,rating,release_dates.date,release_dates.platform.name,genres.name,involved_companies.company.name, involved_companies.developer, involved_companies.publisher;
    where screenshots != null & game_type=0;
    sort total_rating_count desc;
    limit 1;
    offset ${offset};`
);

// 3) Get its details
const [game] = await igdb(
  "games",
  `fields name,summary,cover.url,first_release_date,total_rating; where id = ${game_id};`
);

console.dir(game, { depth: null });
