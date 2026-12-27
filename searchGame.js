process.loadEnvFile();

const { TWITCH_CLIENT_ID, TWITCH_SECRET } = process.env;
const query = process.argv[2] ?? "Witcher 3";

const { access_token } = await fetch(
  `https://id.twitch.tv/oauth2/token?client_id=${TWITCH_CLIENT_ID}&client_secret=${TWITCH_SECRET}&grant_type=client_credentials`,
  { method: "POST" }
).then((r) => r.json());

const games = await fetch("https://api.igdb.com/v4/games", {
  method: "POST",
  headers: { "Client-ID": TWITCH_CLIENT_ID, Authorization: `Bearer ${access_token}` },
  body: `search "${query.replaceAll('"', '\\"')}"; fields name; limit 20; where game_type = 0 & version_parent = null;`,
}).then((r) => r.json());

console.log(Object.fromEntries(games.map((g) => [g.id, g.name])));
