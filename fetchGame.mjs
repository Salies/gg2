import { fetchRandomGame } from "./pullGame.mjs";
import { mkdir } from 'node:fs/promises';
import { createWriteStream } from 'node:fs';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

async function ensureGameDirs(gameId) {
  const base = join('data', 'games', String(gameId));
  await Promise.all(
    ['raw', 'processed'].map((sub) => mkdir(join(base, sub), { recursive: true }))
  );
  return base;
}

async function downloadFile(url, dest) {
  const res = await fetch(url);
  if (!res.ok || !res.body) {
    throw new Error(`Download failed: ${res.status} ${res.statusText} (${url})`);
  }
  await pipeline(Readable.fromWeb(res.body), createWriteStream(dest));
}

const game = await fetchRandomGame();
console.log(game);

const gameId = game.id;

const base = await ensureGameDirs(gameId);

// download images
// mkdir games/<game_id>/raw and games/<game_id>/processed

const coverId = game.cover;

// build cover url from IGDB's image id
// const url = `https://images.igdb.com/igdb/image/upload/t_cover_big/${image_id}.jpg`;
const coverUrl = `https://images.igdb.com/igdb/image/upload/t_cover_big/${coverId}.jpg`;

console.log('Download cover art...')
await downloadFile(coverUrl, join(base, 'raw', 'cover.jpg'));

const screenshots = game.screenshots ?? [];

console.log('Downloading screenshots...')
await Promise.all(
  screenshots.map((imageId, i) => {
    const url = `https://images.igdb.com/igdb/image/upload/t_1080p/${imageId}.jpg`;
    return downloadFile(url, join(base, 'raw', `screenshot_${i}.jpg`)); // no need to make it 1-indexed since these are raw
  })
);

// write game data to the db, only after all images downloaded
// so the db never has a game without its images
console.log('Writing game data to db...')
const db = new DatabaseSync('data/games.db');
db.exec('pragma foreign_keys = on;'); // per connection, so it has to be set here too

// insert one row per name into a (igdb_game_id, <column>) table
function insertNames(table, column, names) {
  const stmt = db.prepare(`insert into ${table} (igdb_game_id, ${column}) values (?, ?)`);
  for (const name of names ?? []) stmt.run(gameId, name);
}

db.exec('begin');
try {
  db.prepare(`
    insert into game (
      igdb_id, game_name, game_cover_image_id, game_rating, game_rating_count,
      game_original_release_date, game_raw_screenshot_count
    ) values (?, ?, ?, ?, ?, ?, ?)
  `).run(
    gameId,
    game.name,
    coverId,
    game.total_rating,
    game.total_rating_count,
    new Date(game.first_release_date * 1000).toISOString().slice(0, 10), // unix timestamp -> YYYY-MM-DD (UTC)
    screenshots.length
  );

  insertNames('genre', 'genre_name', game.genres);
  insertNames('platform', 'platform_name', game.platforms);
  insertNames('developer', 'developer_name', game.developers);
  insertNames('alt_name', 'game_alt_name', game.alternative_names);
  insertNames('similar_game', 'similar_game_name', game.similar_games);
  insertNames('franchise', 'franchise_name', game.franchises);

  db.exec('commit');
} catch (err) {
  db.exec('rollback');
  throw err;
} finally {
  db.close();
}
