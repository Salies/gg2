import { fetchRandomGame } from "./pullGame.mjs";
import { mkdir } from 'node:fs/promises';
import { createWriteStream } from 'node:fs';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';
import { join } from 'node:path';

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

console.log('Downloading game cover...')
await Promise.all(
  screenshots.map((imageId, i) => {
    const url = `https://images.igdb.com/igdb/image/upload/t_1080p/${imageId}.jpg`;
    return downloadFile(url, join(base, 'raw', `screenshot_${i}.jpg`)); // no need to make it 1-indexed since these are raw
  })
);

