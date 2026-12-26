import { fetchRandomGame } from "./random-game.mjs";

const game = await fetchRandomGame();
console.log(game.name, game.screenshots);
