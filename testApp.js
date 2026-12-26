import { fetchRandomGame } from "./pullGame.mjs";

const game = await fetchRandomGame();
console.log(game);
