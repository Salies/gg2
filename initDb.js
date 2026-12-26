import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";

const db = new DatabaseSync("data/games.db");
db.exec(readFileSync("create.sql", "utf8"));
db.close();
