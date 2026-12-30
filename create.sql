pragma foreign_keys = on;

create table if not exists game (
    igdb_id integer primary key,
    game_number integer not null unique, -- "Game N" in the sidebar, in creation order
    game_name text not null,
    game_cover_image_id text not null,
    game_rating real not null,
    game_rating_count integer not null,
    game_original_release_date text not null, -- YYYY-MM-DD
    game_raw_screenshot_count integer not null,
    current_screenshot_number integer not null default 1
    check (current_screenshot_number between 1 and 6)
);

-- technically this is "bad design" because we's store the id's and then strings
-- for each id but this is so much simples I just don't gaf

create table if not exists genre (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    genre_name text not null,
    primary key (igdb_game_id, genre_name)
);

create table if not exists platform (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    platform_name text not null,
    primary key (igdb_game_id, platform_name)
);

create table if not exists developer (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    developer_name text not null,
    primary key (igdb_game_id, developer_name)
);

create table if not exists alt_name (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    game_alt_name text not null,
    primary key (igdb_game_id, game_alt_name)
);

create table if not exists similar_game (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    similar_game_name text not null,
    primary key (igdb_game_id, similar_game_name)
);

create table if not exists franchise (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    franchise_name text not null,
    primary key (igdb_game_id, franchise_name)
);

-- one row per guess, in order; the picked game is an IGDB search result
create table if not exists guess (
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    guess_number integer not null check (guess_number between 1 and 6),
    guessed_igdb_id integer not null,
    guessed_name text not null,
    verdict text not null check (verdict in ('correct', 'franchise', 'wrong')),
    shared_franchise_name text, -- the franchise it shares with the answer, for 'franchise' guesses
    primary key (igdb_game_id, guess_number)
);

-- games thrown away because none of their screenshots were usable, so they're never picked again
create table if not exists rejected_game (
    igdb_id integer primary key,
    rejected_reason text not null
);
