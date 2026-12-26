pragma foreign_keys = on;

create table if not exists game (
    igdb_id integer primary key,
    game_name text not null,
    current_screenshot_number integer not null default 1
    check (current_screenshot_number between 1 and 6)
);

create table if not exists screenshot (
    igdb_screenshot_id integer primary key,
    igdb_image_id text not null,
    igdb_game_id integer not null references game(igdb_id) on delete cascade,
    screenshot_order integer not null check (screenshot_order between 1 and 6),
    unique (igdb_game_id, screenshot_order)
);
