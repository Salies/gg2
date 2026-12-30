//! The window: past rounds on the left, the current screenshot, level tabs and guess picker on the right.

use std::sync::Arc;
use std::time::Duration;

use futures::SinkExt;
use iced::widget::{
    Column, button, column, container, image, responsive, row, scrollable, stack, text, text_input,
};
use iced::{
    Border, Center, Color, Element, Fill, Right, Size, Subscription, Task, Theme, Top, border,
    keyboard,
};

use crate::create::{self, Progress};
use crate::db::Db;
use crate::igdb::{Igdb, SearchResult};
use crate::round::{LEVELS, Round, Verdict};
use crate::{DB_PATH, GAMES_DIR};

const THEME: Theme = Theme::TokyoNight;
const SEARCH_DELAY: Duration = Duration::from_millis(300);

pub fn run() -> iced::Result {
    iced::application(App::new, App::update, App::view)
        .title("Game Guesser Infinite")
        .theme(THEME)
        .subscription(App::subscription)
        .window_size(Size::new(1100.0, 720.0))
        .centered()
        .run()
}

struct App {
    db: Option<Arc<Db>>,
    igdb: Option<Arc<Igdb>>,
    rounds: Vec<Round>,
    /// The round shown; None while the next game is being created (or if there's none).
    selected: Option<usize>,
    level: usize,
    query: String,
    /// Bumped on every keystroke, so only the latest search is run and shown.
    search_seq: u64,
    results: Vec<SearchResult>,
    highlight: usize,
    search_error: Option<String>,
    /// The current step while a new game is being created.
    creating: Option<String>,
    error: Option<String>,
}

#[derive(Debug, Clone)]
enum Message {
    SelectRound(usize),
    ViewLevel(usize),
    QueryChanged(String),
    Search(u64),
    SearchDone(u64, Result<Vec<SearchResult>, String>),
    MoveHighlight(isize),
    Submit,
    Pick(usize),
    NewGame,
    Creation(CreationEvent),
}

#[derive(Debug, Clone)]
enum CreationEvent {
    Progress(Progress),
    Done(Result<Round, String>),
}

#[derive(Clone, Copy)]
enum LevelStatus {
    Correct,
    Franchise,
    Wrong,
    Open,
    Locked,
}

fn level_status(round: &Round, level: usize) -> LevelStatus {
    match round.guesses.get(level - 1) {
        Some(guess) => match guess.verdict {
            Verdict::Correct => LevelStatus::Correct,
            Verdict::Franchise => LevelStatus::Franchise,
            Verdict::Wrong => LevelStatus::Wrong,
        },
        None if level <= round.unlocked() => LevelStatus::Open,
        None => LevelStatus::Locked,
    }
}

impl App {
    fn new() -> (Self, Task<Message>) {
        let mut errors = Vec::new();
        let db = Db::open(&DB_PATH)
            .map(Arc::new)
            .map_err(|e| errors.push(format!("{e:#}")))
            .ok();
        let rounds = db
            .as_ref()
            .map_or(Ok(Vec::new()), |db| db.load_rounds())
            .unwrap_or_else(|e| {
                errors.push(format!("{e:#}"));
                Vec::new()
            });
        let igdb = Igdb::from_env()
            .map(Arc::new)
            .map_err(|e| errors.push(format!("{e:#}")))
            .ok();

        let mut app = Self {
            db,
            igdb,
            selected: rounds.iter().rposition(|r| !r.finished()),
            level: 1,
            rounds,
            query: String::new(),
            search_seq: 0,
            results: Vec::new(),
            highlight: 0,
            search_error: None,
            creating: None,
            error: (!errors.is_empty()).then(|| errors.join("\n")),
        };
        // if no round is in progress, start creating the next game right away
        let task = match app.selected {
            Some(i) => {
                app.level = app.rounds[i].current_level();
                Task::none()
            }
            None => app.start_creation(),
        };
        (app, task)
    }

    fn round(&self) -> Option<&Round> {
        self.selected.map(|i| &self.rounds[i])
    }

    fn can_start_game(&self) -> bool {
        self.creating.is_none()
            && self.db.is_some()
            && self.igdb.is_some()
            && self.rounds.last().is_none_or(Round::finished)
    }

    fn start_creation(&mut self) -> Task<Message> {
        if !self.can_start_game() {
            return Task::none();
        }
        let (Some(igdb), Some(db)) = (self.igdb.clone(), self.db.clone()) else {
            return Task::none();
        };
        self.creating = Some(Progress::PickingGame.to_string());
        self.selected = None;
        self.error = None;
        self.clear_search();
        Task::run(
            iced::stream::channel(
                32,
                async move |mut tx: futures::channel::mpsc::Sender<CreationEvent>| {
                    let result = create::create_game(&igdb, &db, &GAMES_DIR, |progress| {
                        let _ = tx.try_send(CreationEvent::Progress(progress));
                    })
                    .await;
                    let _ = tx
                        .send(CreationEvent::Done(result.map_err(|e| format!("{e:#}"))))
                        .await;
                },
            ),
            Message::Creation,
        )
    }

    fn clear_search(&mut self) {
        self.query.clear();
        self.search_seq += 1; // drops searches still in flight
        self.results.clear();
        self.highlight = 0;
        self.search_error = None;
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::SelectRound(i) => {
                self.selected = Some(i);
                self.level = self.rounds[i].current_level();
                self.clear_search();
            }
            Message::ViewLevel(level) => {
                if self
                    .round()
                    .is_some_and(|r| (1..=r.unlocked()).contains(&level))
                {
                    self.level = level;
                }
            }
            Message::QueryChanged(query) => {
                self.query = query;
                self.search_seq += 1;
                self.search_error = None;
                if self.query.trim().is_empty() {
                    self.results.clear();
                    return Task::none();
                }
                // search once typing pauses
                let seq = self.search_seq;
                return Task::perform(tokio::time::sleep(SEARCH_DELAY), move |()| {
                    Message::Search(seq)
                });
            }
            Message::Search(seq) => {
                let Some(igdb) = self.igdb.clone().filter(|_| seq == self.search_seq) else {
                    return Task::none();
                };
                let query = self.query.trim().to_owned();
                return Task::perform(
                    async move { igdb.search(&query).await.map_err(|e| format!("{e:#}")) },
                    move |result| Message::SearchDone(seq, result),
                );
            }
            Message::SearchDone(seq, result) => {
                if seq == self.search_seq {
                    match result {
                        Ok(results) => self.results = results,
                        Err(e) => self.search_error = Some(e),
                    }
                    self.highlight = 0;
                }
            }
            Message::MoveHighlight(step) => {
                if !self.results.is_empty() {
                    self.highlight = self
                        .highlight
                        .saturating_add_signed(step)
                        .min(self.results.len() - 1);
                }
            }
            Message::Submit => {
                if !self.results.is_empty() {
                    return self.update(Message::Pick(self.highlight));
                }
            }
            Message::Pick(i) => self.pick(i),
            Message::NewGame => return self.start_creation(),
            Message::Creation(CreationEvent::Progress(progress)) => {
                self.creating = Some(progress.to_string())
            }
            Message::Creation(CreationEvent::Done(result)) => {
                self.creating = None;
                match result {
                    Ok(round) => {
                        self.rounds.push(round);
                        self.selected = Some(self.rounds.len() - 1);
                        self.level = 1;
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }
        Task::none()
    }

    /// Submits search result `i` as the next guess of the selected round.
    fn pick(&mut self, i: usize) {
        let (Some(selected), Some(db), Some(pick)) =
            (self.selected, self.db.as_ref(), self.results.get(i))
        else {
            return;
        };
        let round = &mut self.rounds[selected];
        if round.finished() {
            return;
        }
        let guess = round.judge(pick);
        round.guesses.push(guess.clone());
        if let Err(e) = db.insert_guess(round, &guess) {
            round.guesses.pop();
            self.error = Some(format!("{e:#}"));
            return;
        }
        self.level = round.current_level();
        self.clear_search();
    }

    fn subscription(&self) -> Subscription<Message> {
        if self.results.is_empty() {
            return Subscription::none();
        }
        keyboard::listen().filter_map(|event| match event {
            keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(named),
                ..
            } => match named {
                keyboard::key::Named::ArrowDown => Some(Message::MoveHighlight(1)),
                keyboard::key::Named::ArrowUp => Some(Message::MoveHighlight(-1)),
                _ => None,
            },
            _ => None,
        })
    }

    fn view(&self) -> Element<'_, Message> {
        row![self.sidebar(), responsive(|size| self.main_panel(size))]
            .spacing(8)
            .padding(8)
            .into()
    }

    fn sidebar(&self) -> Element<'_, Message> {
        let entries = self.rounds.iter().enumerate().map(|(i, round)| {
            button(text(round.label()).size(15))
                .width(Fill)
                .padding([3, 8])
                .style(if Some(i) == self.selected {
                    selected_entry
                } else {
                    button::text
                })
                .on_press(Message::SelectRound(i))
                .into()
        });

        let list = container(scrollable(
            Column::with_children(entries).spacing(2).padding(4),
        ))
        .width(Fill)
        .height(Fill)
        .style(container::bordered_box);

        let new_game = button(text("New game").size(15).width(Fill).center())
            .width(Fill)
            .padding(6)
            .on_press_maybe(self.can_start_game().then_some(Message::NewGame));

        column![list, new_game].spacing(8).width(200).into()
    }

    fn main_panel(&self, size: Size) -> Element<'_, Message> {
        let error = self
            .error
            .as_ref()
            .map(|e| text(e).size(14).style(text::danger));
        let Some(round) = self.round() else {
            let status = self
                .creating
                .as_deref()
                .unwrap_or("Press New game to start");
            return column![text(status).size(20)]
                .push(error)
                .spacing(8)
                .width(Fill)
                .height(Fill)
                .align_x(Center)
                .padding([size.height / 3.0, 0.0])
                .into();
        };

        // Keep the screenshot at 16:9, leaving room for the controls below it
        // (tabs, input row, and a few lines of wrong guesses).
        const CONTROLS_HEIGHT: f32 = 215.0;
        let height = (size.width * 9.0 / 16.0)
            .min(size.height - CONTROLS_HEIGHT)
            .max(90.0);
        let width = height * 16.0 / 9.0;

        let mut panel = column![
            self.screenshot(round, width, height),
            self.level_tabs(round)
        ]
        .push(error)
        .spacing(8)
        .align_x(Center)
        .width(Fill);

        if round.finished() {
            let (result, style): (_, fn(&Theme) -> text::Style) = if round.won() {
                ("Correct!", text::success)
            } else {
                ("Out of guesses", text::danger)
            };
            panel = panel.push(text(result).size(28).style(style)).push(
                row![
                    text("The answer was:").size(18),
                    text(&round.name).size(18).style(text::success)
                ]
                .spacing(6),
            );
            panel = panel.push(self.wrong_guess_list(round, width));
        } else {
            let input = text_input("Type your guess…", &self.query)
                .on_input(Message::QueryChanged)
                .on_submit(Message::Submit)
                .padding(8)
                .size(16)
                .width(Fill);
            // Arrow button joined to the right end of the input
            let submit = button(text("➜").size(18).center().width(Fill).height(Fill))
                .width(44)
                .height(37) // matches the input: 16px text * 1.3 line height + 2 * 8px padding
                .padding(0)
                .style(|theme, status| button::Style {
                    border: Border::default().rounded(border::right(2)),
                    ..button::primary(theme, status)
                })
                .on_press_maybe((!self.results.is_empty()).then_some(Message::Submit));
            // the search results cover the wrong guesses while they're open
            let below: Element<'_, Message> = match self.search_results(width) {
                Some(results) => stack![self.wrong_guess_list(round, width), results].into(),
                None => self.wrong_guess_list(round, width),
            };
            panel = panel.push(row![input, submit].width(width)).push(below);
        }

        panel.height(Fill).into()
    }

    fn screenshot(&self, round: &Round, width: f32, height: f32) -> Element<'_, Message> {
        let path = create::game_dir(&GAMES_DIR, round.igdb_id)
            .join("processed")
            .join(format!("screenshot_{}.jpg", self.level));
        let backdrop = container(image(path).width(Fill).height(Fill)).style(|theme: &Theme| {
            container::Style::default().background(theme.extended_palette().background.weak.color)
        });

        let mut layers = stack![backdrop].width(width).height(height);

        if let Some(tip) = round.tip(self.level) {
            let tip_box = container(text(tip).size(16))
                .padding([4, 10])
                .max_width(width * 0.6)
                .style(|_theme: &Theme| container::Style {
                    text_color: Some(Color::WHITE),
                    background: Some(Color::from_rgba(0.0, 0.0, 0.0, 0.7).into()),
                    border: Border::default().rounded(6),
                    ..container::Style::default()
                });
            layers = layers.push(
                container(tip_box)
                    .padding(8)
                    .width(Fill)
                    .height(Fill)
                    .align_x(Right)
                    .align_y(Top),
            );
        }

        layers.into()
    }

    fn level_tabs(&self, round: &Round) -> Element<'_, Message> {
        let viewable = |level: usize| (1..=round.unlocked()).contains(&level);
        let go_to = |level: usize| viewable(level).then_some(Message::ViewLevel(level));

        let mut tabs = row![
            button(text("<").size(18))
                .style(button::text)
                .on_press_maybe(go_to(self.level.wrapping_sub(1)))
        ]
        .spacing(6)
        .align_y(Center);

        for level in 1..=LEVELS {
            let status = level_status(round, level);
            let viewing = level == self.level;
            let tab = button(text(level).size(18).center().width(Fill))
                .width(38)
                .padding([4, 0])
                .style(move |theme: &Theme, button_status| {
                    let mut style = match status {
                        LevelStatus::Correct => button::success(theme, button_status),
                        LevelStatus::Franchise => button::warning(theme, button_status),
                        LevelStatus::Wrong => button::danger(theme, button_status),
                        LevelStatus::Open | LevelStatus::Locked => {
                            button::secondary(theme, button_status)
                        }
                    };
                    style.border = Border::default().rounded(4);
                    if viewing {
                        style.border = style.border.width(2).color(theme.palette().text);
                    }
                    style
                })
                .on_press_maybe(go_to(level));
            tabs = tabs.push(tab);
        }

        tabs.push(
            button(text(">").size(18))
                .style(button::text)
                .on_press_maybe(go_to(self.level + 1)),
        )
        .into()
    }

    /// The search dropdown under the input, if there's anything to show.
    fn search_results(&self, width: f32) -> Option<Element<'_, Message>> {
        let content: Element<'_, Message> = if let Some(e) = &self.search_error {
            text(e).size(14).style(text::danger).into()
        } else if !self.results.is_empty() {
            Column::with_children(self.results.iter().enumerate().map(|(i, result)| {
                button(text(result.to_string()).size(14))
                    .width(Fill)
                    .padding([3, 8])
                    .style(if i == self.highlight {
                        selected_entry
                    } else {
                        button::text
                    })
                    .on_press(Message::Pick(i))
                    .into()
            }))
            .spacing(2)
            .into()
        } else {
            return None;
        };
        Some(
            container(scrollable(container(content).padding(4)))
                .width(width)
                .style(|theme: &Theme| container::Style {
                    background: Some(theme.extended_palette().background.base.color.into()),
                    ..container::bordered_box(theme)
                })
                .into(),
        )
    }

    /// Takes the height left under the controls and scrolls when the guesses don't fit.
    fn wrong_guess_list(&self, round: &Round, width: f32) -> Element<'_, Message> {
        let list = Column::with_children(round.misses().map(|guess| {
            match (guess.verdict, &guess.shared_franchise) {
                (Verdict::Franchise, Some(franchise)) => {
                    text(format!("! {} (Franchise: {franchise})", guess.name))
                        .size(14)
                        .style(text::warning)
                }
                _ => text(format!("✗ {}", guess.name))
                    .size(14)
                    .style(text::danger),
            }
            .into()
        }))
        .spacing(2)
        .width(Fill)
        .align_x(Center);

        scrollable(list).width(width).height(Fill).into()
    }
}

/// Selected entry: a faint tint with a cyan outline instead of a solid fill,
/// so coloured marks stay readable.
fn selected_entry(theme: &Theme, status: button::Status) -> button::Style {
    let palette = theme.palette();
    button::Style {
        background: Some(palette.primary.scale_alpha(0.15).into()),
        text_color: palette.text,
        border: Border::default().rounded(2).width(1).color(palette.primary),
        ..button::text(theme, status)
    }
}
