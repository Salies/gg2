mod data;

use data::{GAMES, Game, LEVELS, SEEDED_GUESSES, Verdict};
use iced::widget::{
    Column, button, column, container, responsive, row, scrollable, stack, text, text_input,
};
use iced::{Border, Center, Color, Element, Fill, Right, Size, Theme, Top, border};

fn main() -> iced::Result {
    iced::application(App::new, App::update, App::view)
        .title("Guess the Game — UI mock")
        .theme(THEME)
        .window_size(Size::new(1100.0, 720.0))
        .centered()
        .run()
}

const THEME: Theme = Theme::TokyoNight;

struct Round {
    number: usize,
    guesses: Vec<String>,
}

impl Round {
    fn new(number: usize) -> Self {
        Self {
            number,
            guesses: Vec::new(),
        }
    }

    /// Round N plays GAMES[N - 1], looping once every game has been played.
    fn game(&self) -> &'static Game {
        &GAMES[(self.number - 1) % GAMES.len()]
    }

    fn verdicts(&self) -> impl Iterator<Item = Verdict> + '_ {
        self.guesses.iter().map(|guess| self.game().judge(guess))
    }

    fn won(&self) -> bool {
        self.verdicts().last() == Some(Verdict::Correct)
    }

    fn finished(&self) -> bool {
        self.won() || self.guesses.len() >= LEVELS
    }

    /// Every guess except the winning one, with its verdict (wrong or right franchise).
    fn misses(&self) -> impl Iterator<Item = (&String, Verdict)> {
        self.guesses
            .iter()
            .zip(self.verdicts())
            .filter(|(_, verdict)| *verdict != Verdict::Correct)
    }

    /// Highest level that can be viewed.
    fn unlocked(&self) -> usize {
        if self.finished() {
            LEVELS
        } else {
            self.guesses.len() + 1
        }
    }

    /// The level being played, or the one the round ended on.
    fn current_level(&self) -> usize {
        if self.finished() {
            self.guesses.len()
        } else {
            self.guesses.len() + 1
        }
    }

    fn level_status(&self, level: usize) -> LevelStatus {
        match self.guesses.get(level - 1) {
            Some(guess) => match self.game().judge(guess) {
                Verdict::Correct => LevelStatus::Correct,
                Verdict::Franchise => LevelStatus::Franchise,
                Verdict::Wrong => LevelStatus::Wrong,
            },
            None if level <= self.unlocked() => LevelStatus::Open,
            None => LevelStatus::Locked,
        }
    }

    /// The result after "Game N - ": one emoji per miss (▪️ wrong, 🟡 right franchise),
    /// then ✅ (won), ✨ (won first try) or ❌ (lost). Empty for a new round.
    fn marks(&self) -> Vec<&'static str> {
        let mut marks: Vec<_> = self
            .misses()
            .map(|(_, verdict)| match verdict {
                Verdict::Franchise => "🟡",
                _ => "▪️",
            })
            .collect();
        if self.won() {
            marks.push(if self.guesses.len() == 1 {
                "✨"
            } else {
                "✅"
            });
        } else if self.finished() {
            marks.push("❌");
        }
        marks
    }

    /// Sidebar entry, e.g. "Game 1 - 🟡 🟡 ▪️ ✅", "Game 2 - ✨", "Game 5".
    fn label(&self) -> String {
        let marks = self.marks();
        if marks.is_empty() {
            format!("Game {}", self.number)
        } else {
            format!("Game {} - {}", self.number, marks.join(" "))
        }
    }
}

#[derive(Clone, Copy)]
enum LevelStatus {
    Correct,
    Franchise,
    Wrong,
    Open,
    Locked,
}

struct App {
    rounds: Vec<Round>,
    selected: usize,
    level: usize,
    input: String,
}

#[derive(Debug, Clone)]
enum Message {
    SelectRound(usize),
    ViewLevel(usize),
    InputChanged(String),
    Submit,
    NewGame,
}

impl App {
    fn new() -> Self {
        let mut rounds: Vec<Round> = SEEDED_GUESSES
            .iter()
            .enumerate()
            .map(|(i, guesses)| {
                let mut round = Round::new(i + 1);
                round.guesses = guesses.iter().map(|g| g.to_string()).collect();
                round
            })
            .collect();
        rounds.push(Round::new(rounds.len() + 1));

        Self {
            selected: rounds.len() - 1,
            level: 1,
            rounds,
            input: String::new(),
        }
    }

    fn round(&self) -> &Round {
        &self.rounds[self.selected]
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::SelectRound(i) => {
                self.selected = i;
                self.level = self.round().current_level();
            }
            Message::ViewLevel(level) => {
                if (1..=self.round().unlocked()).contains(&level) {
                    self.level = level;
                }
            }
            Message::InputChanged(input) => self.input = input,
            Message::Submit => {
                let guess = self.input.trim().to_string();
                let round = &mut self.rounds[self.selected];
                if guess.is_empty() || round.finished() {
                    return;
                }
                round.guesses.push(guess);
                self.level = round.current_level();
                self.input.clear();
            }
            Message::NewGame => {
                let last = self.rounds.last().unwrap();
                if last.finished() {
                    self.rounds.push(Round::new(last.number + 1));
                    self.selected = self.rounds.len() - 1;
                    self.level = 1;
                    self.input.clear();
                }
            }
        }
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
                .style(if i == self.selected {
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

        let can_start = self.rounds.last().is_some_and(Round::finished);
        let new_game = button(text("New game").size(15).width(Fill).center())
            .width(Fill)
            .padding(6)
            .on_press_maybe(can_start.then_some(Message::NewGame));

        column![list, new_game].spacing(8).width(200).into()
    }

    fn main_panel(&self, size: Size) -> Element<'_, Message> {
        // Keep the screenshot at 16:9, leaving room for the controls below it
        // (tabs, input row, and a few lines of wrong guesses).
        const CONTROLS_HEIGHT: f32 = 215.0;
        let height = (size.width * 9.0 / 16.0)
            .min(size.height - CONTROLS_HEIGHT)
            .max(90.0);
        let width = height * 16.0 / 9.0;

        let round = self.round();
        let mut panel = column![self.screenshot(width, height), self.level_tabs()]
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
                    text(round.game().name).size(18).style(text::success)
                ]
                .spacing(6),
            );
            panel = panel.push(self.wrong_guess_list(width));
        } else {
            let input = text_input("Type your guess…", &self.input)
                .on_input(Message::InputChanged)
                .on_submit(Message::Submit)
                .padding(8)
                .size(16)
                .width(Fill);
            let can_submit = !self.input.trim().is_empty();
            // Arrow button joined to the right end of the input
            let submit = button(text("➜").size(18).center().width(Fill).height(Fill))
                .width(44)
                .height(37) // matches the input: 16px text * 1.3 line height + 2 * 8px padding
                .padding(0)
                .style(|theme, status| button::Style {
                    border: Border::default().rounded(border::right(2)),
                    ..button::primary(theme, status)
                })
                .on_press_maybe(can_submit.then_some(Message::Submit));
            panel = panel
                .push(row![input, submit].width(width))
                .push(self.wrong_guess_list(width));
        }

        panel.height(Fill).into()
    }

    fn screenshot(&self, width: f32, height: f32) -> Element<'_, Message> {
        let placeholder = container(
            column![
                text(format!("Screenshot {} of {LEVELS}", self.level)).size(28),
                text(format!(
                    "placeholder for processed/screenshot_{}.jpg (1920×1080)",
                    self.level
                ))
                .size(14)
                .style(text::secondary),
            ]
            .spacing(6)
            .align_x(Center),
        )
        .center(Fill)
        .style(|theme: &Theme| {
            container::Style::default().background(theme.extended_palette().background.weak.color)
        });

        let mut layers = stack![placeholder].width(width).height(height);

        if let Some(tip) = self.round().game().tip(self.level) {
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

    fn level_tabs(&self) -> Element<'_, Message> {
        let round = self.round();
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
            let status = round.level_status(level);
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

    /// Takes the height left under the controls and scrolls when the guesses don't fit.
    fn wrong_guess_list(&self, width: f32) -> Element<'_, Message> {
        let round = self.round();
        let list = Column::with_children(round.misses().map(|(guess, verdict)| {
            match (verdict, &round.game().franchise) {
                (Verdict::Franchise, Some(franchise)) => {
                    text(format!("! {guess} (Franchise: {})", franchise.name))
                        .size(14)
                        .style(text::warning)
                }
                _ => text(format!("✗ {guess}")).size(14).style(text::danger),
            }
            .into()
        }))
        .spacing(2)
        .width(Fill)
        .align_x(Center);

        scrollable(list).width(width).height(Fill).into()
    }
}

/// Selected sidebar entry: a faint tint with a cyan outline instead of a solid fill,
/// so coloured marks like the yellow "!" stay readable.
fn selected_entry(theme: &Theme, status: button::Status) -> button::Style {
    let palette = theme.palette();
    button::Style {
        background: Some(palette.primary.scale_alpha(0.15).into()),
        text_color: palette.text,
        border: Border::default().rounded(2).width(1).color(palette.primary),
        ..button::text(theme, status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guess(app: &mut App, g: &str) {
        app.update(Message::InputChanged(g.into()));
        app.update(Message::Submit);
    }

    #[test]
    fn seeded_history_matches_mock() {
        let app = App::new();
        let labels: Vec<_> = app.rounds.iter().map(Round::label).collect();
        assert_eq!(
            labels,
            [
                "Game 1 - 🟡 🟡 ▪️ ✅",
                "Game 2 - ✨",
                "Game 3 - ▪️ ▪️ ▪️ ▪️ ▪️ ▪️ ❌",
                "Game 4 - ▪️ ✅",
                "Game 5"
            ]
        );
        assert_eq!(app.selected, 4);
        assert_eq!(app.level, 1);
    }

    #[test]
    fn wrong_guess_unlocks_next_level_and_right_guess_wins() {
        let mut app = App::new(); // round 5 = Portal 2
        guess(&mut app, "   "); // empty: ignored
        assert!(app.round().guesses.is_empty());
        guess(&mut app, "Half-Life 2");
        assert_eq!((app.level, app.round().unlocked()), (2, 2));
        app.update(Message::ViewLevel(3)); // locked
        assert_eq!(app.level, 2);
        app.update(Message::NewGame); // disabled while in progress
        assert_eq!(app.rounds.len(), 5);
        guess(&mut app, "  portal ii ");
        assert!(app.round().won());
        assert_eq!(app.level, 2);
        assert_eq!(app.round().label(), "Game 5 - ▪️ ✅");
        app.update(Message::ViewLevel(6)); // all open once finished
        assert_eq!(app.level, 6);
    }

    #[test]
    fn six_wrong_guesses_lose_and_new_game_loops() {
        let mut app = App::new();
        for i in 0..7 {
            guess(&mut app, &format!("nope {i}")); // 7th is ignored
        }
        assert!(app.round().finished() && !app.round().won());
        assert_eq!(app.round().guesses.len(), 6);
        app.update(Message::NewGame);
        assert_eq!(
            (app.round().number, app.round().game().name),
            (6, "Half-Life 2")
        );
        guess(&mut app, "hl2");
        app.update(Message::NewGame);
        assert_eq!(app.round().game().name, GAMES[0].name); // looped
    }

    #[test]
    fn franchise_guess_is_a_yellow_miss() {
        let mut app = App::new(); // round 5 = Portal 2
        guess(&mut app, " portal ");
        guess(&mut app, "Half-Life 2");
        assert_eq!(app.level, 3); // still uses up the level
        assert!(matches!(
            app.round().level_status(1),
            LevelStatus::Franchise
        ));
        assert!(matches!(app.round().level_status(2), LevelStatus::Wrong));
        guess(&mut app, "Portal 2");
        assert_eq!(app.round().label(), "Game 5 - 🟡 ▪️ ✅");
        assert_eq!(GAMES[1].judge("Hollow Knight"), Verdict::Wrong); // Celeste: no franchise
    }

    #[test]
    fn tips_in_order() {
        let g = &GAMES[0];
        let tips: Vec<_> = (1..=6).map(|l| g.tip(l)).collect();
        assert_eq!(tips[0], None);
        assert_eq!(tips[1].as_deref(), Some("IGDB User Score: 92"));
        assert_eq!(tips[2].as_deref(), Some("Platforms: Nintendo 64"));
        assert_eq!(tips[3].as_deref(), Some("Genres: Adventure, Puzzle"));
        assert_eq!(tips[4].as_deref(), Some("Original Release: 1998"));
        assert_eq!(
            tips[5].as_deref(),
            Some("Developer: Nintendo Entertainment Analysis & Development")
        );
    }
}
