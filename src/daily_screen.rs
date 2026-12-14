use crate::{
    assessment::{self, Assessment},
    market_hours::{DAILY_SCREEN_END_TIME, DAILY_SCREEN_START_TIME, eastern_time},
    screen::{self, Mover},
    web::Failure,
};
use async_openai::{Client as OpenAIClient, config::OpenAIConfig};
use ibapi::Client;
use jiff::{Timestamp, ZonedDateTime, civil::Weekday};
use log::{info, warn};
use std::error::Error;
use tokio::{
    sync::watch,
    time::{self, Duration},
};

// The bot checks this often whether a screen is due, so this is also the delay between attempts.
const CHECK_INTERVAL: Duration = Duration::from_mins(5);

// This is what the status page can see of the daily screens. It lives for the whole process, so it
// survives reconnects but not restarts.
#[derive(Clone, Default)]
pub struct DailyScreen {
    // The most recent screen in which every mover was assessed, if any
    pub last_success: Option<ScreenResult>,

    // The most recent error that made an attempt fail, if any has, kept after later successes like
    // the connection history's last error
    pub last_error: Option<Failure>,

    // When the screen in progress started, if one is
    pub in_progress_since: Option<ZonedDateTime>,
}

// This guard marks a screen as in progress until the guard is dropped. A cancelled attempt drops it
// too, as when its connection ends, so the mark never outlives the attempt.
struct InProgress<'a>(&'a watch::Sender<DailyScreen>);

// Mark a screen as in progress from now on.
impl<'a> InProgress<'a> {
    fn start(daily_screen: &'a watch::Sender<DailyScreen>) -> Self {
        daily_screen.send_modify(|daily_screen| {
            daily_screen.in_progress_since = Some(ZonedDateTime::now());
        });
        Self(daily_screen)
    }
}

// Clear the mark once the screen is over, however it ended.
impl Drop for InProgress<'_> {
    fn drop(&mut self) {
        self.0
            .send_modify(|daily_screen| daily_screen.in_progress_since = None);
    }
}

// This screen found the biggest movers and assessed every one of them.
#[derive(Clone)]
pub struct ScreenResult {
    // When the screen finished
    pub at: ZonedDateTime,

    // The stocks that rose the most, starting with the biggest move
    pub gainers: Vec<AssessedMover>,

    // The stocks that fell the most, starting with the biggest move
    pub losers: Vec<AssessedMover>,
}

// This mover was found by the screen and assessed.
#[derive(Clone)]
pub struct AssessedMover {
    // The stock and its market data
    pub mover: Mover,

    // The model's judgment of its move
    pub assessment: Assessment,
}

// Screen the market once each trading day, retrying until a screen succeeds, and record each
// result for the status page. It only returns if the connection ends, so a failure never disturbs
// trading on the same connection.
pub async fn run(
    client: &Client,
    openai: &OpenAIClient<OpenAIConfig>,
    args: &screen::Args,
    daily_screen: &watch::Sender<DailyScreen>,
) -> Result<(), Box<dyn Error>> {
    loop {
        // Find out when the last screen succeeded, if one has.
        let last_success = daily_screen
            .borrow()
            .last_success
            .as_ref()
            .map(|result| result.at.timestamp());
        let now = Timestamp::now();

        // Screen the market if it's due, marking it as in progress until it's over, and record the
        // result or why it failed.
        if screen_due(now, last_success) {
            info!("Running the daily screen.");
            let _in_progress = InProgress::start(daily_screen);
            match attempt(client, openai, args).await {
                Ok(result) => {
                    info!("The daily screen succeeded.");
                    daily_screen.send_modify(|daily_screen| {
                        daily_screen.last_success = Some(result);
                    });
                }
                Err(reason) => {
                    warn!(
                        "The daily screen failed. Retrying in {} minutes if it's still due. \
                         Details: {reason}",
                        CHECK_INTERVAL.as_secs() / 60,
                    );
                    daily_screen.send_modify(|daily_screen| {
                        daily_screen.last_error = Some(Failure {
                            at: ZonedDateTime::now(),
                            reason,
                        });
                    });
                }
            }
        }

        // Wait until it's time to check again.
        time::sleep(CHECK_INTERVAL).await;
    }
}

// Say whether a screen should start: right away if none has succeeded since the bot started, so
// there are results to look at, and otherwise on a weekday within the screening window, if none has
// succeeded since the window opened that day. So a screen at startup earlier that day doesn't take
// the place of the day's screen in the window.
fn screen_due(now: Timestamp, last_success: Option<Timestamp>) -> bool {
    let Some(last_success) = last_success else {
        return true;
    };
    let now = eastern_time(now);

    !matches!(now.weekday(), Weekday::Saturday | Weekday::Sunday)
        && now.time() >= DAILY_SCREEN_START_TIME
        && now.time() < DAILY_SCREEN_END_TIME
        && eastern_time(last_success) < now.date().to_datetime(DAILY_SCREEN_START_TIME)
}

// Screen the market and assess every mover. A screen only succeeds if every assessment does, so
// any failure is reported, naming each stock whose assessment failed.
async fn attempt(
    client: &Client,
    openai: &OpenAIClient<OpenAIConfig>,
    args: &screen::Args,
) -> Result<ScreenResult, String> {
    // Find the movers.
    let screen = screen::screen(client, args)
        .await
        .map_err(|error| format!("The screen failed: {error}"))?;

    // Assess both lists at once.
    let (gainers, losers) = tokio::join!(
        assess_movers(openai, &args.assessment, screen.gainers),
        assess_movers(openai, &args.assessment, screen.losers),
    );

    // Succeed only if every assessment did.
    match (gainers, losers) {
        (Ok(gainers), Ok(losers)) => Ok(ScreenResult {
            at: ZonedDateTime::now(),
            gainers,
            losers,
        }),
        (gainers, losers) => {
            let failures = [gainers.err(), losers.err()]
                .into_iter()
                .flatten()
                .flatten()
                .collect::<Vec<_>>();
            Err(format!("Assessments failed: {}", failures.join("; ")))
        }
    }
}

// Assess every mover in a list at once, or say which assessments failed and why.
async fn assess_movers(
    openai: &OpenAIClient<OpenAIConfig>,
    args: &assessment::Args,
    movers: Vec<Mover>,
) -> Result<Vec<AssessedMover>, Vec<String>> {
    let assessments = assessment::assess_all(openai, args, &movers).await;

    // Pair each mover with its assessment, collecting the failures.
    let mut assessed = Vec::new();
    let mut failures = Vec::new();
    for (mover, assessment) in movers.into_iter().zip(assessments) {
        match assessment {
            Ok(assessment) => assessed.push(AssessedMover { mover, assessment }),
            Err(error) => failures.push(format!("{}: {error}", mover.contract.symbol)),
        }
    }

    if failures.is_empty() {
        Ok(assessed)
    } else {
        Err(failures)
    }
}

#[cfg(test)]
mod tests {
    use super::{DailyScreen, InProgress, screen_due};
    use jiff::Timestamp;
    use tokio::sync::watch;

    // Convert seconds since the Unix epoch to a moment.
    fn at(second: i64) -> Timestamp {
        Timestamp::from_second(second).unwrap()
    }

    // This success came on Friday, 2026-08-07, at 10:45 ET, so a screen is due in the next window.
    fn friday() -> Timestamp {
        at(1_786_113_900_i64)
    }

    #[test]
    fn due_at_startup() {
        // Screen right away without a success since the bot started, even outside the window on
        // a weekend, at 10:45 ET on Saturday, 2026-08-08.
        assert!(screen_due(at(1_786_200_300_i64), None));
    }

    #[test]
    fn due_within_the_window_on_weekdays() {
        // Include 10:30 ET and exclude 11:00 ET on Monday, 2026-08-10, in daylight saving time.
        assert!(!screen_due(at(1_786_372_199_i64), Some(friday())));
        assert!(screen_due(at(1_786_372_200_i64), Some(friday())));
        assert!(screen_due(at(1_786_373_999_i64), Some(friday())));
        assert!(!screen_due(at(1_786_374_000_i64), Some(friday())));
    }

    #[test]
    fn due_in_standard_time() {
        // Include 10:30 ET, which is 15:30 UTC, on Monday, 2026-01-12, in standard time.
        let previous_week = Some(at(1_767_627_000_i64));
        assert!(!screen_due(at(1_768_231_799_i64), previous_week));
        assert!(screen_due(at(1_768_231_800_i64), previous_week));
    }

    #[test]
    fn not_due_on_weekends() {
        // Exclude 10:45 ET on Saturday, 2026-08-08, and Sunday, 2026-08-09.
        assert!(!screen_due(at(1_786_200_300_i64), Some(friday())));
        assert!(!screen_due(at(1_786_286_700_i64), Some(friday())));
    }

    #[test]
    fn not_due_after_a_success_in_the_window() {
        // Exclude 10:45 ET on Monday, 2026-08-10, after a success at 10:35 ET, but not after a
        // success at startup at 9:00 ET, before the window opened.
        let now = at(1_786_373_100_i64);
        assert!(!screen_due(now, Some(at(1_786_372_500_i64))));
        assert!(screen_due(now, Some(at(1_786_366_800_i64))));
    }

    #[test]
    fn mark_a_screen_in_progress_until_it_ends() {
        // Confirm the mark is set while the guard lives, and cleared once it's dropped, as when an
        // attempt finishes or is cancelled.
        let (daily_screen, _receiver) = watch::channel(DailyScreen::default());
        let in_progress = InProgress::start(&daily_screen);
        assert!(daily_screen.borrow().in_progress_since.is_some());
        drop(in_progress);
        assert!(daily_screen.borrow().in_progress_since.is_none());
    }
}
