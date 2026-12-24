use crate::{
    assessment::{self, Assessment},
    market_hours::{
        DAILY_SCREEN_END_TIME, DAILY_SCREEN_START_TIME, eastern_time, todays_sell_start,
    },
    screen::{self, Market, Mover, SkippedMover},
    web::Failure,
};
use async_openai::{Client as OpenAIClient, config::OpenAIConfig};
use ibapi::Client;
use jiff::{
    SignedDuration, Timestamp, ZonedDateTime,
    civil::{DateTime, Weekday},
};
use log::{info, warn};
use tokio::sync::watch;

// A failed screen is retried after this long, if it's still due.
const RETRY_DELAY: SignedDuration = SignedDuration::from_mins(5);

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

// Decide from past screens whether another should start.
impl DailyScreen {
    pub fn due(&self, now: Timestamp) -> bool {
        screen_due(
            now,
            self.last_success
                .as_ref()
                .map(|result| result.at.timestamp()),
            self.last_error
                .as_ref()
                .map(|failure| failure.at.timestamp()),
        )
    }
}

// This screen found the biggest movers and assessed every one of them. It's the bot's plan for the
// day.
#[derive(Clone)]
pub struct ScreenResult {
    // When the screen finished
    pub at: ZonedDateTime,

    // When to start selling that day, in Eastern time
    pub sell_at: ZonedDateTime,

    // The stocks that rose the most, starting with the biggest move
    pub gainers: Vec<AssessedMover>,

    // The stocks that fell the most, starting with the biggest move
    pub losers: Vec<AssessedMover>,

    // The stocks that moved enough to be listed but were skipped
    pub skipped: Vec<SkippedMover>,
}

// This mover was found by the screen and assessed.
#[derive(Clone)]
pub struct AssessedMover {
    // The stock and its market data
    pub mover: Mover,

    // The model's judgment of its move
    pub assessment: Assessment,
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

// Say whether a screen should start: only on a weekday within the screening window, if none has
// succeeded since the window opened that day, and never within the retry delay of a failure.
fn screen_due(
    now: Timestamp,
    last_success: Option<Timestamp>,
    last_failure: Option<Timestamp>,
) -> bool {
    if last_failure.is_some_and(|last_failure| now < last_failure + RETRY_DELAY) {
        return false;
    }
    let now = eastern_time(now);

    !matches!(now.weekday(), Weekday::Saturday | Weekday::Sunday)
        && now.time() >= DAILY_SCREEN_START_TIME
        && now.time() < DAILY_SCREEN_END_TIME
        && last_success.is_none_or(|last_success| {
            eastern_time(last_success) < now.date().to_datetime(DAILY_SCREEN_START_TIME)
        })
}

// Screen the market and assess every mover, marking the screen as in progress until it's over, and
// record the result or why it failed for the status page.
pub async fn attempt(
    client: &Client,
    openai: &OpenAIClient<OpenAIConfig>,
    args: &screen::Args,
    daily_screen: &watch::Sender<DailyScreen>,
) {
    info!("Running the daily screen.");
    let _in_progress = InProgress::start(daily_screen);
    match screen_and_assess(client, openai, args).await {
        Ok(result) => {
            info!("The daily screen succeeded.");
            daily_screen.send_modify(|daily_screen| {
                daily_screen.last_success = Some(result);
            });
        }
        Err(reason) => {
            warn!(
                "The daily screen failed. Retrying in {} minutes if it's still due. Details: \
                 {reason}",
                RETRY_DELAY.as_mins(),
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

// Screen the market and assess every mover. A screen only succeeds if every assessment does, so
// any failure is reported, naming each stock whose assessment failed.
async fn screen_and_assess(
    client: &Client,
    openai: &OpenAIClient<OpenAIConfig>,
    args: &screen::Args,
) -> Result<ScreenResult, String> {
    // Find when to sell today first, since there's nothing to screen if the market is closed.
    let sell_at = todays_sell_start(client, Timestamp::now()).await?;
    info!(
        "Selling starts at {} Eastern today.",
        sell_at.strftime("%-I:%M %p"),
    );

    // Find the movers.
    let screen = screen::screen(client, args)
        .await
        .map_err(|error| format!("The screen failed: {error}"))?;

    // Assess both lists at once.
    let (gainers, losers) = tokio::join!(
        assess_movers(
            openai,
            &args.assessment,
            screen.gainers,
            &screen.market,
            sell_at.datetime(),
        ),
        assess_movers(
            openai,
            &args.assessment,
            screen.losers,
            &screen.market,
            sell_at.datetime(),
        ),
    );

    // Succeed only if every assessment did.
    match (gainers, losers) {
        (Ok(gainers), Ok(losers)) => Ok(ScreenResult {
            at: ZonedDateTime::now(),
            sell_at,
            gainers,
            losers,
            skipped: screen.skipped,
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
    market: &Market,
    sell_at: DateTime,
) -> Result<Vec<AssessedMover>, Vec<String>> {
    let assessments = assessment::assess_all(openai, args, &movers, market, sell_at).await;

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
    fn due_only_within_the_window_without_a_success() {
        // Without a success since the bot started, include 10:30 ET and exclude 12:00 ET on Monday,
        // 2026-08-10, and exclude 10:45 ET on Saturday, 2026-08-08.
        assert!(!screen_due(at(1_786_372_199_i64), None, None));
        assert!(screen_due(at(1_786_372_200_i64), None, None));
        assert!(screen_due(at(1_786_377_599_i64), None, None));
        assert!(!screen_due(at(1_786_377_600_i64), None, None));
        assert!(!screen_due(at(1_786_200_300_i64), None, None));
    }

    #[test]
    fn due_within_the_window_on_weekdays() {
        // Include 10:30 ET and exclude 12:00 ET on Monday, 2026-08-10, in daylight saving time.
        assert!(!screen_due(at(1_786_372_199_i64), Some(friday()), None));
        assert!(screen_due(at(1_786_372_200_i64), Some(friday()), None));
        assert!(screen_due(at(1_786_377_599_i64), Some(friday()), None));
        assert!(!screen_due(at(1_786_377_600_i64), Some(friday()), None));
    }

    #[test]
    fn due_in_standard_time() {
        // Include 10:30 ET, which is 15:30 UTC, on Monday, 2026-01-12, in standard time.
        let previous_week = Some(at(1_767_627_000_i64));
        assert!(!screen_due(at(1_768_231_799_i64), previous_week, None));
        assert!(screen_due(at(1_768_231_800_i64), previous_week, None));
    }

    #[test]
    fn not_due_on_weekends() {
        // Exclude 10:45 ET on Saturday, 2026-08-08, and Sunday, 2026-08-09.
        assert!(!screen_due(at(1_786_200_300_i64), Some(friday()), None));
        assert!(!screen_due(at(1_786_286_700_i64), Some(friday()), None));
    }

    #[test]
    fn not_due_after_a_success_in_the_window() {
        // Exclude 10:45 ET on Monday, 2026-08-10, after a success at 10:35 ET.
        assert!(!screen_due(
            at(1_786_373_100_i64),
            Some(at(1_786_372_500_i64)),
            None,
        ));
    }

    #[test]
    fn not_due_within_the_retry_delay_of_a_failure() {
        // Wait 5 minutes after a failure at 10:40 ET on Monday, 2026-08-10, with and without an
        // earlier success.
        let failure = Some(at(1_786_372_800_i64));
        assert!(!screen_due(at(1_786_373_099_i64), Some(friday()), failure));
        assert!(screen_due(at(1_786_373_100_i64), Some(friday()), failure));
        assert!(!screen_due(at(1_786_373_099_i64), None, failure));
        assert!(screen_due(at(1_786_373_100_i64), None, failure));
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
