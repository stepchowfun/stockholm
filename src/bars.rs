use crate::{market_hours::eastern_time, options::Failure};
use ibapi::{
    Client,
    contracts::Contract,
    market_data::historical::{self, BarSize, BarTimestamp, ToDuration},
};
use jiff::{Timestamp, civil::DateTime};
use tokio::time::{self, Duration};

// This bounds the wait for one request for bars. IBKR slows down historical requests when many
// arrive at once, so this is generous.
const BARS_TIMEOUT: Duration = Duration::from_mins(2);

// This bar summarizes five minutes of a stock's trading in the regular session.
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    // When the five minutes started, in Eastern time
    pub start: DateTime,

    // The prices of the first, highest, lowest, and last trades
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,

    // The number of shares traded, if known
    pub volume: Option<f64>,
}

// Fetch a stock's 5-minute bars from today's regular session so far, oldest first. The last one
// may still be in progress. Before the open, or on a day the market is closed, there are none.
pub async fn todays_bars(
    client: &Client,
    contract: &Contract,
    now: Timestamp,
) -> Result<Vec<Bar>, Failure> {
    // Ask for the latest day of bars, which is the previous session's until today's opens.
    let data = time::timeout(
        BARS_TIMEOUT,
        client
            .historical_data(contract, BarSize::Min5)
            .duration(1_i32.days())
            .fetch(),
    )
    .await
    .map_err(|_| {
        Failure::Unanswered(format!(
            "no 5-minute bars arrived within {} seconds",
            BARS_TIMEOUT.as_secs(),
        ))
    })?
    .map_err(|error| Failure::new("unable to fetch its 5-minute bars", &error))?;

    // Keep only today's bars.
    let today = eastern_time(now).date();
    Ok(data
        .bars
        .iter()
        .filter_map(eastern_bar)
        .filter(|bar| bar.start.date() == today)
        .collect())
}

// Convert an intraday bar from IBKR to Eastern time. Daily bars have no time of day, so they're
// left out.
fn eastern_bar(bar: &historical::Bar) -> Option<Bar> {
    let BarTimestamp::DateTime(start) = bar.date else {
        return None;
    };
    Some(Bar {
        start: eastern_time(Timestamp::from_second(start.unix_timestamp()).ok()?),
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
        volume: bar.volume,
    })
}
