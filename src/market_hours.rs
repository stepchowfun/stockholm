use ibapi::{
    Client,
    contracts::{Contract, TradingSession},
};
use jiff::{
    SignedDuration, Timestamp, ZonedDateTime,
    civil::{Date, DateTime, Time},
    tz::TimeZone,
};
use tokio::time::{self, Duration};

// This time zone sets the hours of US stock trading. It's compiled into the binary, so the program
// doesn't depend on the machine's time zone database.
static NEW_YORK: TimeZone = jiff::tz::get!("America/New_York");

// These Eastern times bound when the bot starts its daily screen of the market's biggest movers.
pub const DAILY_SCREEN_START_TIME: Time = Time::constant(10, 30, 0, 0);
pub const DAILY_SCREEN_END_TIME: Time = Time::constant(12, 0, 0, 0);

// The bot starts selling the options it bought this long before the market closes.
pub const SELLING_DURATION: SignedDuration = SignedDuration::from_mins(30);

// The market opens and closes at these Eastern times, except on the few days a year when it closes
// early.
pub const USUAL_OPEN_TIME: Time = Time::constant(9, 30, 0, 0);
const USUAL_CLOSE_TIME: Time = Time::constant(16, 0, 0, 0);

// This ETF trades whenever the market is open, so its regular hours are the market's.
const MARKET_SYMBOL: &str = "SPY";

// IBKR uses this old name for New York's time zone, which newer time zone databases can lack.
const IBKR_NEW_YORK: &str = "US/Eastern";

// This bounds the wait for the market's hours.
const HOURS_TIMEOUT: Duration = Duration::from_secs(30);

// Convert a moment to the wall-clock date and time in New York.
pub fn eastern_time(timestamp: Timestamp) -> DateTime {
    NEW_YORK.to_datetime(timestamp)
}

// Parse a moment as IBKR writes it, such as "20261221 09:32:15 US/Eastern".
pub fn parse_ibkr_time(text: &str) -> Option<Timestamp> {
    let (time, zone) = text.rsplit_once(' ')?;
    let time = DateTime::strptime("%Y%m%d %H:%M:%S", time).ok()?;
    let zone = if zone == IBKR_NEW_YORK {
        NEW_YORK.clone()
    } else {
        TimeZone::get(zone).ok()?
    };
    zone.to_timestamp(time).ok()
}

// Ask IBKR when the market closes today, and return when to start selling, in Eastern time. It's an
// error if there's no regular session today, as on a holiday.
pub async fn todays_sell_start(client: &Client, now: Timestamp) -> Result<ZonedDateTime, String> {
    // Look up the regular hours of an ETF that trades whenever the market is open. IBKR gives them
    // in Eastern time.
    let contract = Contract::stock(MARKET_SYMBOL).build();
    let unable = |reason| format!("unable to look up the market's hours: {reason}");
    let details = time::timeout(HOURS_TIMEOUT, client.contract_details(&contract).fetch())
        .await
        .map_err(|_| {
            unable(format!(
                "they didn't arrive within {} seconds",
                HOURS_TIMEOUT.as_secs(),
            ))
        })?
        .map_err(|error| unable(error.to_string()))?;
    let sessions = details
        .first()
        .ok_or_else(|| unable(format!("IBKR has no details for {MARKET_SYMBOL}")))?
        .liquid_sessions()
        .map_err(|error| unable(error.to_string()))?;

    // Count back from today's close.
    let close = close_on(&sessions, eastern_time(now).date())
        .ok_or_else(|| "the market has no regular session today".to_owned())?;
    (close - SELLING_DURATION)
        .to_zoned_datetime(NEW_YORK.clone())
        .map_err(|error| unable(error.to_string()))
}

// Say when to start selling on a day whose hours aren't known, assuming the market closes at its
// usual time.
pub fn usual_sell_start(today: Date) -> DateTime {
    today.to_datetime(USUAL_CLOSE_TIME) - SELLING_DURATION
}

// Find when the market closes on a given day, if it opens. IBKR sometimes lists extended sessions
// among the regular ones, so a session only counts if it's within the usual hours that day.
fn close_on(sessions: &[TradingSession], day: Date) -> Option<DateTime> {
    sessions.iter().find_map(|session| {
        let TradingSession::Open { start, end } = session else {
            return None;
        };
        let [start, end] = [start, end].map(|time| {
            DateTime::new(
                i16::try_from(time.year()).ok()?,
                i8::try_from(u8::from(time.month())).ok()?,
                i8::try_from(time.day()).ok()?,
                i8::try_from(time.hour()).ok()?,
                i8::try_from(time.minute()).ok()?,
                0_i8,
                0_i32,
            )
            .ok()
        });
        end.filter(|end| {
            start.is_some_and(|start| start >= day.to_datetime(USUAL_OPEN_TIME))
                && *end <= day.to_datetime(USUAL_CLOSE_TIME)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::{close_on, eastern_time, parse_ibkr_time, usual_sell_start};
    use ibapi::contracts::ContractDetails;
    use jiff::{Timestamp, civil::date};

    // Convert seconds since the Unix epoch to a moment.
    fn at(second: i64) -> Timestamp {
        Timestamp::from_second(second).unwrap()
    }

    #[test]
    fn follow_daylight_saving_time() {
        // Convert 14:00 UTC, which is 09:00 in standard time and 10:00 in daylight saving time.
        assert_eq!(
            eastern_time(at(1_767_967_200_i64)),
            date(2026, 1, 9).at(9, 0, 0, 0),
        );
        assert_eq!(
            eastern_time(at(1_784_037_600_i64)),
            date(2026, 7, 14).at(10, 0, 0, 0),
        );
    }

    #[test]
    fn parse_times_from_ibkr() {
        // Parse a time in standard time and one in daylight saving time, but nothing without a
        // time zone.
        assert_eq!(
            parse_ibkr_time("20261221 09:32:15 US/Eastern"),
            Some("2026-12-21T14:32:15Z".parse().unwrap()),
        );
        assert_eq!(
            parse_ibkr_time("20260714 10:00:00 US/Eastern"),
            Some("2026-07-14T14:00:00Z".parse().unwrap()),
        );
        assert_eq!(parse_ibkr_time("20261221 09:32:15"), None);
        assert_eq!(parse_ibkr_time(""), None);
    }

    #[test]
    fn find_the_close() {
        // Parse the hours IBKR gave for SPY on 2026-12-24, which closed early.
        let details = ContractDetails {
            liquid_hours: [
                "20261224:0930-20261224:1300",
                "20261225:CLOSED",
                "20261228:0930-20261228:1600",
                "20261229:2100-20261230:2000",
            ]
            .map(str::to_owned)
            .to_vec(),
            ..ContractDetails::default()
        };
        let sessions = details.liquid_sessions().unwrap();
        let close = |day| close_on(&sessions, date(2026, 12, day));

        // Find the early close and the usual one, but none on a holiday, on a day with only an
        // overnight session, or on a day that isn't listed.
        assert_eq!(close(24), Some(date(2026, 12, 24).at(13, 0, 0, 0)));
        assert_eq!(close(25), None);
        assert_eq!(close(28), Some(date(2026, 12, 28).at(16, 0, 0, 0)));
        assert_eq!(close(29), None);
        assert_eq!(close(30), None);
        assert_eq!(close(31), None);
    }

    #[test]
    fn find_the_close_only_of_regular_sessions() {
        // List one session on a day.
        let close = |hours: &str| {
            let details = ContractDetails {
                liquid_hours: vec![hours.to_owned()],
                ..ContractDetails::default()
            };
            close_on(&details.liquid_sessions().unwrap(), date(2026, 12, 28))
        };

        // Accept a session that opens late, but not pre-market, after-hours, or extended ones.
        assert_eq!(
            close("20261228:1100-20261228:1600"),
            Some(date(2026, 12, 28).at(16, 0, 0, 0)),
        );
        assert_eq!(close("20261228:0730-20261228:0925"), None);
        assert_eq!(close("20261228:0929-20261228:1600"), None);
        assert_eq!(close("20261228:0930-20261228:1601"), None);
        assert_eq!(close("20261228:1600-20261228:2000"), None);
        assert_eq!(close("20261228:0400-20261228:2000"), None);
    }

    #[test]
    fn sell_before_the_usual_close() {
        assert_eq!(
            usual_sell_start(date(2026, 12, 17)),
            date(2026, 12, 17).at(15, 30, 0, 0),
        );
    }
}
