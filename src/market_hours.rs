use jiff::{
    Timestamp,
    civil::{DateTime, Time},
    tz::TimeZone,
};

// This time zone sets the hours of US stock trading. It's compiled into the binary, so the program
// doesn't depend on the machine's time zone database.
static NEW_YORK: TimeZone = jiff::tz::get!("America/New_York");

// These Eastern times bound the regular market session, which the model's inputs come from.
pub const MARKET_OPEN_TIME: Time = Time::constant(9, 30, 0, 0);
pub const MARKET_CLOSE_TIME: Time = Time::constant(16, 0, 0, 0);

// These Eastern times bound the daily liquidation window.
pub const LIQUIDATION_START_TIME: Time = Time::constant(15, 45, 0, 0);
pub const LIQUIDATION_END_TIME: Time = Time::constant(20, 5, 0, 0);

// These Eastern times bound when the bot starts its daily screen of the market's biggest movers.
pub const DAILY_SCREEN_START_TIME: Time = Time::constant(10, 30, 0, 0);
pub const DAILY_SCREEN_END_TIME: Time = Time::constant(12, 0, 0, 0);

// Convert a moment to the wall-clock date and time in New York.
pub fn eastern_time(timestamp: Timestamp) -> DateTime {
    NEW_YORK.to_datetime(timestamp)
}

// Say whether a moment falls in the regular market session.
pub fn is_regular_session(timestamp: Timestamp) -> bool {
    let eastern_time = eastern_time(timestamp).time();

    eastern_time >= MARKET_OPEN_TIME && eastern_time < MARKET_CLOSE_TIME
}

// Say whether a moment falls in the daily liquidation window.
pub fn is_liquidating(timestamp: Timestamp) -> bool {
    let eastern_time = eastern_time(timestamp).time();

    eastern_time >= LIQUIDATION_START_TIME && eastern_time < LIQUIDATION_END_TIME
}

#[cfg(test)]
mod tests {
    use super::{eastern_time, is_liquidating, is_regular_session};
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
    fn bound_regular_session() {
        // Include 09:30 ET and exclude 16:00 ET on 2026-08-10, in daylight saving time.
        assert!(!is_regular_session(at(1_786_368_599_i64)));
        assert!(is_regular_session(at(1_786_368_600_i64)));
        assert!(is_regular_session(at(1_786_391_999_i64)));
        assert!(!is_regular_session(at(1_786_392_000_i64)));
    }

    #[test]
    fn bound_liquidation_window() {
        // Include 15:45 ET and exclude 20:05 ET on 2026-08-10, in daylight saving time.
        assert!(!is_liquidating(at(1_786_391_099_i64)));
        assert!(is_liquidating(at(1_786_391_100_i64)));
        assert!(is_liquidating(at(1_786_406_699_i64)));
        assert!(!is_liquidating(at(1_786_406_700_i64)));
    }
}
