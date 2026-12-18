use jiff::{
    Timestamp,
    civil::{DateTime, Time},
    tz::TimeZone,
};

// This time zone sets the hours of US stock trading. It's compiled into the binary, so the program
// doesn't depend on the machine's time zone database.
static NEW_YORK: TimeZone = jiff::tz::get!("America/New_York");

// These Eastern times bound when the bot starts its daily screen of the market's biggest movers.
pub const DAILY_SCREEN_START_TIME: Time = Time::constant(10, 30, 0, 0);
pub const DAILY_SCREEN_END_TIME: Time = Time::constant(12, 0, 0, 0);

// These Eastern times bound when the bot sells the options it bought, ending when the market
// closes.
pub const SELL_START_TIME: Time = Time::constant(13, 30, 0, 0);
pub const MARKET_CLOSE_TIME: Time = Time::constant(16, 0, 0, 0);

// Convert a moment to the wall-clock date and time in New York.
pub fn eastern_time(timestamp: Timestamp) -> DateTime {
    NEW_YORK.to_datetime(timestamp)
}

#[cfg(test)]
mod tests {
    use super::eastern_time;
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
}
