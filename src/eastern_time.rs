use jiff::{Timestamp, civil::DateTime, tz::TimeZone};

// This time zone sets the hours of US stock trading. It's compiled into the binary, so the program
// doesn't depend on the machine's time zone database.
static NEW_YORK: TimeZone = jiff::tz::get!("America/New_York");

// Convert a moment to the wall-clock date and time in New York.
pub fn eastern_time(timestamp: Timestamp) -> DateTime {
    NEW_YORK.to_datetime(timestamp)
}

#[cfg(test)]
mod tests {
    use super::eastern_time;
    use jiff::{Timestamp, civil::date};

    #[test]
    fn follow_daylight_saving_time() {
        // Convert 14:00 UTC, which is 09:00 in standard time and 10:00 in daylight saving time.
        assert_eq!(
            eastern_time(Timestamp::from_second(1_767_967_200_i64).unwrap()),
            date(2026, 1, 9).at(9, 0, 0, 0),
        );
        assert_eq!(
            eastern_time(Timestamp::from_second(1_784_037_600_i64).unwrap()),
            date(2026, 7, 14).at(10, 0, 0, 0),
        );
    }
}
