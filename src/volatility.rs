use time::{Date, OffsetDateTime};
use time_tz::{OffsetDateTimeExt, timezones::db::america::NEW_YORK};

// The moving average forgets half of its weight over this many trading minutes.
pub const HALF_LIFE_MINUTES: f64 = 30.0_f64;

// Trading minutes run from 4:00 a.m. to 8:00 p.m. Eastern time.
const FIRST_TRADING_MINUTE: u16 = 4 * 60;
const TRADING_MINUTES_PER_DAY: u16 = 16 * 60;

// This estimator forecasts the standard deviation of one-minute log returns from an exponentially
// weighted moving average of recent squared one-minute log returns. Time is measured in trading
// minutes, so the estimate carries from one day's 8:00 p.m. into the next day's 4:00 a.m. instead
// of decaying while nothing trades. Minutes without bars count as unchanged prices.
pub struct VolatilityEstimator {
    variance: f64,
    observed_minutes: u32,
    last_bar: Option<LastBar>,
}

// This is what the estimator remembers about the most recent bar.
struct LastBar {
    date: Date,
    minute: u16,
    close: f64,
}

impl VolatilityEstimator {
    pub fn new() -> Self {
        Self {
            variance: 0.0_f64,
            observed_minutes: 0,
            last_bar: None,
        }
    }

    // Incorporate one minute bar's close. Bars must arrive in chronological order.
    pub fn update(
        &mut self,
        timestamp: i64,
        close: f64,
    ) -> Result<(), time::error::ComponentRange> {
        // Locate the bar on the trading-minute clock.
        let eastern = OffsetDateTime::from_unix_timestamp(timestamp)?.to_timezone(NEW_YORK);
        let date = eastern.date();
        let minute = (u16::from(eastern.hour()) * 60 + u16::from(eastern.minute()))
            .saturating_sub(FIRST_TRADING_MINUTE)
            .min(TRADING_MINUTES_PER_DAY - 1);

        // Decay over the elapsed trading minutes, and add the return only within one day, since
        // the overnight gap isn't a one-minute move.
        if let Some(last) = &self.last_bar {
            let (elapsed, squared_return) = if last.date == date {
                (
                    minute.saturating_sub(last.minute).max(1),
                    (close / last.close).ln().powi(2),
                )
            } else {
                (TRADING_MINUTES_PER_DAY - last.minute + minute, 0.0_f64)
            };
            let decay = (-f64::from(elapsed) / HALF_LIFE_MINUTES).exp2();
            let weight = 1.0_f64 - (-1.0_f64 / HALF_LIFE_MINUTES).exp2();
            self.variance = decay * self.variance + weight * squared_return;
            self.observed_minutes = self.observed_minutes.saturating_add(u32::from(elapsed));
        }

        // Remember this bar for the next update.
        self.last_bar = Some(LastBar {
            date,
            minute,
            close,
        });

        Ok(())
    }

    // The forecast standard deviation of one-minute log returns, once the average has seen at
    // least one half-life of history.
    pub fn forecast(&self) -> Option<f64> {
        (f64::from(self.observed_minutes) >= HALF_LIFE_MINUTES).then(|| self.variance.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::{HALF_LIFE_MINUTES, VolatilityEstimator};

    // 2026-12-07 9:30 a.m. Eastern.
    const MORNING: i64 = 1_796_653_800;

    #[test]
    fn withholds_forecast_until_warmed_up() {
        let mut estimator = VolatilityEstimator::new();
        estimator.update(MORNING, 100.0).unwrap();
        estimator.update(MORNING + 60, 101.0).unwrap();

        assert!(estimator.forecast().is_none());
    }

    #[test]
    fn converges_to_constant_volatility() {
        // Alternate prices so every one-minute log return has the same magnitude.
        let mut estimator = VolatilityEstimator::new();
        for minute in 0..300 {
            let close = if minute % 2 == 0 {
                100.0_f64
            } else {
                101.0_f64
            };
            estimator.update(MORNING + 60 * minute, close).unwrap();
        }

        let expected = (101.0_f64 / 100.0).ln().abs();
        let forecast = estimator.forecast().unwrap();
        assert!((forecast - expected).abs() < 1e-3_f64 * expected);
    }

    #[test]
    fn treats_missing_minutes_as_unchanged() {
        // A half-life of minutes without bars halves the variance.
        let mut estimator = VolatilityEstimator::new();
        estimator.update(MORNING, 100.0).unwrap();
        estimator.update(MORNING + 60, 101.0).unwrap();
        let before = estimator.variance;
        estimator.update(MORNING + 60 * 31, 101.0).unwrap();

        assert!((estimator.variance - before / 2.0).abs() < 1e-15_f64);
    }

    #[test]
    fn carries_across_closed_hours() {
        // The last minute of one day is followed directly by the first minute of the next.
        let evening = MORNING + 60 * (10 * 60 + 29); // 7:59 p.m. Eastern
        let next_morning = MORNING + 86_400 - 60 * (5 * 60 + 30); // 4:00 a.m. the next day
        let mut estimator = VolatilityEstimator::new();
        estimator.update(evening - 60, 100.0).unwrap();
        estimator.update(evening, 101.0).unwrap();
        let before = estimator.variance;
        estimator.update(next_morning, 150.0).unwrap();

        let decay = (-1.0_f64 / HALF_LIFE_MINUTES).exp2();
        assert!((estimator.variance - decay * before).abs() < 1e-15_f64);
    }
}
