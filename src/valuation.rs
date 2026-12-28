use jiff::{SignedDuration, Timestamp};
use std::collections::VecDeque;

// An option's value is based on its price and its stock's over this long. There's no value until
// there are prices from at least the shorter duration ago.
const WINDOW: SignedDuration = SignedDuration::from_mins(5);
const MIN_WINDOW: SignedDuration = SignedDuration::from_mins(3);

// This estimates what an option is worth from how its stock has moved. Many options' quotes lag
// their stock's by several seconds, so the estimate says where the option's price is likely to go.
#[derive(Default)]
pub struct Valuation {
    // Recent prices, from oldest to newest
    samples: VecDeque<Sample>,

    // What the option was worth at the latest update, if there was enough to go on
    pub value: Option<f64>,
}

// These are the prices of an option and its stock at the same moment.
struct Sample {
    // When it was
    at: Timestamp,

    // The option's price
    option: f64,

    // The stock's price
    stock: f64,
}

impl Valuation {
    // Estimate the option's value and record the latest prices, given how much the option's price
    // changes when the stock's changes by a dollar. The value is the option's average price,
    // adjusted for how far the stock is from its own average.
    pub fn update(
        &mut self,
        now: Timestamp,
        option: Option<f64>,
        stock: Option<f64>,
        delta: Option<f64>,
    ) {
        // Forget old prices.
        while self
            .samples
            .front()
            .is_some_and(|sample| sample.at < now - WINDOW)
        {
            self.samples.pop_front();
        }

        // Estimate the value from the prices before this one.
        let averages = self
            .samples
            .front()
            .filter(|sample| sample.at <= now - MIN_WINDOW)
            .and_then(|_| self.averages());
        self.value = averages
            .zip(stock)
            .zip(delta)
            .map(|(((average_option, average_stock), stock), delta)| {
                delta.mul_add(stock - average_stock, average_option)
            })
            .filter(|&value| value > 0.0_f64);

        // Record this one.
        if let Some((option, stock)) = option.zip(stock) {
            self.samples.push_back(Sample {
                at: now,
                option,
                stock,
            });
        }
    }

    // Average the option's prices and the stock's, if there are any.
    fn averages(&self) -> Option<(f64, f64)> {
        let count = f64::from(u32::try_from(self.samples.len()).ok()?);
        let (options, stocks) = self
            .samples
            .iter()
            .fold((0.0_f64, 0.0_f64), |(options, stocks), sample| {
                (options + sample.option, stocks + sample.stock)
            });
        (count > 0.0_f64).then(|| (options / count, stocks / count))
    }
}

#[cfg(test)]
mod tests {
    use super::Valuation;
    use jiff::{SignedDuration, Timestamp};

    // Update a valuation some seconds after the start, with the option at $2.00 and a delta of 0.5.
    fn update(valuation: &mut Valuation, second: i64, stock: f64) -> Option<f64> {
        valuation.update(
            Timestamp::UNIX_EPOCH + SignedDuration::from_secs(second),
            Some(2.0_f64),
            Some(stock),
            Some(0.5_f64),
        );
        valuation.value
    }

    #[test]
    fn follow_the_stock_once_there_are_enough_prices() {
        // Wait for 3 minutes of prices, even if the stock moves.
        let mut valuation = Valuation::default();
        for second in 0_i64..180_i64 {
            assert_eq!(update(&mut valuation, second, 100.0_f64), None);
        }

        // Then add half of the stock's move to the option's average price.
        assert_eq!(update(&mut valuation, 180_i64, 100.0_f64), Some(2.0_f64));
        assert_eq!(update(&mut valuation, 181_i64, 100.5_f64), Some(2.25_f64));
    }

    #[test]
    fn forget_old_prices() {
        // Jump $1.00 after a while. The value jumps too, but settles once the stock's average
        // catches up.
        let mut valuation = Valuation::default();
        for second in 0_i64..300_i64 {
            update(&mut valuation, second, 100.0_f64);
        }
        assert_eq!(update(&mut valuation, 300_i64, 101.0_f64), Some(2.5_f64));
        for second in 301_i64..600_i64 {
            update(&mut valuation, second, 101.0_f64);
        }
        assert_eq!(update(&mut valuation, 600_i64, 101.0_f64), Some(2.0_f64));
    }

    #[test]
    fn know_nothing_without_every_input() {
        // Confirm there's no value while the stock's price or the delta is missing.
        let mut valuation = Valuation::default();
        for second in 0_i64..200_i64 {
            update(&mut valuation, second, 100.0_f64);
        }
        let now = Timestamp::UNIX_EPOCH + SignedDuration::from_secs(200);
        valuation.update(now, Some(2.0_f64), None, Some(0.5_f64));
        assert_eq!(valuation.value, None);
        valuation.update(now, Some(2.0_f64), Some(100.0_f64), None);
        assert_eq!(valuation.value, None);

        // The option's own latest price isn't needed.
        valuation.update(now, None, Some(100.0_f64), Some(0.5_f64));
        assert_eq!(valuation.value, Some(2.0_f64));
    }
}
