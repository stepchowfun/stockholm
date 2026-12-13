use crate::{
    market_data::{BAR_SECONDS, Bar},
    market_hours::{eastern_time, is_regular_session},
};
use burn::{
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
        pool::{AvgPool1d, AvgPool1dConfig},
    },
    prelude::*,
};
use jiff::{Timestamp, civil::Date};
use std::error::Error;

// Fix the price history supplied to the model and the future crossing horizon.
pub const INPUTS: usize = 128;
pub const OUTPUTS: usize = 128;

// Batch this many windows when training or running the model, bounding memory use and keeping
// optimizer updates frequent enough for the overlapping training dataset.
pub const BATCH_SIZE: usize = 64;

// Require a future price to exceed the last observed price by this relative amount.
pub const TARGET_INCREASE: f32 = 0.005_f32;

// Reject windows where a future price falls this far below the last observed price.
pub const MAXIMUM_DECREASE: f32 = 0.005_f32;

// Aggressively reduce adjacent returns before the learned layers.
const POOL_SIZE: usize = 8;
const POOLED_LENGTH: usize = INPUTS / POOL_SIZE;

// Configure the hidden linear layer.
const LINEAR_OUTPUTS: usize = 128;

// Assign stable indices to the mutually exclusive future price outcomes.
pub const OUTCOME_COUNT: usize = 3;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceOutcome {
    LowerFirst = 0,
    UpperFirst = 1,
    Neither = 2,
}

// This model predicts which price barrier will be reached first, if either.
#[derive(Module, Debug)]
pub struct Model {
    pooling: AvgPool1d,
    first_linear: Linear,
    dropout: Dropout,
    activation: Relu,
    second_linear: Linear,
}

// This configuration records the model, training, and preprocessing settings.
#[derive(Config, Debug)]
pub struct ModelConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub dropout: f64,
    pub seed: u64,
    pub return_mean: f32,
    pub return_deviation: f32,
}

impl ModelConfig {
    // Initialize every model layer on the selected device.
    pub fn init(&self, device: &Device) -> Model {
        Model {
            pooling: AvgPool1dConfig::new(POOL_SIZE).init(),
            first_linear: LinearConfig::new(POOLED_LENGTH, LINEAR_OUTPUTS).init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            activation: Relu::new(),
            second_linear: LinearConfig::new(LINEAR_OUTPUTS, OUTCOME_COUNT).init(device),
        }
    }
}

impl Model {
    // Downsample each return window before producing the outcome logits.
    pub fn forward(&self, inputs: Tensor<2>) -> Tensor<2> {
        let values = self
            .pooling
            .forward(inputs.unsqueeze_dim::<3>(1_usize))
            .flatten(1_usize, 2_usize);
        let values = self.first_linear.forward(values);
        let values = self.dropout.forward(values);
        let values = self.activation.forward(values);
        self.second_linear.forward(values)
    }
}

// Keep each parsed price attached to its source timestamp for aligned inference output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimestampedPrice {
    pub timestamp: i64,
    pub price: f32,
}

// Convert raw prices into successive logarithmic returns.
pub fn log_returns(prices: &[f32]) -> Vec<f32> {
    prices
        .windows(2)
        .map(|pair| (pair[1] / pair[0]).ln())
        .collect()
}

// Turn regular-session opening prices into one series per day, retaining their timestamps. Minutes
// without trades carry the previous bar's close forward, since that was still the last trade price.
pub fn price_series(bars: &[Bar]) -> Result<Vec<Vec<TimestampedPrice>>, Box<dyn Error>> {
    let mut series = Vec::<Vec<TimestampedPrice>>::new();
    let mut previous = None::<(Date, &Bar)>;
    for bar in bars {
        // Feed the model only regular-session prices.
        let timestamp = Timestamp::from_second(bar.timestamp)?;
        if !is_regular_session(timestamp) {
            continue;
        }

        // Start a new series each day, and fill the minutes since the previous bar otherwise.
        let date = eastern_time(timestamp).date();
        match previous {
            Some((previous_date, previous_bar)) if previous_date == date => {
                let current = series
                    .last_mut()
                    .ok_or("the price series must contain a current day")?;
                let mut timestamp = previous_bar.timestamp + BAR_SECONDS;
                while timestamp < bar.timestamp {
                    current.push(TimestampedPrice {
                        timestamp,
                        price: model_price(previous_bar.close),
                    });
                    timestamp += BAR_SECONDS;
                }
            }
            _ => series.push(Vec::new()),
        }

        // Record the bar's own opening price.
        series
            .last_mut()
            .ok_or("the price series must contain a current day")?
            .push(TimestampedPrice {
                timestamp: bar.timestamp,
                price: model_price(bar.open),
            });
        previous = Some((date, bar));
    }

    Ok(series)
}

// Narrow a price to the precision the model uses. Massive's prices have few enough digits that the
// rounding doesn't matter.
#[expect(clippy::cast_possible_truncation)]
pub fn model_price(price: f64) -> f32 {
    price as f32
}

#[cfg(test)]
mod tests {
    use super::{TimestampedPrice, price_series};
    use crate::market_data::Bar;

    #[test]
    fn keep_regular_session_prices_across_eastern_time_offsets() {
        // Keep 9:30 a.m. through 3:59 p.m. Eastern in both daylight and standard time.
        for start in [1_784_016_000_i64, 1_767_949_200_i64] {
            let open = start + 19_800;
            let bars = [
                bar(open - 60, 98.0),
                bar(open, 99.0),
                bar(open + 60, 100.0),
                bar(start + 43_200, 101.0),
            ];

            let series = price_series(&bars).unwrap();
            assert_eq!(
                series,
                vec![vec![
                    TimestampedPrice {
                        timestamp: open,
                        price: 99.0,
                    },
                    TimestampedPrice {
                        timestamp: open + 60,
                        price: 100.0,
                    },
                ]],
            );
        }
    }

    #[test]
    fn fill_missing_minutes_within_each_day() {
        // Carry the previous close through minutes without trades, but never across days.
        let open = 1_784_035_800_i64;
        let next_open = open + 86_400;
        let bars = [
            Bar {
                close: 100.5,
                ..bar(open, 100.0)
            },
            bar(open + 180, 102.0),
            bar(next_open + 120, 103.0),
            bar(next_open + 180, 104.0),
        ];
        let series = price_series(&bars).unwrap();
        let prices = series
            .iter()
            .map(|day| day.iter().map(|price| price.price).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        assert_eq!(
            prices,
            vec![vec![100.0, 100.5, 100.5, 102.0], vec![103.0, 104.0]],
        );
        assert_eq!(
            series[0]
                .iter()
                .map(|price| price.timestamp)
                .collect::<Vec<_>>(),
            vec![open, open + 60, open + 120, open + 180],
        );
    }

    // Build a bar whose prices all equal its opening price.
    fn bar(timestamp: i64, open: f64) -> Bar {
        Bar {
            timestamp,
            open,
            high: open,
            low: open,
            close: open,
        }
    }
}
