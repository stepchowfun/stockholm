use time::{Duration, OffsetDateTime, Time};
use time_tz::{OffsetDateTimeExt, timezones::db::america::NEW_YORK};

// These Eastern times bound the daily liquidation window.
pub const LIQUIDATION_START_TIME: Time = match Time::from_hms(15, 45, 0) {
    Ok(time) => time,
    Err(_) => panic!("The liquidation start time must be valid."),
};
pub const LIQUIDATION_END_TIME: Time = match Time::from_hms(20, 5, 0) {
    Ok(time) => time,
    Err(_) => panic!("The liquidation end time must be valid."),
};

// These are the default price offsets and normal order lifetimes for live trading.
pub const LIVE_CONFIG: Config = Config::new(
    1.0_f64,
    0.5_f64,
    Duration::seconds(5),
    Duration::seconds(120),
);

// These directions identify which resources a working order reserves.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Side {
    Buy,
    Sell,
}

// These values describe the prices and unreserved resources available for one decision.
pub struct Snapshot {
    pub bid_price: Option<f64>,
    pub ask_price: Option<f64>,
    pub buying_power: Option<f64>,
    pub sellable_shares: Option<f64>,
}

// This instruction requests a quantity at a specific price.
#[derive(Debug, PartialEq)]
pub struct Order {
    pub price: f64,
    pub shares: f64,
}

// A decision may request one buy and one sell independently.
#[derive(Debug, PartialEq)]
pub struct Placements {
    pub buy: Option<Order>,
    pub sell: Option<Order>,
}

// Both runners configure price offsets and normal order lifetimes.
#[derive(Clone, Copy)]
pub struct Config {
    discount_percent: f64,
    markup_percent: f64,
    buy_ttl: Duration,
    sell_ttl: Duration,
}

impl Config {
    // Set the price offsets and order lifetimes for one strategy instance.
    pub const fn new(
        discount_percent: f64,
        markup_percent: f64,
        buy_ttl: Duration,
        sell_ttl: Duration,
    ) -> Self {
        Self {
            discount_percent,
            markup_percent,
            buy_ttl,
            sell_ttl,
        }
    }

    // Price and size new orders using only the snapshot at the current decision.
    pub fn orders(&self, snapshot: &Snapshot, liquidating: bool) -> Placements {
        // Round buy limits down to cents before sizing whole-share orders.
        let buy = snapshot
            .bid_price
            .zip(snapshot.buying_power)
            .filter(|_| !liquidating)
            .and_then(|(bid, buying_power)| {
                let price = round_down_to_cent(bid * (1.0_f64 - self.discount_percent / 100.0_f64));
                let shares = (buying_power / price).floor();
                (price > 0.0_f64 && shares >= 1.0_f64).then_some(Order { price, shares })
            });

        // Round sell limits up to cents in all sessions and skip the markup during liquidation.
        let offer = snapshot
            .ask_price
            .zip(snapshot.sellable_shares)
            .and_then(|(ask, shares)| {
                let price = if liquidating {
                    ask
                } else {
                    ask * (1.0_f64 + self.markup_percent / 100.0_f64)
                };
                let price = round_up_to_cent(price);
                (price > 0.0_f64 && shares > 0.0_f64).then_some(Order { price, shares })
            });

        Placements { buy, sell: offer }
    }

    // Decide whether a working order is eligible for cancellation.
    pub fn should_cancel(&self, side: Side, age: Duration, liquidating: bool) -> bool {
        // During liquidation, buys expire immediately and sells expire at one minute of age.
        let lifetime = match (liquidating, side) {
            (true, Side::Buy) => Duration::ZERO,
            (true, Side::Sell) => Duration::MINUTE,
            (false, Side::Buy) => self.buy_ttl,
            (false, Side::Sell) => self.sell_ttl,
        };
        age >= lifetime
    }
}

// Use the supplied clock to identify the common Eastern liquidation window.
pub fn is_liquidating(now: OffsetDateTime) -> bool {
    let eastern_time = now.to_timezone(NEW_YORK).time();
    eastern_time >= LIQUIDATION_START_TIME && eastern_time < LIQUIDATION_END_TIME
}

// Floor dollar amounts to the cent boundary used for buying power and buy limits.
pub fn round_down_to_cent(price: f64) -> f64 {
    (price * 100.0_f64).floor() / 100.0_f64
}

// Round sell limits up to a cent boundary.
fn round_up_to_cent(price: f64) -> f64 {
    (price * 100.0_f64).ceil() / 100.0_f64
}

#[cfg(test)]
mod tests {
    use super::{Config, LIVE_CONFIG, Side};
    use time::Duration;

    #[test]
    fn expire_orders_at_the_lifetime_boundary() {
        // Check cancellation immediately before and at each side's configured lifetime.
        let buy_ttl = Duration::seconds(5);
        let sell_ttl = Duration::seconds(120);
        let replay = Config::new(1.0_f64, 0.5_f64, buy_ttl, sell_ttl);
        for config in [&LIVE_CONFIG, &replay] {
            for (side, ttl) in [(Side::Buy, buy_ttl), (Side::Sell, sell_ttl)] {
                assert!(!config.should_cancel(side, ttl - Duration::NANOSECOND, false));
                assert!(config.should_cancel(side, ttl, false));
            }
        }
    }

    #[test]
    fn expire_liquidation_sells_at_one_minute() {
        // Check that liquidation overrides the configured buy and sell lifetimes.
        let replay = Config::new(0.25_f64, 0.25_f64, Duration::HOUR, Duration::hours(4));
        for config in [&LIVE_CONFIG, &replay] {
            assert!(config.should_cancel(Side::Buy, Duration::ZERO, true));
            assert!(!config.should_cancel(Side::Sell, Duration::seconds(59), true));
            assert!(config.should_cancel(Side::Sell, Duration::MINUTE, true));
        }
    }
}
