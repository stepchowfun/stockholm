use crate::market_hours::eastern_time;
use futures::future::join_all;
use ibapi::{
    Client,
    contracts::{Contract, ExpirationDate, Expiry, OptionChain, OptionRight, SecurityType},
    market_data::realtime::Quote,
};
use jiff::{Timestamp, civil::Date};
use log::{debug, info};
use std::ops::RangeInclusive;
use tokio::time::{self, Duration};

// Options expire about a week out, between these many days from today. The range always includes a
// Friday, when every stock with weekly options has some expiring.
const DAYS_TO_EXPIRATION: RangeInclusive<i32> = 4_i32..=11_i32;

// A standard option covers this many shares. Options adjusted for a corporate action can differ.
const STANDARD_MULTIPLIER: &str = "100";

// An option chain doesn't say which strikes are listed for which expirations, so try up to this
// many for each expiration, starting with the closest to the stock's price. That's enough to span
// the gaps between the strikes of an expiration with fewer of them.
const STRIKES_TO_TRY: usize = 5;

// IBKR reports this error when no contract matches a description.
const NO_CONTRACT_CODE: i32 = 200;

// These timeouts bound the waits for a stock's option listings and for an option's market data.
// IBKR completes a snapshot in about 11 seconds.
const LISTING_TIMEOUT: Duration = Duration::from_secs(30);
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);

// Take up to this many snapshots of an option until one has a bid and an ask. IBKR ends a snapshot
// with whatever arrived in time, so one without them doesn't mean the option has none.
const SNAPSHOT_ATTEMPTS: usize = 2;

// This option has both a bid and an ask.
#[derive(Clone, Debug, PartialEq)]
pub struct QuotedOption {
    // The option, routed through the smart router so it can be traded
    pub contract: Contract,

    // The best bid, which is positive
    pub bid: f64,

    // The best ask, which is at least the bid
    pub ask: f64,
}

// Derive figures and descriptions from an option and its quote.
impl QuotedOption {
    // Pair an option with its quote, if the quote has a usable bid and ask.
    fn new(contract: Contract, quote: &Quote) -> Option<Self> {
        let (bid, ask) = (quote.bid?, quote.ask?);
        (bid > 0.0_f64 && ask >= bid).then_some(Self { contract, bid, ask })
    }

    // Compute the bid-ask spread as a percentage of the midpoint, which is roughly what buying at
    // the ask and selling at the bid costs.
    pub fn spread_percent(&self) -> f64 {
        (self.ask - self.bid) / f64::midpoint(self.bid, self.ask) * 100.0_f64
    }

    // Describe the option by its expiration, strike, and type, such as "2026-12-18 $225 put".
    pub fn name(&self) -> String {
        option_name(&self.contract)
    }
}

// This is why no option to trade was found for a stock.
#[derive(Debug, PartialEq)]
pub enum Failure {
    // IBKR's answer rules the stock out, for this reason
    Unsuitable(String),

    // IBKR didn't answer, for this reason, so nothing is known about the stock
    Unanswered(String),
}

// Classify a failed request, given a description of what failed. IBKR answers a request it rejects
// with a notice. Any other error, such as a timeout or a lost connection, means there's no answer.
impl Failure {
    pub fn new(description: &str, error: &ibapi::Error) -> Self {
        let reason = format!("{description}: {error}");
        if matches!(error, ibapi::Error::Notice(_)) {
            Self::Unsuitable(reason)
        } else {
            Self::Unanswered(reason)
        }
    }
}

// Find the standard option of the given type that expires about a week out, has the strike closest
// to the stock's price, and has the tightest spread among the expirations to choose from. If there
// isn't one with a bid and an ask, say why.
pub async fn find_option(
    client: &Client,
    stock: &Contract,
    price: f64,
    right: OptionRight,
) -> Result<QuotedOption, Failure> {
    // Choose the expirations to compare.
    let chains = within_listing_timeout(
        client
            .option_chain(stock.symbol.clone(), SecurityType::Stock, stock.contract_id)
            .fetch(),
    )
    .await?;
    let today = eastern_time(Timestamp::now()).date();
    let (chain, expirations) = standard_chain(&chains)
        .map(|chain| (chain, expirations_in_range(&chain.expirations, today)))
        .filter(|(_, expirations)| !expirations.is_empty())
        .ok_or_else(|| {
            Failure::Unsuitable(format!(
                "no options expire {} to {} days out",
                DAYS_TO_EXPIRATION.start(),
                DAYS_TO_EXPIRATION.end(),
            ))
        })?;

    // Quote the option closest to the stock's price for each expiration at once. Log the ones that
    // fail, since they're otherwise forgotten if another one works.
    let strikes = &closest_strikes(&chain.strikes, price);
    let quoted = join_all(expirations.into_iter().map(|expiration| async move {
        quote_option(
            client,
            stock,
            &chain.trading_class,
            expiration,
            right,
            strikes,
        )
        .await
        .inspect_err(
            |(Failure::Unsuitable(reason) | Failure::Unanswered(reason))| {
                info!(
                    "Dropped the {expiration} expiration for {}: {reason}.",
                    stock.symbol,
                );
            },
        )
    }))
    .await;

    tightest(quoted)
}

// Pick the smart-routed chain of standard options, each for 100 shares [tag:standard_options].
// Adjusted options have chains of their own, with fewer strikes.
fn standard_chain(chains: &[OptionChain]) -> Option<&OptionChain> {
    chains
        .iter()
        .filter(|chain| {
            chain.exchange == crate::SMART_EXCHANGE && chain.multiplier == STANDARD_MULTIPLIER
        })
        .max_by_key(|chain| chain.strikes.len())
}

// Keep the expirations about a week from today.
fn expirations_in_range(expirations: &[Expiry], today: Date) -> Vec<ExpirationDate> {
    expirations
        .iter()
        .filter_map(Expiry::date)
        .filter(|expiration| {
            civil_date(*expiration)
                .and_then(|date| today.until(date).ok())
                .is_some_and(|span| DAYS_TO_EXPIRATION.contains(&span.get_days()))
        })
        .collect()
}

// Pick the strikes to try, starting with the closest to the stock's price.
fn closest_strikes(strikes: &[f64], price: f64) -> Vec<f64> {
    let mut strikes = strikes.to_vec();
    strikes.sort_by(|left, right| (left - price).abs().total_cmp(&(right - price).abs()));
    strikes.truncate(STRIKES_TO_TRY);
    strikes
}

// Quote the option of the given type and expiration with the first of the given strikes that's
// listed.
async fn quote_option(
    client: &Client,
    stock: &Contract,
    trading_class: &str,
    expiration: ExpirationDate,
    right: OptionRight,
    strikes: &[f64],
) -> Result<QuotedOption, Failure> {
    // Look up one strike at a time, since IBKR takes several seconds to list every strike of an
    // expiration and lists one expiration at a time.
    let mut contract = None;
    for strike in strikes {
        let query = Contract {
            trading_class: trading_class.to_owned(),
            ..Contract::option(stock.symbol.clone(), expiration, *strike, right)
        };
        let matches = within_listing_timeout(async {
            match client.contract_details(&query).fetch().await {
                Err(ibapi::Error::Notice(notice)) if notice.code == NO_CONTRACT_CODE => Ok(vec![]),
                result => result,
            }
        })
        .await?;
        contract = matches.into_iter().next().map(|details| details.contract);
        if contract.is_some() {
            break;
        }
    }
    let contract = contract.ok_or_else(|| {
        Failure::Unsuitable(format!(
            "no {} near its price is listed for {expiration}",
            right_name(right),
        ))
    })?;

    // Quote the option, keeping a record of its spread in the log. If a snapshot has no usable bid
    // and ask, log what it does have, which tells a quote that never arrived from an empty one.
    let name = option_name(&contract);
    for _ in 0..SNAPSHOT_ATTEMPTS {
        let ticks = client
            .market_data(&contract)
            .fetch_snapshot(SNAPSHOT_TIMEOUT)
            .await
            .map_err(|error| Failure::new(&format!("unable to quote the {name}"), &error))?;
        if let Some(option) = QuotedOption::new(contract.clone(), &Quote::from_ticks(&ticks)) {
            info!(
                "The {} {name} is ${:.2} bid, ${:.2} ask, a {:.1}% spread.",
                stock.symbol,
                option.bid,
                option.ask,
                option.spread_percent(),
            );
            return Ok(option);
        }
        debug!(
            "A snapshot of the {} {name} has no bid or no ask: {ticks:?}",
            stock.symbol,
        );
    }

    Err(Failure::Unsuitable(format!(
        "the {name} has no bid or no ask",
    )))
}

// Wait for a stock's option listings, describing what went wrong if they don't arrive.
async fn within_listing_timeout<T>(
    request: impl Future<Output = Result<T, ibapi::Error>>,
) -> Result<T, Failure> {
    time::timeout(LISTING_TIMEOUT, request)
        .await
        .map_err(|_| {
            Failure::Unanswered(format!(
                "IBKR didn't list the options within {} seconds",
                LISTING_TIMEOUT.as_secs(),
            ))
        })?
        .map_err(|error| Failure::new("unable to list the options", &error))
}

// Describe an option by its expiration, strike, and type, leaving out anything unknown.
fn option_name(contract: &Contract) -> String {
    let expiration = contract
        .last_trade_date_or_contract_month
        .as_ref()
        .map(|expiry| {
            expiry
                .date()
                .and_then(civil_date)
                .map_or_else(|| expiry.to_string(), |date| date.to_string())
        });
    let strike = contract.strike.map(|strike| format!("${strike}"));
    let right = contract.right.map(|right| right_name(right).to_owned());

    [expiration, strike, right]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" ")
}

// Convert an expiration to a civil date, which it always is in practice.
fn civil_date(expiration: ExpirationDate) -> Option<Date> {
    Date::new(
        i16::try_from(expiration.year()).ok()?,
        i8::try_from(expiration.month()).ok()?,
        i8::try_from(expiration.day()).ok()?,
    )
    .ok()
}

// Name an option's type.
fn right_name(right: OptionRight) -> &'static str {
    match right {
        OptionRight::Call => "call",
        OptionRight::Put => "put",
    }
}

// Pick the option with the tightest spread, or say why none is suitable. If IBKR didn't answer for
// one of them, it might have been the tightest, so that's returned instead.
fn tightest(quoted: Vec<Result<QuotedOption, Failure>>) -> Result<QuotedOption, Failure> {
    let mut options = Vec::new();
    let mut reasons = Vec::new();
    for option in quoted {
        match option {
            Ok(option) => options.push(option),
            Err(Failure::Unsuitable(reason)) => reasons.push(reason),
            Err(failure @ Failure::Unanswered(_)) => return Err(failure),
        }
    }

    options
        .into_iter()
        .min_by(|left, right| left.spread_percent().total_cmp(&right.spread_percent()))
        .ok_or_else(|| Failure::Unsuitable(reasons.join("; ")))
}

#[cfg(test)]
pub mod tests {
    use super::{
        Failure, QuotedOption, closest_strikes, expirations_in_range, option_name, standard_chain,
        tightest,
    };
    use ibapi::{
        contracts::{Contract, ExpirationDate, Expiry, OptionChain, OptionRight},
        market_data::realtime::Quote,
        notices::Notice,
    };
    use jiff::civil::date;

    // Build an option on a stock expiring on 2026-12-18.
    fn option(symbol: &str, strike: f64, right: OptionRight) -> Contract {
        Contract::option(
            symbol,
            ExpirationDate::new(2026, 12, 18).unwrap(),
            strike,
            right,
        )
    }

    // Build a quoted put struck at $110, for this module's tests and those of its callers.
    pub fn quoted_put(symbol: &str, bid: f64, ask: f64) -> QuotedOption {
        QuotedOption {
            contract: option(symbol, 110.0_f64, OptionRight::Put),
            bid,
            ask,
        }
    }

    #[test]
    fn require_a_usable_bid_and_ask() {
        // Confirm a missing side, a zero bid, IBKR's placeholder of -1, and a crossed market are
        // unusable.
        let quote = |bid, ask| {
            let mut quote = Quote::default();
            quote.bid = bid;
            quote.ask = ask;
            QuotedOption::new(option("A", 110.0_f64, OptionRight::Put), &quote)
        };
        assert!(quote(Some(1.9_f64), Some(2.1_f64)).is_some());
        assert!(quote(None, Some(2.1_f64)).is_none());
        assert!(quote(Some(1.9_f64), None).is_none());
        assert!(quote(Some(0.0_f64), Some(2.1_f64)).is_none());
        assert!(quote(Some(-1.0_f64), Some(-1.0_f64)).is_none());
        assert!(quote(Some(2.2_f64), Some(2.1_f64)).is_none());
    }

    #[test]
    fn compute_spread_as_a_percentage_of_the_midpoint() {
        // Confirm a $0.20 spread around $2.00 is 10%, and a locked market has no spread.
        assert!((quoted_put("A", 1.9_f64, 2.1_f64).spread_percent() - 10.0_f64).abs() < 1e-9_f64);
        assert!(quoted_put("A", 2.0_f64, 2.0_f64).spread_percent().abs() < f64::EPSILON);
    }

    #[test]
    fn tell_rejected_requests_from_unanswered_ones() {
        // Confirm a notice from IBKR rules a stock out, but a timeout and a lost connection don't.
        let notice = ibapi::Error::Notice(Notice {
            request_id: Some(1_i32),
            code: 354_i32,
            message: "Not subscribed".to_owned(),
            error_time: None,
            advanced_order_reject_json: None,
        });
        let classify = |error| Failure::new("unable to quote it", &error);
        assert!(matches!(classify(notice), Failure::Unsuitable(_)));
        assert_eq!(
            classify(ibapi::Error::Timeout),
            Failure::Unanswered(
                "unable to quote it: timed out before the request ended".to_owned(),
            ),
        );
        assert!(matches!(
            classify(ibapi::Error::ConnectionReset),
            Failure::Unanswered(_),
        ));
    }

    #[test]
    fn choose_the_standard_smart_chain() {
        // Confirm other exchanges, other multipliers, and adjusted options with fewer strikes lose.
        let chain =
            |trading_class: &str, exchange: &str, multiplier: &str, strikes: usize| OptionChain {
                trading_class: trading_class.to_owned(),
                exchange: exchange.to_owned(),
                multiplier: multiplier.to_owned(),
                strikes: vec![100.0_f64; strikes],
                ..OptionChain::default()
            };
        let chains = [
            chain("CBOE", "CBOE", "100", 9),
            chain("2A", "SMART", "100", 2),
            chain("A", "SMART", "100", 5),
            chain("MINI", "SMART", "10", 9),
        ];

        assert_eq!(standard_chain(&chains).unwrap().trading_class, "A");
        assert!(standard_chain(&chains[..1]).is_none());
    }

    #[test]
    fn choose_expirations_about_a_week_out() {
        // From Monday, 2026-12-14, include 4 and 11 days out and exclude 3 and 12. Skip an
        // expiration that isn't a date.
        let expirations = [
            "20261217", "20261218", "20261224", "20261225", "20261226", "202612",
        ]
        .map(|expiry| expiry.parse::<Expiry>().unwrap());

        assert_eq!(
            expirations_in_range(&expirations, date(2026, 12, 14)),
            [
                ExpirationDate::new(2026, 12, 18).unwrap(),
                ExpirationDate::new(2026, 12, 24).unwrap(),
                ExpirationDate::new(2026, 12, 25).unwrap(),
            ],
        );
    }

    #[test]
    fn include_a_friday_from_any_weekday() {
        // Confirm some Friday is in range from each day of the week of 2027-01-04.
        let fridays =
            ["20270108", "20270115", "20270122"].map(|expiry| expiry.parse::<Expiry>().unwrap());
        for day in 4_i8..=8_i8 {
            assert_ne!(
                expirations_in_range(&fridays, date(2027, 1, day)),
                Vec::<ExpirationDate>::new(),
            );
        }
    }

    #[test]
    fn try_the_closest_strikes_first() {
        // Confirm strikes on both sides of the price are tried, closest first, up to the limit.
        let strikes = [
            210.0_f64, 215.0_f64, 220.0_f64, 225.0_f64, 230.0_f64, 235.0_f64, 240.0_f64,
        ];

        assert_eq!(
            closest_strikes(&strikes, 223.78_f64),
            [225.0_f64, 220.0_f64, 230.0_f64, 215.0_f64, 235.0_f64],
        );
        assert_eq!(closest_strikes(&strikes[..1], 223.78_f64), [210.0_f64]);
    }

    #[test]
    fn name_options() {
        // Confirm whole and fractional strikes, and that a stock has none of the parts.
        assert_eq!(
            option_name(&option("TTWO", 225.0_f64, OptionRight::Call)),
            "2026-12-18 $225 call",
        );
        assert_eq!(
            option_name(&option("HIMS", 12.5_f64, OptionRight::Put)),
            "2026-12-18 $12.5 put",
        );
        assert_eq!(option_name(&Contract::stock("A").build()), "");
    }

    #[test]
    fn choose_the_tightest_spread() {
        // Confirm an unsuitable expiration doesn't matter if another is suitable, and the reasons
        // are given if none is.
        let unsuitable = |reason: &str| Err(Failure::Unsuitable(reason.to_owned()));
        let (tight, wide) = (
            quoted_put("A", 1.9_f64, 2.1_f64),
            quoted_put("A", 1.0_f64, 3.0_f64),
        );
        assert_eq!(
            tightest(vec![unsuitable("no bid"), Ok(wide), Ok(tight.clone())]),
            Ok(tight.clone()),
        );
        assert_eq!(
            tightest(vec![unsuitable("no bid"), unsuitable("not listed")]),
            unsuitable("no bid; not listed"),
        );

        // Confirm a missing answer is returned even if another expiration is suitable.
        let unanswered = || Err(Failure::Unanswered("timed out".to_owned()));
        assert_eq!(tightest(vec![Ok(tight), unanswered()]), unanswered());
    }
}
