use crate::market_hours::eastern_time;
use futures::future::join_all;
use ibapi::{
    Client,
    contracts::{Contract, ExpirationDate, Expiry, OptionChain, OptionRight, SecurityType},
    market_data::{
        TradingHours,
        historical::{Bar, BarSize, ToDuration, WhatToShow},
        realtime::Quote,
    },
};
use jiff::{SignedDuration, Timestamp, civil::Date};
use log::info;
use std::{error::Error, ops::RangeInclusive, time::SystemTime};
use tokio::time::{self, Duration};

// Options expire about a week out, between these many days from the date of their quotes. The range
// always includes a Friday, when every stock with weekly options has some expiring.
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

// This timeout bounds the wait for past market data. IBKR answers a few requests right away but
// makes the rest wait their turn, at 10 to 20 a minute, so a screen's last answer can take minutes
// to arrive.
const HISTORY_TIMEOUT: Duration = Duration::from_mins(5);

// This ETF trades whenever the US stock market is open, so its schedule is the market's. Asking for
// a few days of it always includes the last session, even after a long weekend.
const SCHEDULE_SYMBOL: &str = "SPY";
const SCHEDULE_DAYS: i32 = 5;

// Option spreads are wide just after the market opens and just before it closes, so averages of a
// past session's quotes leave out this much of each end.
const SKIPPED_AFTER_OPEN: SignedDuration = SignedDuration::from_hours(1);
const SKIPPED_BEFORE_CLOSE: SignedDuration = SignedDuration::from_mins(30);

// These are the quotes that options are priced with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuoteSource {
    // The market is open, so use the current quotes
    Live,

    // The market is closed, so average the quotes between these times in the last session, since
    // the closing ones aren't representative
    Average { start: Timestamp, end: Timestamp },
}

// Choose and describe a source of quotes.
impl QuoteSource {
    // Choose a source based on whether the market is open.
    pub async fn choose(client: &Client) -> Result<Self, Box<dyn Error + Send + Sync>> {
        // Ask for the market's recent schedule.
        let contract = Contract::stock(SCHEDULE_SYMBOL).build();
        let schedule = time::timeout(
            HISTORY_TIMEOUT,
            client
                .historical_schedule(&contract, SCHEDULE_DAYS.days())
                .fetch(),
        )
        .await
        .map_err(|_| {
            format!(
                "IBKR didn't give the market's schedule within {} seconds.",
                HISTORY_TIMEOUT.as_secs(),
            )
        })??;

        // Pick a source based on the market's sessions.
        let sessions = schedule
            .sessions
            .iter()
            .map(|session| {
                Ok((
                    Timestamp::try_from(SystemTime::from(session.start))?,
                    Timestamp::try_from(SystemTime::from(session.end))?,
                ))
            })
            .collect::<Result<Vec<_>, jiff::Error>>()?;
        Self::from_sessions(&sessions, Timestamp::now())
            .ok_or_else(|| "The market's schedule has no past sessions.".into())
    }

    // Use live quotes during a session, and otherwise the quotes from the last one that ended. Each
    // session is given by its start and end.
    fn from_sessions(sessions: &[(Timestamp, Timestamp)], now: Timestamp) -> Option<Self> {
        let (start, end) = sessions
            .iter()
            .copied()
            .filter(|(start, _)| *start <= now)
            .max()?;
        Some(if now < end {
            Self::Live
        } else {
            Self::Average {
                start: start + SKIPPED_AFTER_OPEN,
                end: end - SKIPPED_BEFORE_CLOSE,
            }
        })
    }

    // Get the Eastern date of the quotes, from which the days to expiration are counted.
    fn date(self, now: Timestamp) -> Date {
        eastern_time(match self {
            Self::Live => now,
            Self::Average { start, .. } => start,
        })
        .date()
    }

    // Explain where the quotes come from, if they aren't live.
    pub fn explanation(self) -> Option<String> {
        match self {
            Self::Live => None,
            Self::Average { start, end } => {
                let (start, end) = (eastern_time(start), eastern_time(end));
                Some(format!(
                    "The market is closed, so each option's spread is from its average bid and ask \
                     between {} and {} Eastern on {}.",
                    start.strftime("%-I:%M %p"),
                    end.strftime("%-I:%M %p"),
                    start.date(),
                ))
            }
        }
    }
}

// This option has both a bid and an ask, which are averages if they're from a past session.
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
    quote_source: QuoteSource,
) -> Result<QuotedOption, Failure> {
    // Choose the expirations to compare.
    let chains = within_listing_timeout(
        client
            .option_chain(stock.symbol.clone(), SecurityType::Stock, stock.contract_id)
            .fetch(),
    )
    .await?;
    let date = quote_source.date(Timestamp::now());
    let (chain, expirations) = standard_chain(&chains)
        .map(|chain| (chain, expirations_in_range(&chain.expirations, date)))
        .filter(|(_, expirations)| !expirations.is_empty())
        .ok_or_else(|| {
            Failure::Unsuitable(format!(
                "no options expire {} to {} days out",
                DAYS_TO_EXPIRATION.start(),
                DAYS_TO_EXPIRATION.end(),
            ))
        })?;

    // Quote the option closest to the stock's price for each expiration at once.
    let strikes = closest_strikes(&chain.strikes, price);
    let quoted = join_all(expirations.into_iter().map(|expiration| {
        quote_option(
            client,
            stock,
            &chain.trading_class,
            expiration,
            right,
            &strikes,
            quote_source,
        )
    }))
    .await;

    tightest(quoted)
}

// Pick the smart-routed chain of standard options. Adjusted options have chains of their own, with
// fewer strikes.
fn standard_chain(chains: &[OptionChain]) -> Option<&OptionChain> {
    chains
        .iter()
        .filter(|chain| {
            chain.exchange == crate::SMART_EXCHANGE && chain.multiplier == STANDARD_MULTIPLIER
        })
        .max_by_key(|chain| chain.strikes.len())
}

// Keep the expirations about a week from a date.
fn expirations_in_range(expirations: &[Expiry], from: Date) -> Vec<ExpirationDate> {
    expirations
        .iter()
        .filter_map(Expiry::date)
        .filter(|expiration| {
            civil_date(*expiration)
                .and_then(|date| from.until(date).ok())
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
    quote_source: QuoteSource,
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

    // Quote the option, keeping a record of its spread in the log.
    let name = option_name(&contract);
    let quote = match quote_source {
        QuoteSource::Live => client
            .market_data(&contract)
            .fetch_snapshot(SNAPSHOT_TIMEOUT)
            .await
            .map(|ticks| Quote::from_ticks(&ticks)),
        QuoteSource::Average { start, end } => {
            fetch_average_quote(client, &contract, start, end).await
        }
    }
    .map_err(|error| Failure::new(&format!("unable to quote the {name}"), &error))?;
    let option = QuotedOption::new(contract, &quote)
        .ok_or_else(|| Failure::Unsuitable(format!("the {name} has no bid or no ask")))?;
    info!(
        "The {} {name} {} ${:.2} bid, ${:.2} ask, a {:.1}% spread.",
        stock.symbol,
        match quote_source {
            QuoteSource::Live => "is",
            QuoteSource::Average { .. } => "averaged",
        },
        option.bid,
        option.ask,
        option.spread_percent(),
    );

    Ok(option)
}

// Average an option's bid and ask between two times.
async fn fetch_average_quote(
    client: &Client,
    contract: &Contract,
    start: Timestamp,
    end: Timestamp,
) -> Result<Quote, ibapi::Error> {
    // Convert the times to the type that the request takes.
    let convert = |time: Timestamp| {
        SystemTime::try_from(time)
            .map_err(|error: jiff::Error| ibapi::Error::InvalidArgument(error.to_string()))
    };
    let (start, end) = (convert(start)?, convert(end)?);

    // Fetch the quotes, which IBKR averages over each half hour, and average those.
    let history = time::timeout(
        HISTORY_TIMEOUT,
        client
            .historical_data(contract, BarSize::Min30)
            .what_to_show(WhatToShow::BidAsk)
            .trading_hours(TradingHours::Regular)
            .between(start.into(), end.into())
            .fetch(),
    )
    .await
    .map_err(|_| ibapi::Error::Timeout)??;

    Ok(average_quote(&history.bars))
}

// Average the bid and the ask over bars of quotes. IBKR gives each bar's average bid as its open
// and its average ask as its close. Leave out bars without both, and the averages if there are none
// left.
fn average_quote(bars: &[Bar]) -> Quote {
    // Find the bars with both a bid and an ask.
    let bars = bars
        .iter()
        .filter(|bar| bar.open > 0.0_f64 && bar.close >= bar.open)
        .collect::<Vec<_>>();

    // Average each side.
    let mut quote = Quote::default();
    if let Some(count) = u32::try_from(bars.len()).ok().filter(|count| *count > 0) {
        quote.bid = Some(bars.iter().map(|bar| bar.open).sum::<f64>() / f64::from(count));
        quote.ask = Some(bars.iter().map(|bar| bar.close).sum::<f64>() / f64::from(count));
    }
    quote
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
        Failure, QuoteSource, QuotedOption, average_quote, closest_strikes, expirations_in_range,
        option_name, standard_chain, tightest,
    };
    use ibapi::{
        contracts::{Contract, ExpirationDate, Expiry, OptionChain, OptionRight},
        market_data::{historical::Bar, realtime::Quote},
        notices::Notice,
    };
    use jiff::{Timestamp, civil::date};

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

    // Parse a moment.
    fn at(time: &str) -> Timestamp {
        time.parse().unwrap()
    }

    // Build the market's sessions for Wednesday, 2026-11-25, and Friday, 2026-11-27, which closed
    // early after Thanksgiving.
    fn sessions() -> [(Timestamp, Timestamp); 2] {
        [
            (
                at("2026-11-25T09:30:00-05:00"),
                at("2026-11-25T16:00:00-05:00"),
            ),
            (
                at("2026-11-27T09:30:00-05:00"),
                at("2026-11-27T13:00:00-05:00"),
            ),
        ]
    }

    #[test]
    fn choose_live_quotes_only_during_a_session() {
        // Confirm the open is included, the close is excluded, and the quotes otherwise come from
        // the middle of the last session, whether it's a holiday, a weekend, or before the open.
        let source = |now| QuoteSource::from_sessions(&sessions(), at(now));
        let wednesday = Some(QuoteSource::Average {
            start: at("2026-11-25T10:30:00-05:00"),
            end: at("2026-11-25T15:30:00-05:00"),
        });
        let friday = Some(QuoteSource::Average {
            start: at("2026-11-27T10:30:00-05:00"),
            end: at("2026-11-27T12:30:00-05:00"),
        });
        assert_eq!(source("2026-11-25T09:29:59-05:00"), None);
        assert_eq!(source("2026-11-25T09:30:00-05:00"), Some(QuoteSource::Live));
        assert_eq!(source("2026-11-25T15:59:59-05:00"), Some(QuoteSource::Live));
        assert_eq!(source("2026-11-25T16:00:00-05:00"), wednesday);
        assert_eq!(source("2026-11-26T12:00:00-05:00"), wednesday);
        assert_eq!(source("2026-11-27T09:29:59-05:00"), wednesday);
        assert_eq!(source("2026-11-27T12:59:59-05:00"), Some(QuoteSource::Live));
        assert_eq!(source("2026-11-28T12:00:00-05:00"), friday);
        assert_eq!(
            QuoteSource::from_sessions(&[], at("2026-11-28T12:00:00-05:00")),
            None,
        );
    }

    #[test]
    fn count_days_to_expiration_from_the_quotes() {
        // Confirm a screen after midnight uses the date of the session its quotes come from.
        let now = at("2026-12-17T01:00:00-05:00");
        let average = QuoteSource::Average {
            start: at("2026-12-16T10:30:00-05:00"),
            end: at("2026-12-16T15:30:00-05:00"),
        };
        assert_eq!(average.date(now), date(2026, 12, 16));
        assert_eq!(QuoteSource::Live.date(now), date(2026, 12, 17));
    }

    #[test]
    fn explain_averages() {
        // Confirm only averages are explained, in Eastern time.
        let average = QuoteSource::Average {
            start: at("2026-12-16T15:30:00Z"),
            end: at("2026-12-16T20:30:00Z"),
        };
        assert_eq!(QuoteSource::Live.explanation(), None);
        assert_eq!(
            average.explanation().as_deref(),
            Some(
                "The market is closed, so each option's spread is from its average bid and ask \
                 between 10:30 AM and 3:30 PM Eastern on 2026-12-16.",
            ),
        );
    }

    #[test]
    fn average_bars_with_a_bid_and_an_ask() {
        // Confirm bars with no bid, with IBKR's placeholder of -1, and with a crossed market are
        // left out, and nothing is known without any others.
        let bar = |open, close| Bar {
            open,
            close,
            ..Bar::default()
        };
        let unusable = [
            bar(0.0_f64, 9.0_f64),
            bar(-1.0_f64, -1.0_f64),
            bar(9.0_f64, 8.0_f64),
        ];
        let usable = [bar(1.0_f64, 2.0_f64), bar(2.0_f64, 5.0_f64)];
        let quote = average_quote(&[unusable.as_slice(), &usable].concat());
        assert_eq!((quote.bid, quote.ask), (Some(1.5_f64), Some(3.5_f64)));
        let quote = average_quote(&unusable);
        assert_eq!((quote.bid, quote.ask), (None, None));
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
