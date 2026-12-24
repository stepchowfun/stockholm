use crate::{
    SMART_EXCHANGE,
    assessment::{self, Assessment},
    bars::{self, Bar},
    connection,
    market_hours::todays_sell_start,
    options::{self, Failure, QuotedOption},
    value_parsers::{parse_nonnegative_f64, parse_percent},
};
use clap::Args as ClapArgs;
use futures::future::try_join_all;
use ibapi::{
    Client,
    contracts::{Contract, OptionRight, Symbol, TagValue},
    market_data::{MarketDataType, realtime::Quote},
    prelude::{StreamExt, Subscription, SubscriptionItem},
    scanner::{ScannerData, ScannerSubscription},
};
use jiff::Timestamp;
use log::debug;
use std::{error::Error, fmt::Display, io::Write};
use tokio::time::{self, Duration};

// These codes select US stocks on major exchanges, excluding OTC markets, and the IBKR scans that
// rank them by percentage change since the previous close.
const STOCK_INSTRUMENT: &str = "STK";
const MAJOR_US_EXCHANGES: &str = "STK.US.MAJOR";
const GAINERS_SCAN_CODE: &str = "TOP_PERC_GAIN";
const LOSERS_SCAN_CODE: &str = "TOP_PERC_LOSE";

// These scanner filters set the minimum share price, the minimum average daily volume in shares,
// the maximum 13-week implied volatility rank, from 0 to 100, and the minimum average daily option
// volume in contracts.
const MIN_PRICE_FILTER: &str = "priceAbove";
const MIN_AVERAGE_VOLUME_FILTER: &str = "avgVolumeAbove";
const MAX_IV_RANK_FILTER: &str = "ivRank13wBelow";
const MIN_AVERAGE_OPTION_VOLUME_FILTER: &str = "avgOptVolumeAbove";

// This scanner filter keeps only common stock, ruling out ETFs, ETNs, ADRs, REITs, and funds.
const STOCK_TYPE_FILTER: &str = "stkTypes";
const COMMON_STOCK: &str = "inc:CORP";

// This ETF, which tracks the S&P 500, shows how the broader market is moving.
pub const MARKET_SYMBOL: &str = "SPY";

// IBKR returns at most this many rows from a scan.
const MAX_SCAN_ROWS: u16 = 50;

// Scan for this many candidates for each mover wanted, since some are skipped for their options'
// spreads. Looking further would turn up stocks that barely moved.
const CANDIDATES_PER_MOVER: u16 = 3;

// Check this many candidates at once in each direction, to stay within IBKR's limit of 100
// simultaneous market data requests, which the trading bot may share.
const CANDIDATES_PER_BATCH: usize = 5;

// These timeouts bound the waits for scan results, market data snapshots, and a stock's details.
// IBKR completes a snapshot in about 11 seconds.
const SCAN_TIMEOUT: Duration = Duration::from_secs(30);
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);
const DETAILS_TIMEOUT: Duration = Duration::from_secs(30);

// These defaults list five gainers and five losers, excluding penny stocks, thin trading, options
// that are unusually expensive for the stock, thinly traded options, and options with wide spreads.
const DEFAULT_COUNT: u16 = 5;
const DEFAULT_MIN_PRICE: f64 = 10.0_f64;
const DEFAULT_MIN_AVERAGE_VOLUME: u64 = 1_000_000;
const DEFAULT_MAX_IV_RANK: f64 = 80.0_f64;
const DEFAULT_MIN_AVERAGE_OPTION_VOLUME: u64 = 50_000;
const DEFAULT_MAX_OPTION_SPREAD: f64 = 10.0_f64;

// These arguments say how many movers to find in each direction and which stocks qualify.
#[derive(ClapArgs, Clone, Debug, PartialEq)]
pub struct Args {
    /// Number of gainers and of losers to list, at most 50 each.
    #[arg(
        long,
        default_value_t = DEFAULT_COUNT,
        value_parser = clap::value_parser!(u16).range(1..=i64::from(MAX_SCAN_ROWS))
    )]
    pub count: u16,

    /// Minimum share price in dollars.
    #[arg(long, default_value_t = DEFAULT_MIN_PRICE, value_parser = parse_nonnegative_f64)]
    pub min_price: f64,

    /// Minimum average daily volume in shares.
    #[arg(long, default_value_t = DEFAULT_MIN_AVERAGE_VOLUME)]
    pub min_average_volume: u64,

    /// Maximum 13-week implied volatility rank, from 0 to 100. Stocks without listed options have
    /// no rank, so they never qualify.
    #[arg(long, default_value_t = DEFAULT_MAX_IV_RANK, value_parser = parse_percent)]
    pub max_iv_rank: f64,

    /// Minimum average daily option volume in contracts.
    #[arg(long, default_value_t = DEFAULT_MIN_AVERAGE_OPTION_VOLUME)]
    pub min_average_option_volume: u64,

    /// Maximum bid-ask spread, as a percentage of the midpoint, of the option that bets against the
    /// move. That's a put on a gainer or a call on a loser, about a week from expiring and at about
    /// the stock's price.
    #[arg(
        long,
        default_value_t = DEFAULT_MAX_OPTION_SPREAD,
        value_parser = parse_nonnegative_f64
    )]
    pub max_option_spread: f64,

    /// Have an `OpenAI` model research the news behind each move and judge whether the market
    /// overreacted. Needs the `OPENAI_API_KEY` environment variable.
    #[arg(long)]
    pub assess: bool,

    // These arguments configure the model, if the movers are assessed.
    #[command(flatten)]
    pub assessment: assessment::Args,
}

// Supply the command-line defaults to callers that don't parse arguments, such as the trading bot.
impl Default for Args {
    fn default() -> Self {
        Self {
            count: DEFAULT_COUNT,
            min_price: DEFAULT_MIN_PRICE,
            min_average_volume: DEFAULT_MIN_AVERAGE_VOLUME,
            max_iv_rank: DEFAULT_MAX_IV_RANK,
            min_average_option_volume: DEFAULT_MIN_AVERAGE_OPTION_VOLUME,
            max_option_spread: DEFAULT_MAX_OPTION_SPREAD,
            assess: false,
            assessment: assessment::Args::default(),
        }
    }
}

// This result lists the stocks that rose and fell the most since the previous close, each list
// starting with the biggest move.
#[derive(Clone, Debug, PartialEq)]
pub struct Screen {
    // The stocks that rose the most
    pub gainers: Vec<Mover>,

    // The stocks that fell the most
    pub losers: Vec<Mover>,

    // The stocks that moved enough to be listed but were skipped
    pub skipped: Vec<SkippedMover>,

    // How the broader market is moving
    pub market: Market,
}

// This mover is one stock found by the screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Mover {
    // The stock, routed through the smart router so it can be quoted and traded
    pub contract: Contract,

    // A snapshot of its market data
    pub quote: Quote,

    // The option that bets against its move
    pub option: QuotedOption,

    // Its 5-minute bars from today's regular session so far
    pub bars: Vec<Bar>,

    // The company behind it
    pub company: Company,
}

// Derive figures from a mover's market data.
impl Mover {
    // Compute the percentage change from the previous close to the last trade, if both are known.
    pub fn change_percent(&self) -> Option<f64> {
        change_percent(self.quote.close?, self.quote.last?)
    }
}

// This describes the company behind a stock as IBKR lists it, with an empty string for anything
// IBKR leaves out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Company {
    // The company's full name
    pub name: String,

    // Its industry, category, and subcategory, from broadest to narrowest
    pub industry: String,
    pub category: String,
    pub subcategory: String,
}

// This is the trading of an ETF that tracks the broader market.
#[derive(Clone, Debug, PartialEq)]
pub struct Market {
    // The ETF
    pub contract: Contract,

    // A snapshot of its market data
    pub quote: Quote,

    // Its 5-minute bars from today's regular session so far
    pub bars: Vec<Bar>,
}

// Derive figures from the ETF's market data.
impl Market {
    // Compute the percentage change from the previous close to the last trade, if both are known.
    pub fn change_percent(&self) -> Option<f64> {
        change_percent(self.quote.close?, self.quote.last?)
    }
}

// This stock passed the scan, but its market data or the option that bets against its move ruled it
// out.
#[derive(Clone, Debug, PartialEq)]
pub struct SkippedMover {
    // The stock's symbol
    pub symbol: Symbol,

    // Why it was skipped
    pub reason: String,
}

// Connect to IB Gateway, screen the market once, and print the movers, along with an assessment
// of each one if asked.
pub async fn run(ib_address: &str, ib_client_id: i32, args: &Args) -> Result<(), Box<dyn Error>> {
    // Set up the OpenAI client first, so a missing API key fails before the screen runs.
    let openai = if args.assess {
        Some(assessment::client()?)
    } else {
        None
    };

    // Connect once, since a screen is a one-off request rather than a long-running session.
    let client = time::timeout(
        connection::CONNECT_TIMEOUT,
        Client::connect(ib_address, ib_client_id),
    )
    .await
    .map_err(|_| {
        format!(
            "Connection to Interactive Brokers Gateway timed out after {} seconds",
            connection::CONNECT_TIMEOUT.as_secs(),
        )
    })??;

    // Fall back to the last recorded quotes while the market is closed. Live quotes still take
    // precedence whenever they're available.
    client
        .switch_market_data_type(MarketDataType::Frozen)
        .await?;

    // Screen the market and print both lists, along with the stocks skipped.
    let screen = screen(&client, args)
        .await
        .map_err(|error| error as Box<dyn Error>)?;
    print!(
        "{}\n{}\n{}",
        format_movers("Biggest gainers since the previous close:", &screen.gainers),
        format_movers("Biggest losers since the previous close:", &screen.losers),
        format_skipped(&screen.skipped),
    );

    // Assess every mover at once, if asked, after showing the lists, since the research is slow.
    if let Some(openai) = openai {
        let sell_at = todays_sell_start(&client, Timestamp::now()).await?;
        std::io::stdout().flush()?;
        let movers = screen.gainers.iter().chain(&screen.losers);
        let assessments = assessment::assess_all(
            &openai,
            &args.assessment,
            movers.clone(),
            &screen.market,
            sell_at.datetime(),
        )
        .await;
        print!("\n{}", format_assessments(movers.zip(assessments)));
    }

    Ok(())
}

// Find the stocks that rose and fell the most since the previous close among those that qualify
// under the arguments, along with a snapshot of each one's market data, its bars so far today, and
// the option that bets against its move. Also find how the broader market is moving.
pub async fn screen(client: &Client, args: &Args) -> Result<Screen, Box<dyn Error + Send + Sync>> {
    // Run both scans at once.
    let (gainers, losers) = tokio::try_join!(
        scan(client, GAINERS_SCAN_CODE, args),
        scan(client, LOSERS_SCAN_CODE, args),
    )?;

    // Keep the biggest movers in each direction whose options qualify. If IBKR doesn't answer for
    // one of them, the whole screen fails, rather than a lower-ranked stock taking its place.
    let count = usize::from(args.count);
    let check =
        |right| move |contract| check_candidate(client, contract, right, args.max_option_spread);
    let ((gainers, skipped_gainers), (losers, skipped_losers), market) = tokio::try_join!(
        select_movers(gainers, count, check(OptionRight::Put)),
        select_movers(losers, count, check(OptionRight::Call)),
        market(client),
    )?;

    Ok(Screen {
        gainers,
        losers,
        skipped: [skipped_gainers, skipped_losers].concat(),
        market,
    })
}

// Snapshot the market data of the ETF that tracks the broader market, and fetch its bars so far
// today.
async fn market(client: &Client) -> Result<Market, String> {
    let contract = Contract::stock(MARKET_SYMBOL).build();
    let unable = |reason| format!("unable to check {MARKET_SYMBOL}: {reason}");
    let (ticks, bars) = tokio::try_join!(
        async {
            client
                .market_data(&contract)
                .fetch_snapshot(SNAPSHOT_TIMEOUT)
                .await
                .map_err(|error| unable(format!("unable to quote it: {error}")))
        },
        async {
            bars::todays_bars(client, &contract, Timestamp::now())
                .await
                .map_err(
                    |(Failure::Unsuitable(reason) | Failure::Unanswered(reason))| unable(reason),
                )
        },
    )?;

    Ok(Market {
        contract,
        quote: Quote::from_ticks(&ticks),
        bars,
    })
}

// Run one IBKR scan and return the stocks it ranks highest, in rank order.
async fn scan(
    client: &Client,
    scan_code: &str,
    args: &Args,
) -> Result<Vec<Contract>, Box<dyn Error + Send + Sync>> {
    // Take the first batch of results. Dropping the subscription afterward cancels the scan.
    let mut results = client
        .scanner_subscription(&scanner_subscription(scan_code, args))
        .await?;
    let mut rows = time::timeout(SCAN_TIMEOUT, first_batch(&mut results, scan_code))
        .await
        .map_err(|_| {
            format!(
                "The {scan_code} scan returned no results within {} seconds.",
                SCAN_TIMEOUT.as_secs(),
            )
        })??;

    // Route each stock through the smart router so it can be quoted and traded.
    rows.sort_by_key(|row| row.rank);
    Ok(rows
        .into_iter()
        .map(|row| {
            let mut contract = row.contract;
            contract.exchange = SMART_EXCHANGE.into();
            contract
        })
        .collect())
}

// Describe a scan of US common stocks on major exchanges that qualify under the arguments.
fn scanner_subscription(scan_code: &str, args: &Args) -> ScannerSubscription {
    let mut subscription = ScannerSubscription::new(STOCK_INSTRUMENT, scan_code);
    subscription.location_code = Some(MAJOR_US_EXCHANGES.to_owned());
    subscription.number_of_rows = Some(
        args.count
            .saturating_mul(CANDIDATES_PER_MOVER)
            .min(MAX_SCAN_ROWS),
    );
    subscription.filter_options = vec![
        TagValue {
            tag: MIN_PRICE_FILTER.to_owned(),
            value: args.min_price.to_string(),
        },
        TagValue {
            tag: MIN_AVERAGE_VOLUME_FILTER.to_owned(),
            value: args.min_average_volume.to_string(),
        },
        TagValue {
            tag: MAX_IV_RANK_FILTER.to_owned(),
            value: args.max_iv_rank.to_string(),
        },
        TagValue {
            tag: MIN_AVERAGE_OPTION_VOLUME_FILTER.to_owned(),
            value: args.min_average_option_volume.to_string(),
        },
        TagValue {
            tag: STOCK_TYPE_FILTER.to_owned(),
            value: COMMON_STOCK.to_owned(),
        },
    ];
    subscription
}

// Wait for a scan's first batch of results. Each batch is the whole list, and a scan that no stock
// passes sends an empty one after a notice saying so.
async fn first_batch(
    results: &mut Subscription<Vec<ScannerData>>,
    scan_code: &str,
) -> Result<Vec<ScannerData>, Box<dyn Error + Send + Sync>> {
    while let Some(item) = results.next().await {
        match item? {
            SubscriptionItem::Data(rows) => return Ok(rows),
            SubscriptionItem::Notice(notice) => {
                debug!("Notice from the {scan_code} scan: {notice}");
            }
            SubscriptionItem::Gap(_) => {}
        }
    }

    Err(format!("The {scan_code} scan ended without results.").into())
}

// Check candidates in rank order, a batch at a time, until enough qualify. Return those, along with
// every one that didn't, or the first error that kept a candidate from being checked.
async fn select_movers<E, F: Future<Output = Result<Result<Mover, SkippedMover>, E>>>(
    candidates: Vec<Contract>,
    count: usize,
    check: impl Fn(Contract) -> F,
) -> Result<(Vec<Mover>, Vec<SkippedMover>), E> {
    // Stop as soon as a batch brings the number of movers up to the count.
    let mut movers = Vec::new();
    let mut skipped = Vec::new();
    let mut candidates = candidates.into_iter();
    while movers.len() < count {
        let batch = candidates
            .by_ref()
            .take(CANDIDATES_PER_BATCH)
            .collect::<Vec<_>>();
        if batch.is_empty() {
            break;
        }
        for result in try_join_all(batch.into_iter().map(&check)).await? {
            match result {
                Ok(mover) => movers.push(mover),
                Err(skip) => skipped.push(skip),
            }
        }
    }

    // Drop the lowest-ranked movers if the last batch brought too many.
    movers.truncate(count);
    Ok((movers, skipped))
}

// Snapshot a candidate's market data and check that the option that bets against its move has a
// tight enough spread. If IBKR doesn't answer, say why instead of skipping the candidate.
async fn check_candidate(
    client: &Client,
    contract: Contract,
    right: OptionRight,
    max_option_spread: f64,
) -> Result<Result<Mover, SkippedMover>, String> {
    match find_mover(client, &contract, right, max_option_spread).await {
        Ok(mover) => Ok(Ok(mover)),
        Err(Failure::Unsuitable(reason)) => Ok(Err(SkippedMover {
            symbol: contract.symbol,
            reason,
        })),
        Err(Failure::Unanswered(reason)) => {
            Err(format!("unable to check {}: {reason}", contract.symbol))
        }
    }
}

// Snapshot a stock's market data, find the option that bets against its move, requiring a tight
// enough spread, and fetch the stock's bars so far today and the company behind it.
async fn find_mover(
    client: &Client,
    contract: &Contract,
    right: OptionRight,
    max_option_spread: f64,
) -> Result<Mover, Failure> {
    // Snapshot the stock's market data, since choosing a strike takes its price.
    let ticks = client
        .market_data(contract)
        .fetch_snapshot(SNAPSHOT_TIMEOUT)
        .await
        .map_err(|error| Failure::new("unable to quote it", &error))?;
    let quote = Quote::from_ticks(&ticks);
    let price = quote
        .last
        .ok_or_else(|| Failure::Unsuitable("its price is unknown".to_owned()))?;

    // Find the option and check its spread.
    let option = options::find_option(client, contract, price, right).await?;
    let option = require_tight_spread(option, max_option_spread).map_err(Failure::Unsuitable)?;

    // Fetch the bars and the company last, since they're only needed for the movers that qualify.
    let (bars, company) = tokio::try_join!(
        bars::todays_bars(client, contract, Timestamp::now()),
        company(client, contract),
    )?;

    Ok(Mover {
        contract: contract.clone(),
        quote,
        option,
        bars,
        company,
    })
}

// Look up the name and industry of the company behind a stock. If IBKR finds no details for it,
// they're all unknown.
async fn company(client: &Client, contract: &Contract) -> Result<Company, Failure> {
    let details = time::timeout(DETAILS_TIMEOUT, client.contract_details(contract).fetch())
        .await
        .map_err(|_| {
            Failure::Unanswered(format!(
                "its details didn't arrive within {} seconds",
                DETAILS_TIMEOUT.as_secs(),
            ))
        })?
        .map_err(|error| Failure::new("unable to look up its details", &error))?;

    Ok(details
        .into_iter()
        .next()
        .map_or_else(Company::default, |details| Company {
            name: details.long_name,
            industry: details.industry,
            category: details.category,
            subcategory: details.subcategory,
        }))
}

// Accept an option if its spread is at most the maximum, or say how wide it is.
fn require_tight_spread(
    option: QuotedOption,
    max_option_spread: f64,
) -> Result<QuotedOption, String> {
    let spread = option.spread_percent();
    if spread <= max_option_spread {
        Ok(option)
    } else {
        Err(format!(
            "the {} has a {spread:.1}% spread, over the {max_option_spread}% maximum",
            option.name(),
        ))
    }
}

// Format a list of movers as a table under a heading, with a dash for each unknown figure.
fn format_movers(heading: &str, movers: &[Mover]) -> String {
    // Say so when no stock qualified rather than printing an empty table.
    let mut lines = vec![heading.to_owned()];
    if movers.is_empty() {
        lines.push("  None".to_owned());
    } else {
        // Print one row per mover under aligned column headings.
        let figure = |value: Option<String>| value.unwrap_or_else(|| "-".to_owned());
        lines.push(format!(
            "  {:<8} {:>10} {:>12} {:>9} {:>14}  {:<22} {:>7}",
            "Symbol",
            "Last",
            "Prev. close",
            "Change",
            "Volume",
            "Option",
            "Spread",
        ));
        for mover in movers {
            let price = |price: Option<f64>| figure(price.map(|price| format!("{price:.2}")));
            lines.push(format!(
                "  {:<8} {:>10} {:>12} {:>9} {:>14}  {:<22} {:>7}",
                mover.contract.symbol.to_string(),
                price(mover.quote.last),
                price(mover.quote.close),
                figure(
                    mover
                        .change_percent()
                        .map(|change| format!("{change:+.2}%")),
                ),
                figure(mover.quote.volume.map(|volume| format!("{volume:.0}"))),
                mover.option.name(),
                format!("{:.1}%", mover.option.spread_percent()),
            ));
        }
    }

    lines.join("\n") + "\n"
}

// Compute the percentage change from a previous close to a later price.
fn change_percent(previous_close: f64, price: f64) -> Option<f64> {
    (previous_close > 0.0_f64).then(|| (price / previous_close - 1.0_f64) * 100.0_f64)
}

// Format the stocks skipped, each with why.
fn format_skipped(skipped: &[SkippedMover]) -> String {
    let mut lines = vec!["Skipped:".to_owned()];
    if skipped.is_empty() {
        lines.push("  None".to_owned());
    }
    for skip in skipped {
        lines.push(format!("  {}: {}", skip.symbol, skip.reason));
    }

    lines.join("\n") + "\n"
}

// Format each mover's assessment, or why it failed, with its confidence, price target, and
// the sources the model relied on. Every line of an explanation is indented under its stock, in
// case the model wrote more than one.
fn format_assessments<'a, E: Display>(
    assessments: impl IntoIterator<Item = (&'a Mover, Result<Assessment, E>)>,
) -> String {
    let mut lines = vec!["Assessments:".to_owned()];
    for (mover, assessment) in assessments {
        let symbol = &mover.contract.symbol;
        match assessment {
            Ok(assessment) => {
                lines.push(format!(
                    "  {symbol}: {} ({} confidence, price target: ${:.2})",
                    assessment.verdict,
                    assessment.confidence,
                    assessment.price_target,
                ));
                lines.extend(assessment.explanation.lines().map(|line| {
                    if line.is_empty() {
                        String::new()
                    } else {
                        format!("    {line}")
                    }
                }));
                if !assessment.sources.is_empty() {
                    lines.push("    Sources:".to_owned());
                    for source in assessment.sources {
                        lines.push(format!("      {source}"));
                    }
                }
            }
            Err(error) => lines.push(format!("  {symbol}: assessment failed: {error}")),
        }
    }

    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::{
        Args, Company, Mover, SkippedMover, change_percent, format_assessments, format_movers,
        format_skipped, require_tight_spread, scanner_subscription, select_movers,
    };
    use crate::{
        assessment::{Assessment, Confidence, Verdict},
        options::tests::quoted_put,
    };
    use clap::Parser;
    use ibapi::{
        contracts::{Contract, TagValue},
        market_data::realtime::Quote,
    };
    use std::{
        cell::{Cell, RefCell},
        convert::Infallible,
        future::ready,
    };

    // This parser exposes the screener arguments for focused tests.
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }

    // Build a mover with the given market data, leaving the rest of its quote unknown.
    fn mover(symbol: &str, last: Option<f64>, close: Option<f64>, volume: Option<f64>) -> Mover {
        let mut quote = Quote::default();
        quote.last = last;
        quote.close = close;
        quote.volume = volume;
        Mover {
            contract: Contract::stock(symbol).build(),
            quote,
            option: quoted_put(symbol, 1.9_f64, 2.1_f64),
            bars: Vec::new(),
            company: Company::default(),
        }
    }

    #[test]
    fn default_args() {
        // Confirm the command line and the bot get the same defaults.
        let cli = TestCli::try_parse_from(["screen"]).unwrap();

        assert_eq!(cli.args, Args::default());
        assert_eq!(cli.args.count, 5);
        assert!((cli.args.min_price - 10.0_f64).abs() < f64::EPSILON);
        assert_eq!(cli.args.min_average_volume, 1_000_000);
        assert!((cli.args.max_iv_rank - 80.0_f64).abs() < f64::EPSILON);
        assert_eq!(cli.args.min_average_option_volume, 50_000);
        assert!((cli.args.max_option_spread - 10.0_f64).abs() < f64::EPSILON);
        assert!(!cli.args.assess);
    }

    #[test]
    fn validate_args() {
        // Confirm the count must fit in one scan, the price, option volume, and option spread can't
        // be negative, and the IV rank is from 0 to 100.
        let cli = TestCli::try_parse_from([
            "screen",
            "--count",
            "50",
            "--min-price",
            "0",
            "--min-average-volume",
            "0",
            "--max-iv-rank",
            "100",
            "--min-average-option-volume",
            "0",
            "--max-option-spread",
            "200",
        ])
        .unwrap();

        assert_eq!(cli.args.count, 50);
        assert!((cli.args.max_iv_rank - 100.0_f64).abs() < f64::EPSILON);
        assert_eq!(cli.args.min_average_option_volume, 0);
        assert!((cli.args.max_option_spread - 200.0_f64).abs() < f64::EPSILON);
        assert!(TestCli::try_parse_from(["screen", "--count", "0"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--count", "51"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--min-price", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--min-average-volume", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--max-iv-rank", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--max-iv-rank", "101"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--min-average-option-volume", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--max-option-spread", "-1"]).is_err());
    }

    #[test]
    fn scan_common_stock_on_major_us_exchanges_with_filters() {
        // Confirm the scan covers common stock on major US exchanges and applies the arguments as
        // filters.
        let subscription = scanner_subscription(
            "TOP_PERC_GAIN",
            &Args {
                count: 7,
                min_price: 12.5_f64,
                min_average_volume: 2_000_000,
                max_iv_rank: 35.5_f64,
                min_average_option_volume: 2_500,
                ..Args::default()
            },
        );

        assert_eq!(subscription.instrument, "STK");
        assert_eq!(subscription.scan_code, "TOP_PERC_GAIN");
        assert_eq!(subscription.location_code.as_deref(), Some("STK.US.MAJOR"));
        assert_eq!(subscription.number_of_rows, Some(21));
        assert_eq!(
            subscription.filter_options,
            vec![
                TagValue {
                    tag: "priceAbove".to_owned(),
                    value: "12.5".to_owned(),
                },
                TagValue {
                    tag: "avgVolumeAbove".to_owned(),
                    value: "2000000".to_owned(),
                },
                TagValue {
                    tag: "ivRank13wBelow".to_owned(),
                    value: "35.5".to_owned(),
                },
                TagValue {
                    tag: "avgOptVolumeAbove".to_owned(),
                    value: "2500".to_owned(),
                },
                TagValue {
                    tag: "stkTypes".to_owned(),
                    value: "inc:CORP".to_owned(),
                },
            ],
        );
    }

    #[test]
    fn scan_for_at_most_as_many_candidates_as_ibkr_returns() {
        // Confirm the extra candidates don't push a scan past IBKR's limit.
        let subscription = scanner_subscription(
            "TOP_PERC_GAIN",
            &Args {
                count: 50,
                ..Args::default()
            },
        );

        assert_eq!(subscription.number_of_rows, Some(50));
    }

    #[tokio::test]
    async fn select_movers_in_rank_order_until_enough_qualify() {
        // Offer 12 candidates, of which the first 3 don't qualify, recording which are checked.
        let candidates = (0_i32..12_i32)
            .map(|rank| Contract::stock(format!("S{rank}")).build())
            .collect::<Vec<_>>();
        let checked = RefCell::new(Vec::new());
        let check = |contract: Contract| {
            let symbol = contract.symbol.to_string();
            checked.borrow_mut().push(symbol.clone());
            ready(Ok::<_, Infallible>(
                if ["S0", "S1", "S2"].contains(&symbol.as_str()) {
                    Err(SkippedMover {
                        symbol: contract.symbol,
                        reason: "too wide".to_owned(),
                    })
                } else {
                    Ok(mover(&symbol, None, None, None))
                },
            ))
        };
        let (movers, skipped) = select_movers(candidates.clone(), 3, check).await.unwrap();

        // Confirm the highest-ranked candidates that qualify are kept, the rest of the second batch
        // is dropped without being called skipped, and the third batch isn't checked.
        assert_eq!(
            movers
                .iter()
                .map(|mover| mover.contract.symbol.as_str())
                .collect::<Vec<_>>(),
            ["S3", "S4", "S5"],
        );
        assert_eq!(
            skipped
                .iter()
                .map(|skip| skip.symbol.as_str())
                .collect::<Vec<_>>(),
            ["S0", "S1", "S2"],
        );
        assert_eq!(checked.borrow().len(), 10);

        // Confirm a shorter list is returned when the candidates run out.
        let (movers, skipped) = select_movers(candidates, 50, check).await.unwrap();
        assert_eq!((movers.len(), skipped.len()), (9, 3));
    }

    #[tokio::test]
    async fn stop_selecting_movers_when_a_check_fails() {
        // Offer 12 candidates and get no answer for the 7th, counting how many are checked.
        let candidates = (0_i32..12_i32)
            .map(|rank| Contract::stock(format!("S{rank}")).build())
            .collect::<Vec<_>>();
        let checked = Cell::new(0_i32);
        let check = |contract: Contract| {
            checked.set(checked.get() + 1_i32);
            let symbol = contract.symbol.to_string();
            ready(if symbol == "S6" {
                Err("timed out")
            } else {
                Ok(Ok(mover(&symbol, None, None, None)))
            })
        };

        // Confirm the error is returned instead of the movers found so far, and the third batch
        // isn't checked.
        assert_eq!(select_movers(candidates, 50, check).await, Err("timed out"));
        assert_eq!(checked.get(), 10_i32);
    }

    #[test]
    fn skip_wide_spreads() {
        // Confirm a spread at the maximum is accepted and a wider one is described.
        let option = quoted_put("NVDA", 3.0_f64, 5.0_f64);
        assert_eq!(
            require_tight_spread(option.clone(), 50.0_f64),
            Ok(option.clone()),
        );
        assert_eq!(
            require_tight_spread(option, 12.5_f64),
            Err("the 2026-12-18 $110 put has a 50.0% spread, over the 12.5% maximum".to_owned()),
        );
    }

    #[test]
    fn format_movers_as_a_table() {
        // Confirm figures are aligned, signed, and dashed when unknown.
        let movers = [
            mover(
                "NVDA",
                Some(112.0_f64),
                Some(100.0_f64),
                Some(1_234_567.0_f64),
            ),
            Mover {
                contract: Contract::stock("AAPL").build(),
                quote: Quote::default(),
                option: quoted_put("AAPL", 1.0_f64, 3.0_f64),
                bars: Vec::new(),
                company: Company::default(),
            },
        ];

        assert_eq!(
            format_movers("Gainers:", &movers),
            concat!(
                "Gainers:\n",
                "  Symbol         Last  Prev. close    Change         Volume",
                "  Option                  Spread\n",
                "  NVDA         112.00       100.00   +12.00%        1234567",
                "  2026-12-18 $110 put      10.0%\n",
                "  AAPL              -            -         -              -",
                "  2026-12-18 $110 put     100.0%\n",
            ),
        );
        assert_eq!(format_movers("Losers:", &[]), "Losers:\n  None\n");
    }

    #[test]
    fn compute_change_from_previous_close() {
        // Confirm gains and losses are percentages and an unusable close gives no change.
        assert!((change_percent(100.0_f64, 112.0_f64).unwrap() - 12.0_f64).abs() < 1e-9_f64);
        assert!((change_percent(50.0_f64, 45.0_f64).unwrap() + 10.0_f64).abs() < 1e-9_f64);
        assert!(change_percent(0.0_f64, 45.0_f64).is_none());
        assert!(
            mover("AAPL", None, Some(100.0_f64), None)
                .change_percent()
                .is_none(),
        );
        assert!(
            mover("AAPL", Some(100.0_f64), None, None)
                .change_percent()
                .is_none(),
        );
    }

    #[test]
    fn format_skipped_movers() {
        // Confirm each skipped stock is listed with why, and an empty list says so.
        let skipped = [SkippedMover {
            symbol: "SLS".into(),
            reason: "no options expire 4 to 11 days out".to_owned(),
        }];

        assert_eq!(
            format_skipped(&skipped),
            "Skipped:\n  SLS: no options expire 4 to 11 days out\n",
        );
        assert_eq!(format_skipped(&[]), "Skipped:\n  None\n");
    }

    #[test]
    fn format_assessments_with_sources_and_failures() {
        // Confirm each verdict is listed with its explanation and sources, and a failure with why.
        let mover = |symbol| Mover {
            contract: Contract::stock(symbol).build(),
            quote: Quote::default(),
            option: quoted_put(symbol, 1.9_f64, 2.1_f64),
            bars: Vec::new(),
            company: Company::default(),
        };
        let (gainer, loser, unknown) = (mover("NVDA"), mover("AAPL"), mover("MSFT"));

        assert_eq!(
            format_assessments([
                (
                    &gainer,
                    Ok(Assessment {
                        verdict: Verdict::Overreacted,
                        confidence: Confidence::High,
                        explanation: "The guidance was in line.".to_owned(),
                        price_target: 140.25_f64,
                        sources: vec!["https://a.example".to_owned()],
                    }),
                ),
                (
                    &loser,
                    Ok(Assessment {
                        verdict: Verdict::DidNotOverreact,
                        confidence: Confidence::Low,
                        explanation: "Earnings missed badly.\n\nGuidance was cut.".to_owned(),
                        price_target: 180.0_f64,
                        sources: vec![],
                    }),
                ),
                (&unknown, Err("timed out")),
            ]),
            concat!(
                "Assessments:\n",
                "  NVDA: overreacted (high confidence, price target: $140.25)\n",
                "    The guidance was in line.\n",
                "    Sources:\n",
                "      https://a.example\n",
                "  AAPL: did not overreact (low confidence, price target: $180.00)\n",
                "    Earnings missed badly.\n",
                "\n",
                "    Guidance was cut.\n",
                "  MSFT: assessment failed: timed out\n",
            ),
        );
    }
}
