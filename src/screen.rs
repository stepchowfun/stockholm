use crate::{
    SMART_EXCHANGE,
    assessment::{self, Assessment},
    connection,
    value_parsers::{parse_nonnegative_f64, parse_percent},
};
use clap::Args as ClapArgs;
use futures::future::join_all;
use ibapi::{
    Client,
    contracts::{Contract, TagValue},
    market_data::{MarketDataType, realtime::Quote},
    prelude::{StreamExt, Subscription, SubscriptionItem},
    scanner::{ScannerData, ScannerSubscription},
};
use log::{debug, warn};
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

// IBKR returns at most this many rows from a scan.
const MAX_SCAN_ROWS: u16 = 50;

// These timeouts bound the waits for scan results and market data snapshots. IBKR completes a
// snapshot within 11 seconds.
const SCAN_TIMEOUT: Duration = Duration::from_secs(30);
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);

// These defaults list five gainers and five losers, excluding penny stocks, thin trading, options
// that are expensive for the stock, and thinly traded options.
const DEFAULT_COUNT: u16 = 5;
const DEFAULT_MIN_PRICE: f64 = 10.0_f64;
const DEFAULT_MIN_AVERAGE_VOLUME: u64 = 1_000_000;
const DEFAULT_MAX_IV_RANK: f64 = 40.0_f64;
const DEFAULT_MIN_AVERAGE_OPTION_VOLUME: u64 = 10_000;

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
}

// This mover is one stock found by the screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Mover {
    // The stock, routed through the smart router so it can be quoted and traded
    pub contract: Contract,

    // A snapshot of its market data, or `None` if IBKR didn't provide one
    pub quote: Option<Quote>,
}

// Derive figures from a mover's market data.
impl Mover {
    // Compute the percentage change from the previous close to the last trade, if both are known.
    pub fn change_percent(&self) -> Option<f64> {
        let quote = self.quote.as_ref()?;
        change_percent(quote.close?, quote.last?)
    }
}

// Connect to IB Gateway, screen the market once, and print the movers, along with an assessment
// of each one if asked.
pub async fn run(address: &str, client_id: i32, args: &Args) -> Result<(), Box<dyn Error>> {
    // Set up the OpenAI client first, so a missing API key fails before the screen runs.
    let openai = if args.assess {
        Some(assessment::client()?)
    } else {
        None
    };

    // Connect once, since a screen is a one-off request rather than a long-running session.
    let client = time::timeout(
        connection::CONNECT_TIMEOUT,
        Client::connect(address, client_id),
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

    // Screen the market and print both lists.
    let screen = screen(&client, args)
        .await
        .map_err(|error| error as Box<dyn Error>)?;
    print!(
        "{}\n{}",
        format_movers("Biggest gainers since the previous close:", &screen.gainers),
        format_movers("Biggest losers since the previous close:", &screen.losers),
    );

    // Assess every mover at once, if asked, after showing the lists, since the research is slow.
    if let Some(openai) = openai {
        std::io::stdout().flush()?;
        let movers = screen.gainers.iter().chain(&screen.losers);
        let assessments = assessment::assess_all(&openai, &args.assessment, movers.clone()).await;
        print!("\n{}", format_assessments(movers.zip(assessments)));
    }

    Ok(())
}

// Find the stocks that rose and fell the most since the previous close among those that qualify
// under the arguments, along with a snapshot of each one's market data.
pub async fn screen(client: &Client, args: &Args) -> Result<Screen, Box<dyn Error + Send + Sync>> {
    // Run both scans at once.
    let (gainers, losers) = tokio::try_join!(
        scan(client, GAINERS_SCAN_CODE, args),
        scan(client, LOSERS_SCAN_CODE, args),
    )?;

    // Snapshot every mover's market data at once.
    let (gainers, losers) =
        tokio::join!(snapshot_all(client, gainers), snapshot_all(client, losers));

    Ok(Screen { gainers, losers })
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
    subscription.number_of_rows = Some(args.count);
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

// Snapshot the market data of several stocks at once, keeping their order.
async fn snapshot_all(client: &Client, contracts: Vec<Contract>) -> Vec<Mover> {
    join_all(
        contracts
            .into_iter()
            .map(|contract| snapshot(client, contract)),
    )
    .await
}

// Snapshot one stock's market data. The stock passed the scan either way, so a failure is only
// logged.
async fn snapshot(client: &Client, contract: Contract) -> Mover {
    let quote = match client
        .market_data(&contract)
        .fetch_snapshot(SNAPSHOT_TIMEOUT)
        .await
    {
        Ok(ticks) => Some(Quote::from_ticks(&ticks)),
        Err(error) => {
            warn!(
                "Unable to snapshot market data for {}: {error}",
                contract.symbol,
            );
            None
        }
    };

    Mover { contract, quote }
}

// Compute the percentage change from a previous close to a later price.
fn change_percent(previous_close: f64, price: f64) -> Option<f64> {
    (previous_close > 0.0_f64).then(|| (price / previous_close - 1.0_f64) * 100.0_f64)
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
            "  {:<8} {:>10} {:>12} {:>9} {:>14}",
            "Symbol",
            "Last",
            "Prev. close",
            "Change",
            "Volume",
        ));
        for mover in movers {
            let quote = mover.quote.as_ref();
            let price = |price: Option<f64>| figure(price.map(|price| format!("{price:.2}")));
            lines.push(format!(
                "  {:<8} {:>10} {:>12} {:>9} {:>14}",
                mover.contract.symbol.to_string(),
                price(quote.and_then(|quote| quote.last)),
                price(quote.and_then(|quote| quote.close)),
                figure(
                    mover
                        .change_percent()
                        .map(|change| format!("{change:+.2}%")),
                ),
                figure(
                    quote
                        .and_then(|quote| quote.volume)
                        .map(|volume| format!("{volume:.0}")),
                ),
            ));
        }
    }

    lines.join("\n") + "\n"
}

// Format each mover's assessment, or why it failed, with its confidence, closing price target, and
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
                    "  {symbol}: {} ({} confidence, closing price target: ${:.2})",
                    assessment.verdict,
                    assessment.confidence,
                    assessment.closing_price_target,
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
        Args, Mover, change_percent, format_assessments, format_movers, scanner_subscription,
    };
    use crate::assessment::{Assessment, Confidence, Verdict};
    use clap::Parser;
    use ibapi::{
        contracts::{Contract, TagValue},
        market_data::realtime::Quote,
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
            quote: Some(quote),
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
        assert!((cli.args.max_iv_rank - 40.0_f64).abs() < f64::EPSILON);
        assert_eq!(cli.args.min_average_option_volume, 10_000);
        assert!(!cli.args.assess);
    }

    #[test]
    fn validate_args() {
        // Confirm the count must fit in one scan, the price and option volume can't be negative,
        // and the IV rank is from 0 to 100.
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
        ])
        .unwrap();

        assert_eq!(cli.args.count, 50);
        assert!((cli.args.max_iv_rank - 100.0_f64).abs() < f64::EPSILON);
        assert_eq!(cli.args.min_average_option_volume, 0);
        assert!(TestCli::try_parse_from(["screen", "--count", "0"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--count", "51"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--min-price", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--min-average-volume", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--max-iv-rank", "-1"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--max-iv-rank", "101"]).is_err());
        assert!(TestCli::try_parse_from(["screen", "--min-average-option-volume", "-1"]).is_err());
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
        assert_eq!(subscription.number_of_rows, Some(7));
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
                quote: None,
            },
        ];

        assert_eq!(
            format_movers("Gainers:", &movers),
            concat!(
                "Gainers:\n",
                "  Symbol         Last  Prev. close    Change         Volume\n",
                "  NVDA         112.00       100.00   +12.00%        1234567\n",
                "  AAPL              -            -         -              -\n",
            ),
        );
        assert_eq!(format_movers("Losers:", &[]), "Losers:\n  None\n");
    }

    #[test]
    fn format_assessments_with_sources_and_failures() {
        // Confirm each verdict is listed with its explanation and sources, and a failure with why.
        let mover = |symbol| Mover {
            contract: Contract::stock(symbol).build(),
            quote: None,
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
                        closing_price_target: 140.25_f64,
                        sources: vec!["https://a.example".to_owned()],
                    }),
                ),
                (
                    &loser,
                    Ok(Assessment {
                        verdict: Verdict::DidNotOverreact,
                        confidence: Confidence::Low,
                        explanation: "Earnings missed badly.\n\nGuidance was cut.".to_owned(),
                        closing_price_target: 180.0_f64,
                        sources: vec![],
                    }),
                ),
                (&unknown, Err("timed out")),
            ]),
            concat!(
                "Assessments:\n",
                "  NVDA: overreacted (high confidence, closing price target: $140.25)\n",
                "    The guidance was in line.\n",
                "    Sources:\n",
                "      https://a.example\n",
                "  AAPL: did not overreact (low confidence, closing price target: $180.00)\n",
                "    Earnings missed badly.\n",
                "\n",
                "    Guidance was cut.\n",
                "  MSFT: assessment failed: timed out\n",
            ),
        );
    }
}
