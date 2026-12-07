use crate::{
    DEFAULT_SYMBOL,
    infer::{OutcomeProbabilities, Predictor},
    market_data::{BAR_SECONDS, Bar as MarketBar, load_bars},
    run::{LIQUIDATION_END_TIME, LIQUIDATION_START_TIME},
    train::{
        INPUTS, MARKET_CLOSE_TIME, MARKET_OPEN_TIME, MAXIMUM_DECREASE, TARGET_INCREASE, model_price,
    },
    volatility::VolatilityEstimator,
};
use clap::{Args as ClapArgs, ValueEnum};
use log::info;
use rayon::prelude::*;
use std::{error::Error, path::PathBuf, sync::Mutex};
use time::OffsetDateTime;
use time_tz::{OffsetDateTimeExt, timezones::db::america::NEW_YORK};

// This convention annualizes statistics calculated from one return per trading day.
const TRADING_DAYS_PER_YEAR: f64 = 252.0_f64;

// These strategies can be evaluated by a backtest.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum Strategy {
    BuyAndHold,
    MarketMaker,
    MarketMakerGrid,
    NeuralNet,
}

// These units express the market-maker's buy discounts and sell markups.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum QuoteUnit {
    /// Percentages of the latest close.
    Percent,
    /// Multiples of the forecast standard deviation of one-minute log returns.
    Volatility,
}

// These arguments configure a backtest run.
#[derive(ClapArgs)]
pub struct Args {
    /// Trading strategy to evaluate. Required for every backtest.
    #[arg(long, value_enum)]
    strategy: Strategy,

    /// Massive minute-aggregate files (`.csv` or `.csv.gz`), one per trading day.
    #[arg(long, required = true, num_args = 1..)]
    data_paths: Vec<PathBuf>,

    /// Ticker whose bars are simulated.
    #[arg(long, default_value = DEFAULT_SYMBOL)]
    symbol: String,

    /// Starting cash used by every strategy.
    #[arg(long, default_value_t = 1_000_000.0, value_parser = parse_positive_f64)]
    initial_cash: f64,

    /// Maximum total shares filled per bar. Used by market-maker and model strategies.
    #[arg(long, default_value_t = 1_000.0, value_parser = parse_positive_f64)]
    bar_volume_limit: f64,

    /// Buy-order lifetime in elapsed timestamp seconds. Ignored by other strategies.
    #[arg(long, default_value_t = 3_600)]
    buy_ttl: u64,

    /// Sell-order lifetime in elapsed timestamp seconds. Ignored by other strategies.
    #[arg(long, default_value_t = 14_400)]
    sell_ttl: u64,

    /// Unit of the market-maker's discounts and markups. Ignored by other strategies.
    #[arg(long, value_enum, default_value_t = QuoteUnit::Percent)]
    quote_unit: QuoteUnit,

    /// Buy-limit discount used by market-maker, in the quote unit. Ignored by other strategies.
    #[arg(long, default_value_t = 0.25, value_parser = parse_nonnegative_f64)]
    discount: f64,

    /// Sell-limit markup used by market-maker, in the quote unit. Ignored by other strategies.
    #[arg(long, default_value_t = 0.25, value_parser = parse_nonnegative_f64)]
    markup: f64,

    /// Share of liquidation value available for buying. Used by market-maker and model.
    #[arg(long, default_value_t = 80.0, value_parser = parse_percent)]
    bet_size: f64,

    /// Directory containing the trained model used by the neural-net strategy.
    #[arg(long, default_value = "model")]
    model_directory: PathBuf,

    /// Scales model confidence into order size. Used only by the neural-net strategy.
    #[arg(long, default_value_t = 1.0, value_parser = parse_nonnegative_f64)]
    order_density: f64,

    /// Buy-order lifetimes in elapsed timestamp seconds searched by market-maker-grid.
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 1..,
        default_value = "5,15,30,60,120,300,900,3600,7200,14400,43200,86400"
    )]
    buy_ttls: Vec<u64>,

    /// Sell-order lifetimes in elapsed timestamp seconds searched by market-maker-grid.
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 1..,
        default_value = "5,15,30,60,120,300,900,3600,7200,14400,43200,86400"
    )]
    sell_ttls: Vec<u64>,

    /// Buy-limit discounts, in the quote unit, searched by market-maker-grid.
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 1..,
        default_value = "0.01,0.03,0.1,0.3,1,3,10",
        value_parser = parse_nonnegative_f64
    )]
    discounts: Vec<f64>,

    /// Sell-limit markups, in the quote unit, searched by market-maker-grid.
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 1..,
        default_value = "0.01,0.03,0.1,0.3,1,3,10",
        value_parser = parse_nonnegative_f64
    )]
    markups: Vec<f64>,

    /// Bet sizes searched by market-maker-grid. Ignored by other strategies.
    #[arg(
        long,
        value_delimiter = ',',
        num_args = 1..,
        default_value = "80,90,100",
        value_parser = parse_percent
    )]
    bet_sizes: Vec<f64>,
}

// This bar contains the timestamp and prices needed to simulate order timing and fills, along with
// the volatility forecast available at its close.
struct Bar {
    timestamp: i64,
    open: f64,
    low: f64,
    high: f64,
    close: f64,
    liquidate: bool,
    volatility: Option<f64>,
}

// This trading day retains its source filename for market-maker event logs.
struct Day {
    filename: String,
    bars: Vec<Bar>,
}

// This order reserves either cash or shares until its strategy releases it.
struct LimitOrder {
    placed_timestamp: i64,
    price: f64,
    remaining_shares: f64,
}

// These categories distinguish ordinary exits from dynamically repriced protection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ModelSellKind {
    ProfitTarget,
    StopLoss,
}

// This model sell order retains the cost basis needed to enforce its stop loss.
struct ModelSellOrder {
    placed_timestamp: i64,
    price: f64,
    remaining_shares: f64,
    purchase_price: f64,
    kind: ModelSellKind,
}

// This newly filled lot remains unreserved until its first sell order is created.
struct OwnedLot {
    shares: f64,
    purchase_price: f64,
}

// This logger adds source context to events from one market-maker trading day.
struct MarketMakerLogger<'a> {
    enabled: bool,
    filename: &'a str,
}

// This configuration defines one market-maker simulation candidate.
#[derive(Clone, Copy)]
struct MarketMakerConfig {
    initial_cash: f64,
    bar_volume_limit: f64,
    buy_ttl: u64,
    sell_ttl: u64,
    quote_unit: QuoteUnit,
    discount: f64,
    markup: f64,
    bet_size: f64,
}

// These statistics summarize one market-maker simulation across all trading days.
#[derive(Clone)]
struct MarketMakerResult {
    final_value: f64,
    annualized_sharpe: Option<f64>,
    daily_returns: Vec<f64>,
}

// This result pairs one grid configuration with its simulation statistics.
#[derive(Clone)]
struct GridCandidate {
    config: MarketMakerConfig,
    result: MarketMakerResult,
}

// These results identify the configurations favored by return and risk-adjusted return.
struct GridResult {
    highest_return: GridCandidate,
    highest_annualized_sharpe: Option<GridCandidate>,
}

// Backtest a trading strategy.
pub fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    // Load every trading day once, before dispatching to the selected strategy.
    let days = load_days(&args.data_paths, &args.symbol)?;

    // Evaluate the selected strategy and print its result to standard output.
    match args.strategy {
        Strategy::BuyAndHold => {
            let final_value = buy_and_hold(&days, args.initial_cash)?;
            println!("{final_value}");
        }
        Strategy::MarketMaker => {
            let config = market_maker_config(args);
            let result = simulate_market_maker(&days, config, true)?;
            print_market_maker_result(None, &result, config);
        }
        Strategy::MarketMakerGrid => {
            let result = market_maker_grid(&days, args)?;
            print_grid_result(&result);
        }
        Strategy::NeuralNet => {
            let result = model_strategy(&days, args)?;
            print_model_result(&result, args);
        }
    }

    Ok(())
}

// Backtest confidence-weighted orders produced by one saved model.
fn model_strategy(days: &[Day], args: &Args) -> Result<MarketMakerResult, Box<dyn Error>> {
    // Restore the model only once for the complete simulation.
    let predictor = Predictor::load(&args.model_directory)?;
    let mut final_value = args.initial_cash;
    let mut daily_returns = Vec::with_capacity(days.len());
    for day in days {
        let initial_value = final_value;
        final_value = simulate_model_day(day, initial_value, args, &predictor)?;
        daily_returns.push(final_value / initial_value - 1.0_f64);
    }

    Ok(MarketMakerResult {
        final_value,
        annualized_sharpe: annualized_sharpe_ratio(&daily_returns)?,
        daily_returns,
    })
}

// Simulate one day of model-driven entries, profit targets, and stop losses.
fn simulate_model_day(
    day: &Day,
    initial_value: f64,
    args: &Args,
    predictor: &Predictor,
) -> Result<f64, Box<dyn Error>> {
    // Begin each day in cash because the shared liquidation window closes prior inventory.
    let mut available_cash = initial_value;
    let mut buy_orders = Vec::<LimitOrder>::new();
    let mut sell_orders = Vec::<ModelSellOrder>::new();
    let mut owned_lots = Vec::<OwnedLot>::new();
    let mut model_prices = Vec::<f32>::new();
    let mut previous_model_bar = None::<(i64, f64)>;
    let mut liquidation_shares = 0.0_f64;

    // Fill only previously placed orders before making decisions from the current close.
    for bar in &day.bars {
        if bar.liquidate {
            available_cash += buy_orders
                .drain(..)
                .map(|order| order.remaining_shares * order.price)
                .sum::<f64>();
            liquidation_shares += sell_orders
                .drain(..)
                .map(|order| order.remaining_shares)
                .sum::<f64>()
                + owned_lots.drain(..).map(|lot| lot.shares).sum::<f64>();
            let filled_shares = liquidation_shares.min(args.bar_volume_limit);
            available_cash += filled_shares * bar.close;
            liquidation_shares -= filled_shares;
            continue;
        }

        // Share the configured fill capacity across model buys and sells on this bar.
        fill_model_orders(
            bar,
            day,
            args.bar_volume_limit,
            &mut available_cash,
            &mut buy_orders,
            &mut sell_orders,
            &mut owned_lots,
        );

        // Reprice breached orders and cover every lot filled during this bar.
        reconcile_model_sell_orders(bar, &mut sell_orders, &mut owned_lots);

        // Feed only regular-market opening prices to the model, carrying the previous close through
        // minutes without trades to match its training data.
        if !is_model_market_hours(bar.timestamp)? {
            continue;
        }
        if let Some((previous_timestamp, previous_close)) = previous_model_bar {
            let mut timestamp = previous_timestamp + BAR_SECONDS;
            while timestamp < bar.timestamp {
                model_prices.push(model_price(previous_close));
                timestamp += BAR_SECONDS;
            }
        }
        model_prices.push(model_price(bar.open));
        previous_model_bar = Some((bar.timestamp, bar.close));
        if model_prices.len() < INPUTS + 1 {
            continue;
        }
        let window_start = model_prices.len() - INPUTS - 1;
        let probabilities = predictor.predict(&model_prices[window_start..])?;

        // Reserve a confidence-weighted portion of currently usable buying power.
        if probabilities.upper > 0.5_f32 {
            let reserved_cash = buy_orders
                .iter()
                .map(|order| order.remaining_shares * order.price)
                .sum::<f64>();
            let reserved_shares = sell_orders
                .iter()
                .map(|order| order.remaining_shares)
                .sum::<f64>();
            let liquidation_value = available_cash + reserved_cash + reserved_shares * bar.close;
            let cash_floor = liquidation_value * (1.0_f64 - args.bet_size / 100.0_f64);
            let cash_available_to_bet = (available_cash - cash_floor).max(0.0_f64);
            let maximum_shares = (cash_available_to_bet / bar.close).floor();
            let scale = model_order_scale(probabilities, args.order_density);
            let shares = (maximum_shares * scale).floor();
            if shares >= 1.0_f64 {
                available_cash -= shares * bar.close;
                buy_orders.push(LimitOrder {
                    placed_timestamp: bar.timestamp,
                    price: bar.close,
                    remaining_shares: shares,
                });
            }
        }
    }

    // Mark all reserved cash and remaining shares to the final close.
    let final_price = day
        .bars
        .last()
        .ok_or("a trading day must contain bars")?
        .close;
    let reserved_cash = buy_orders
        .iter()
        .map(|order| order.remaining_shares * order.price)
        .sum::<f64>();
    let reserved_shares = sell_orders
        .iter()
        .map(|order| order.remaining_shares)
        .sum::<f64>()
        + owned_lots.iter().map(|lot| lot.shares).sum::<f64>()
        + liquidation_shares;
    Ok(available_cash + reserved_cash + reserved_shares * final_price)
}

// Fill previously placed model orders while sharing one bar-volume allowance.
fn fill_model_orders(
    bar: &Bar,
    day: &Day,
    bar_volume_limit: f64,
    available_cash: &mut f64,
    buy_orders: &mut Vec<LimitOrder>,
    sell_orders: &mut Vec<ModelSellOrder>,
    owned_lots: &mut Vec<OwnedLot>,
) {
    // Fill eligible buys first and retain each partial fill as a cost-basis lot.
    let mut remaining_bar_volume = bar_volume_limit;
    for order in &mut *buy_orders {
        if remaining_bar_volume <= 0.0_f64 {
            break;
        }
        if bar.low <= order.price {
            let filled_shares = order.remaining_shares.min(remaining_bar_volume);
            owned_lots.push(OwnedLot {
                shares: filled_shares,
                purchase_price: order.price,
            });
            order.remaining_shares -= filled_shares;
            remaining_bar_volume -= filled_shares;
            info!(
                "{} @ {}: Executed {} shares of model buy from timestamp {} @ ${:.2}",
                day.filename,
                bar.timestamp,
                filled_shares,
                order.placed_timestamp,
                order.price,
            );
        }
    }
    buy_orders.retain(|order| order.remaining_shares > 0.0_f64);

    // Spend only the remaining allowance on profit-target and stop-loss executions.
    for order in &mut *sell_orders {
        if remaining_bar_volume <= 0.0_f64 {
            break;
        }
        if bar.high >= order.price {
            let filled_shares = order.remaining_shares.min(remaining_bar_volume);
            *available_cash += filled_shares * order.price;
            order.remaining_shares -= filled_shares;
            remaining_bar_volume -= filled_shares;
            info!(
                "{} @ {}: Executed {} shares of {:?} sell from timestamp {} @ ${:.2}",
                day.filename,
                bar.timestamp,
                filled_shares,
                order.kind,
                order.placed_timestamp,
                order.price,
            );
        }
    }
    sell_orders.retain(|order| order.remaining_shares > 0.0_f64);
}

// Maintain one exit order for every share acquired by the neural-net strategy.
fn reconcile_model_sell_orders(
    bar: &Bar,
    sell_orders: &mut Vec<ModelSellOrder>,
    owned_lots: &mut Vec<OwnedLot>,
) {
    // Convert breached profit targets to stop losses and continuously reprice stopped lots.
    for order in &mut *sell_orders {
        let stop_price = order.purchase_price * (1.0_f64 - f64::from(MAXIMUM_DECREASE));
        if bar.close <= stop_price {
            order.kind = ModelSellKind::StopLoss;
        }
        if order.kind == ModelSellKind::StopLoss {
            order.placed_timestamp = bar.timestamp;
            order.price = bar.close;
        }
    }

    // Cover every newly filled lot with either its stop loss or a profit-taking order.
    for lot in owned_lots.drain(..) {
        let stop_price = lot.purchase_price * (1.0_f64 - f64::from(MAXIMUM_DECREASE));
        let (kind, price) = if bar.close <= stop_price {
            (ModelSellKind::StopLoss, bar.close)
        } else {
            (
                ModelSellKind::ProfitTarget,
                bar.close * (1.0_f64 + f64::from(TARGET_INCREASE)),
            )
        };
        sell_orders.push(ModelSellOrder {
            placed_timestamp: bar.timestamp,
            price,
            remaining_shares: lot.shares,
            purchase_price: lot.purchase_price,
            kind,
        });
    }
}

// Scale an upper-outcome probability into the requested fraction of maximum shares.
fn model_order_scale(probabilities: OutcomeProbabilities, order_density: f64) -> f64 {
    ((f64::from(probabilities.upper) - 0.5_f64) * 2.0_f64 * order_density).clamp(0.0, 1.0)
}

// Identify bars whose opening prices belong to the model's regular-market input series.
fn is_model_market_hours(timestamp: i64) -> Result<bool, Box<dyn Error>> {
    let eastern_time = OffsetDateTime::from_unix_timestamp(timestamp)?
        .to_timezone(NEW_YORK)
        .time();
    Ok(eastern_time >= MARKET_OPEN_TIME && eastern_time < MARKET_CLOSE_TIME)
}

// Evaluate nearby parameter combinations and return the winners by return and Sharpe ratio.
fn market_maker_grid(days: &[Day], args: &Args) -> Result<GridResult, Box<dyn Error>> {
    // Count the Cartesian product before allocating its configurations.
    let total_candidates = args.buy_ttls.len()
        * args.sell_ttls.len()
        * args.discounts.len()
        * args.markups.len()
        * args.bet_sizes.len();
    eprintln!("Searching {total_candidates} market-maker configurations...");

    // Build configurations in search order so winner selection can resolve ties deterministically.
    let mut configs = Vec::with_capacity(total_candidates);
    for &buy_ttl in &args.buy_ttls {
        for &sell_ttl in &args.sell_ttls {
            for &discount in &args.discounts {
                for &markup in &args.markups {
                    for &bet_size in &args.bet_sizes {
                        configs.push(MarketMakerConfig {
                            initial_cash: args.initial_cash,
                            bar_volume_limit: args.bar_volume_limit,
                            buy_ttl,
                            sell_ttl,
                            quote_unit: args.quote_unit,
                            discount,
                            markup,
                            bet_size,
                        });
                    }
                }
            }
        }
    }

    // Evaluate independent candidates in parallel and serialize their ordered progress updates.
    let completed_candidates = Mutex::new(0_usize);
    let candidates = configs
        .par_iter()
        .map(|&config| {
            let result =
                simulate_market_maker(days, config, false).map_err(|error| error.to_string())?;
            let mut completed_candidates = completed_candidates
                .lock()
                .map_err(|error| format!("failed to lock grid-search progress: {error}"))?;
            *completed_candidates += 1;
            if *completed_candidates
                % (args.discounts.len() * args.markups.len() * args.bet_sizes.len())
                == 0
            {
                let progress_tenths = 1_000 * *completed_candidates / total_candidates;
                eprintln!(
                    "Searched {completed_candidates}/{total_candidates} configurations ({}.{:01}%)",
                    progress_tenths / 10,
                    progress_tenths % 10,
                );
            }
            Ok(GridCandidate { config, result })
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Separate the completed progress display from the winning configurations.
    eprintln!();

    // Search results in configuration order while retaining the first candidate in a tie.
    let mut highest_return = None::<GridCandidate>;
    let mut highest_annualized_sharpe = None::<GridCandidate>;
    for candidate in candidates {
        if highest_return
            .as_ref()
            .is_none_or(|highest| candidate.result.final_value > highest.result.final_value)
        {
            highest_return = Some(candidate.clone());
        }
        if let Some(candidate_sharpe) = candidate.result.annualized_sharpe {
            let exceeds_highest = highest_annualized_sharpe
                .as_ref()
                .and_then(|highest| highest.result.annualized_sharpe)
                .is_none_or(|highest_sharpe| candidate_sharpe > highest_sharpe);
            if exceeds_highest {
                highest_annualized_sharpe = Some(candidate);
            }
        }
    }

    // A return winner always exists, while Sharpe requires at least two daily observations.
    Ok(GridResult {
        highest_return: highest_return.ok_or("the parameter grid contains no valid candidates")?,
        highest_annualized_sharpe,
    })
}

// Simulate one market-maker configuration over each parsed trading day.
fn simulate_market_maker(
    days: &[Day],
    config: MarketMakerConfig,
    log_orders: bool,
) -> Result<MarketMakerResult, Box<dyn Error>> {
    // Compound account value across days while retaining each daily return for risk measurement.
    let mut final_value = config.initial_cash;
    let mut daily_returns = Vec::with_capacity(days.len());
    for day in days {
        let initial_value = final_value;
        final_value =
            simulate_market_maker_day(&day.bars, initial_value, config, &day.filename, log_orders)?;
        daily_returns.push(final_value / initial_value - 1.0_f64);
    }

    Ok(MarketMakerResult {
        final_value,
        annualized_sharpe: annualized_sharpe_ratio(&daily_returns)?,
        daily_returns,
    })
}

// Simulate one market-maker configuration over one trading day.
#[allow(
    clippy::too_many_lines,
    reason = "the steps of one simulated bar read best in sequence"
)]
fn simulate_market_maker_day(
    bars: &[Bar],
    initial_value: f64,
    config: MarketMakerConfig,
    filename: &str,
    log_orders: bool,
) -> Result<f64, Box<dyn Error>> {
    // Start the day with the entire incoming account value available as cash.
    let logger = MarketMakerLogger {
        enabled: log_orders,
        filename,
    };
    let mut available_cash = initial_value;
    let mut available_shares = 0.0_f64;
    let mut buy_orders = Vec::<LimitOrder>::new();
    let mut sell_orders = Vec::<LimitOrder>::new();
    let buy_ttl = i64::try_from(config.buy_ttl)?;
    let sell_ttl = i64::try_from(config.sell_ttl)?;

    // Cancel, fill, and replace orders once for every chronological bar.
    for bar in bars {
        // Cancel pending orders and sell up to one bar's volume at the current close.
        if bar.liquidate {
            available_cash += buy_orders
                .drain(..)
                .map(|order| order.remaining_shares * order.price)
                .sum::<f64>();
            available_shares += sell_orders
                .drain(..)
                .map(|order| order.remaining_shares)
                .sum::<f64>();
            let filled_shares = available_shares.min(config.bar_volume_limit);
            available_cash += filled_shares * bar.close;
            available_shares -= filled_shares;
            logger.liquidation(bar.timestamp, filled_shares, bar.close);
            continue;
        }

        // Return resources reserved by orders older than their configured lifetimes.
        expire_market_maker_orders(
            bar.timestamp,
            buy_ttl,
            sell_ttl,
            &mut available_cash,
            &mut available_shares,
            &mut buy_orders,
            &mut sell_orders,
        );

        // Share one fill budget across every order eligible during this bar.
        let mut remaining_bar_volume = config.bar_volume_limit;

        // Partially fill eligible buy orders while preserving volume for later orders.
        for order in &mut buy_orders {
            if remaining_bar_volume <= 0.0_f64 {
                break;
            }
            if bar.low <= order.price {
                let filled_shares = order.remaining_shares.min(remaining_bar_volume);
                available_shares += filled_shares;
                order.remaining_shares -= filled_shares;
                remaining_bar_volume -= filled_shares;
                logger.execution(bar.timestamp, "buy", filled_shares, order);
            }
        }
        buy_orders.retain(|order| order.remaining_shares > 0.0_f64);

        // Partially fill eligible sell orders with the volume left after buy executions.
        for order in &mut sell_orders {
            if remaining_bar_volume <= 0.0_f64 {
                break;
            }
            if bar.high >= order.price {
                let filled_shares = order.remaining_shares.min(remaining_bar_volume);
                available_cash += filled_shares * order.price;
                order.remaining_shares -= filled_shares;
                remaining_bar_volume -= filled_shares;
                logger.execution(bar.timestamp, "sell", filled_shares, order);
            }
        }
        sell_orders.retain(|order| order.remaining_shares > 0.0_f64);

        // Keep the configured share of liquidation value available for buying.
        let reserved_cash = buy_orders
            .iter()
            .map(|order| order.remaining_shares * order.price)
            .sum::<f64>();
        let reserved_shares = sum_remaining_shares(&sell_orders);
        let liquidation_value =
            available_cash + reserved_cash + (available_shares + reserved_shares) * bar.close;
        let cash_floor = liquidation_value * (1.0_f64 - config.bet_size / 100.0_f64);
        let cash_available_to_bet = (available_cash - cash_floor).max(0.0_f64);

        // Reserve usable cash for the largest whole-share discounted buy order, as long as the
        // discount is known and leaves a positive price.
        if let Some(discount) = quote_fraction(config.discount, config.quote_unit, bar.volatility)
            && discount < 1.0_f64
        {
            let buy_limit = bar.close * (1.0_f64 - discount);
            let buy_shares = (cash_available_to_bet / buy_limit).floor();
            if buy_shares >= 1.0_f64 {
                available_cash -= buy_shares * buy_limit;
                buy_orders.push(LimitOrder {
                    placed_timestamp: bar.timestamp,
                    price: buy_limit,
                    remaining_shares: buy_shares,
                });
            }
        }

        // Reserve every available share for one marked-up sell order once the markup is known.
        if available_shares > 0.0_f64
            && let Some(markup) = quote_fraction(config.markup, config.quote_unit, bar.volatility)
        {
            let sell_limit = bar.close * (1.0_f64 + markup);
            sell_orders.push(LimitOrder {
                placed_timestamp: bar.timestamp,
                price: sell_limit,
                remaining_shares: available_shares,
            });
            available_shares = 0.0_f64;
        }
    }

    // Mark reserved cash and all held shares to the final close.
    let final_price = bars.last().unwrap().close;
    let reserved_cash = buy_orders
        .iter()
        .map(|order| order.remaining_shares * order.price)
        .sum::<f64>();
    let reserved_shares = sum_remaining_shares(&sell_orders);
    let final_value =
        available_cash + reserved_cash + (available_shares + reserved_shares) * final_price;

    Ok(final_value)
}

// Convert a discount or markup into a fraction of the close. Volatility-based quotes are unknown
// until the volatility estimator has warmed up.
fn quote_fraction(value: f64, unit: QuoteUnit, volatility: Option<f64>) -> Option<f64> {
    match unit {
        QuoteUnit::Percent => Some(value / 100.0_f64),
        QuoteUnit::Volatility => volatility.map(|volatility| value * volatility),
    }
}

// Cancel expired orders and return their reserved resources to the portfolio.
fn expire_market_maker_orders(
    timestamp: i64,
    buy_ttl: i64,
    sell_ttl: i64,
    available_cash: &mut f64,
    available_shares: &mut f64,
    buy_orders: &mut Vec<LimitOrder>,
    sell_orders: &mut Vec<LimitOrder>,
) {
    // Refund cash reserved by buy orders that have exceeded their lifetime.
    buy_orders.retain(|order| {
        if timestamp.saturating_sub(order.placed_timestamp) > buy_ttl {
            *available_cash += order.remaining_shares * order.price;
            false
        } else {
            true
        }
    });

    // Release shares reserved by sell orders that have exceeded their lifetime.
    sell_orders.retain(|order| {
        if timestamp.saturating_sub(order.placed_timestamp) > sell_ttl {
            *available_shares += order.remaining_shares;
            false
        } else {
            true
        }
    });
}

// Total the unfilled shares across a collection of limit orders.
fn sum_remaining_shares(orders: &[LimitOrder]) -> f64 {
    // Count only the quantity that remains reserved by each order.
    orders.iter().map(|order| order.remaining_shares).sum()
}

// Format market-maker events only when detailed output is enabled.
impl MarketMakerLogger<'_> {
    // Log a full or partial execution with enough information to correlate the order.
    fn execution(&self, timestamp: i64, side: &str, filled_shares: f64, order: &LimitOrder) {
        if self.enabled {
            let filename = self.filename;
            info!(
                concat!(
                    "{} @ {}: Executed {} shares of {} order from timestamp {} ",
                    "@ ${:.2} ({} remaining)",
                ),
                filename,
                timestamp,
                filled_shares,
                side,
                order.placed_timestamp,
                order.price,
                order.remaining_shares,
            );
        }
    }

    // Log shares sold directly during the end-of-day liquidation window.
    fn liquidation(&self, timestamp: i64, shares: f64, price: f64) {
        if self.enabled && shares > 0.0_f64 {
            let filename = self.filename;
            info!(
                concat!(
                    "{} @ {}: Executed liquidation sell for {} shares ",
                    "@ ${:.2}",
                ),
                filename,
                timestamp,
                shares,
                price,
            );
        }
    }
}

// Calculate annualized excess return per unit of risk from daily return rates.
fn annualized_sharpe_ratio(returns: &[f64]) -> Result<Option<f64>, Box<dyn Error>> {
    // At least two observations are needed to estimate historical return variability.
    if returns.len() < 2 {
        return Ok(None);
    }

    // Use a zero risk-free rate so the metric ranks return per unit of variability.
    let count = f64::from(u32::try_from(returns.len())?);
    let mean_return = returns.iter().sum::<f64>() / count;

    // Estimate historical daily volatility with the sample standard deviation.
    let variance = returns
        .iter()
        .map(|value| (value - mean_return).powi(2))
        .sum::<f64>()
        / (count - 1.0_f64);
    let standard_deviation = variance.sqrt();

    // Give constant-return strategies an ordered result without producing `NaN`.
    let daily_sharpe = if standard_deviation == 0.0_f64 {
        match mean_return.total_cmp(&0.0_f64) {
            std::cmp::Ordering::Greater => f64::INFINITY,
            std::cmp::Ordering::Less => f64::NEG_INFINITY,
            std::cmp::Ordering::Equal => 0.0_f64,
        }
    } else {
        mean_return / standard_deviation
    };

    // Scale the daily ratio under the conventional zero-serial-correlation assumption.
    Ok(Some(daily_sharpe * TRADING_DAYS_PER_YEAR.sqrt()))
}

// Copy market-maker command-line values into one simulation configuration.
fn market_maker_config(args: &Args) -> MarketMakerConfig {
    // Keep simulation code independent from unrelated backtest arguments.
    MarketMakerConfig {
        initial_cash: args.initial_cash,
        bar_volume_limit: args.bar_volume_limit,
        buy_ttl: args.buy_ttl,
        sell_ttl: args.sell_ttl,
        quote_unit: args.quote_unit,
        discount: args.discount,
        markup: args.markup,
        bet_size: args.bet_size,
    }
}

// Print one market-maker result with an optional grid-ranking label.
fn print_market_maker_result(
    label: Option<&str>,
    result: &MarketMakerResult,
    config: MarketMakerConfig,
) {
    // Identify a grid winner while leaving single-strategy reports unlabelled.
    if let Some(label) = label {
        println!("{label}");
    }

    // Present summary statistics before the detailed daily returns.
    println!("Final account value: {:.2}", result.final_value);
    print_sharpe_ratio(result.annualized_sharpe);

    // Number days in chronological input order for easy comparison between reports.
    println!("Daily returns:");
    for (index, daily_return) in result.daily_returns.iter().enumerate() {
        println!("  Day {}: {:.2}%", index + 1, 100.0_f64 * daily_return);
    }

    // Finish with the effective simulation parameters.
    print_config(config);
}

// Print model-strategy performance and the parameters that governed its orders.
fn print_model_result(result: &MarketMakerResult, args: &Args) {
    // Reuse the common performance report before listing model-specific settings.
    println!("Final account value: {:.2}", result.final_value);
    print_sharpe_ratio(result.annualized_sharpe);
    println!("Daily returns:");
    for (index, daily_return) in result.daily_returns.iter().enumerate() {
        println!("  Day {}: {:.2}%", index + 1, 100.0_f64 * daily_return);
    }
    println!("Configuration:");
    println!("  Initial cash: {:.2}", args.initial_cash);
    println!("  Model directory: {}", args.model_directory.display());
    println!("  Order density: {}", args.order_density);
    println!("  Bet size: {}%", args.bet_size);
    println!("  Bar volume limit: {}", args.bar_volume_limit);
}

// Print both winning grid candidates as a human-readable report.
fn print_grid_result(result: &GridResult) {
    // Give each optimization criterion its own complete section.
    print_market_maker_result(
        Some("Highest return"),
        &result.highest_return.result,
        result.highest_return.config,
    );
    println!();
    if let Some(candidate) = &result.highest_annualized_sharpe {
        print_market_maker_result(
            Some("Highest Sharpe ratio"),
            &candidate.result,
            candidate.config,
        );
    } else {
        println!("Highest Sharpe ratio");
        println!("Annualized Sharpe ratio: unavailable (requires at least two daily returns)");
    }
}

// Print one available annualized Sharpe ratio or explain why it is unavailable.
fn print_sharpe_ratio(sharpe: Option<f64>) {
    match sharpe {
        Some(sharpe) => println!("Annualized Sharpe ratio: {sharpe:.4}"),
        None => {
            println!("Annualized Sharpe ratio: unavailable (requires at least two daily returns)");
        }
    }
}

// Print a labeled market-maker configuration.
fn print_config(config: MarketMakerConfig) {
    // Keep the label separate so the fields can also be reused by grid reports.
    println!("Configuration:");
    print_config_fields(config);
}

// Print the fields of one market-maker configuration.
fn print_config_fields(config: MarketMakerConfig) {
    // Name the unit that the discount and markup are expressed in.
    let unit = match config.quote_unit {
        QuoteUnit::Percent => "%",
        QuoteUnit::Volatility => " one-minute volatilities",
    };

    // Present the shared liquidation schedule alongside the tunable simulation fields.
    println!("  Initial cash: {:.2}", config.initial_cash);
    println!("  Liquidation start time (ET): {LIQUIDATION_START_TIME}");
    println!("  Liquidation end time (ET): {LIQUIDATION_END_TIME}");
    println!("  Bar volume limit: {}", config.bar_volume_limit);
    println!("  Buy TTL: {}", config.buy_ttl);
    println!("  Sell TTL: {}", config.sell_ttl);
    println!("  Discount: {}{unit}", config.discount);
    println!("  Markup: {}{unit}", config.markup);
    println!("  Bet size: {}%", config.bet_size);
}

// Load one ticker's bars from each file as one trading day, in filename order.
fn load_days(paths: &[PathBuf], symbol: &str) -> Result<Vec<Day>, Box<dyn Error>> {
    // Sort by filename so every strategy receives the days in one deterministic order.
    let mut paths = paths.iter().collect::<Vec<_>>();
    paths.sort();

    // Load every file in parallel, then name each day after its source file for event logs.
    let mut days = load_bars(&paths, symbol)?
        .iter()
        .zip(&paths)
        .map(|(bars, path)| {
            let filename = path
                .file_name()
                .unwrap_or(path.as_os_str())
                .to_str()
                .ok_or_else(|| format!("{} is not a valid UTF-8 path", path.display()))?
                .to_owned();
            day(filename, bars)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    if days.is_empty() {
        return Err("at least one data file is required".into());
    }

    // Forecast volatility through all the days in order, carrying the estimate between them.
    forecast_volatility(&mut days)?;

    Ok(days)
}

// Attach to every bar the volatility forecast available at its close.
fn forecast_volatility(days: &mut [Day]) -> Result<(), Box<dyn Error>> {
    let mut estimator = VolatilityEstimator::new();
    for bar in days.iter_mut().flat_map(|day| &mut day.bars) {
        estimator.update(bar.timestamp, bar.close)?;
        bar.volatility = estimator.forecast();
    }

    Ok(())
}

// Mark which of one day's bars fall in the liquidation window.
fn day(filename: String, bars: &[MarketBar]) -> Result<Day, Box<dyn Error>> {
    let bars = bars
        .iter()
        .map(|bar| {
            Ok(Bar {
                timestamp: bar.timestamp,
                open: bar.open,
                low: bar.low,
                high: bar.high,
                close: bar.close,
                liquidate: is_liquidating(OffsetDateTime::from_unix_timestamp(bar.timestamp)?),
                volatility: None,
            })
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;

    Ok(Day { filename, bars })
}

// Identify bars inside the shared Eastern-time liquidation window.
fn is_liquidating(timestamp: OffsetDateTime) -> bool {
    let eastern_time = timestamp.to_timezone(NEW_YORK).time();

    eastern_time >= LIQUIDATION_START_TIME && eastern_time < LIQUIDATION_END_TIME
}

// Calculate the final value produced by buying at the first open and marking to the final close.
fn buy_and_hold(days: &[Day], initial_cash: f64) -> Result<f64, Box<dyn Error>> {
    let first_open = days
        .first()
        .and_then(|day| day.bars.first())
        .ok_or("at least one bar is required")?
        .open;
    let last_close = days
        .last()
        .and_then(|day| day.bars.last())
        .ok_or("at least one bar is required")?
        .close;

    Ok(initial_cash / first_open * last_close)
}

// Parse a finite positive floating-point command-line argument.
fn parse_positive_f64(value: &str) -> Result<f64, String> {
    // Reject values that cannot represent usable starting capital.
    let value = value.parse::<f64>().map_err(|error| error.to_string())?;
    if !value.is_finite() || value <= 0.0_f64 {
        return Err("value must be finite and greater than zero".to_string());
    }

    Ok(value)
}

// Parse a finite nonnegative floating-point command-line argument.
fn parse_nonnegative_f64(value: &str) -> Result<f64, String> {
    // Permit zero while rejecting negative and nonfinite values.
    let value = value.parse::<f64>().map_err(|error| error.to_string())?;
    if !value.is_finite() || value < 0.0_f64 {
        return Err("value must be finite and nonnegative".to_string());
    }

    Ok(value)
}

// Parse a percentage that may span the entire inclusive range from zero to one hundred.
fn parse_percent(value: &str) -> Result<f64, String> {
    // Reject percentages outside the range needed to represent a portfolio fraction.
    let value = parse_nonnegative_f64(value)?;
    if value > 100.0_f64 {
        return Err("value must be at most 100".to_string());
    }

    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{
        Args, Bar, Day, MarketMakerConfig, ModelSellKind, OwnedLot, QuoteUnit, Strategy,
        TRADING_DAYS_PER_YEAR, annualized_sharpe_ratio, buy_and_hold, day, market_maker_config,
        market_maker_grid, model_order_scale, reconcile_model_sell_orders, simulate_market_maker,
    };
    use crate::{Cli, Subcommand, infer::OutcomeProbabilities, market_data::Bar as MarketBar};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn parse_backtest_subcommand() {
        // Confirm the backtest mode accepts the buy-and-hold strategy.
        let cli = Cli::try_parse_from([
            "stockholm",
            "backtest",
            "--strategy",
            "buy-and-hold",
            "--data-paths",
            "monday.csv",
            "tuesday.csv",
        ])
        .unwrap();

        let Some(Subcommand::Backtest(args)) = cli.command else {
            panic!("expected backtest subcommand");
        };
        assert_eq!(args.strategy, Strategy::BuyAndHold);
        assert_eq!(
            args.data_paths,
            vec![PathBuf::from("monday.csv"), PathBuf::from("tuesday.csv")],
        );
        assert!((args.initial_cash - 1_000_000.0).abs() < f64::EPSILON);
        assert_eq!(args.buy_ttl, 3_600);
        assert_eq!(args.sell_ttl, 14_400);
        assert_eq!(args.quote_unit, QuoteUnit::Percent);
        assert!((args.discount - 0.25).abs() < f64::EPSILON);
        assert!((args.markup - 0.25).abs() < f64::EPSILON);
        assert!((args.bet_size - 80.0).abs() < f64::EPSILON);
        assert_eq!(args.symbol, "AAPL");
        assert_eq!(args.model_directory, PathBuf::from("model"));
        assert!((args.order_density - 1.0).abs() < f64::EPSILON);
        assert_eq!(args.buy_ttls.len(), 12);
        assert_eq!(args.buy_ttls.first(), Some(&5));
        assert_eq!(args.buy_ttls.last(), Some(&86_400));
        assert_eq!(args.sell_ttls.len(), 12);
        assert_eq!(args.sell_ttls.first(), Some(&5));
        assert_eq!(args.sell_ttls.last(), Some(&86_400));
        assert_eq!(args.discounts.len(), 7);
        assert_eq!(args.discounts.first(), Some(&0.01_f64));
        assert_eq!(args.discounts.last(), Some(&10.0_f64));
        assert_eq!(args.markups.len(), 7);
        assert_eq!(args.markups.first(), Some(&0.01_f64));
        assert_eq!(args.markups.last(), Some(&10.0_f64));
        assert_eq!(args.bet_sizes, vec![80.0_f64, 90.0_f64, 100.0_f64]);
        assert!((args.bar_volume_limit - 1_000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn scale_model_orders_by_confidence_and_density() {
        // Map probabilities at, above, and far above the threshold into bounded order fractions.
        let probabilities = |upper| OutcomeProbabilities {
            lower: 0.0,
            upper,
            neither: 0.0,
        };

        assert!(model_order_scale(probabilities(0.5), 1.0).abs() < f64::EPSILON);
        assert!((model_order_scale(probabilities(0.75), 1.0) - 0.5_f64).abs() < 1e-12_f64);
        assert!((model_order_scale(probabilities(0.75), 2.0) - 1.0_f64).abs() < f64::EPSILON);
        assert!((model_order_scale(probabilities(1.0), 10.0) - 1.0_f64).abs() < f64::EPSILON);
    }

    #[test]
    fn replace_profit_target_with_repriced_stop_loss() {
        // Give a newly acquired lot an ordinary profit target while it remains above its stop.
        let mut lots = vec![OwnedLot {
            shares: 10.0,
            purchase_price: 100.0,
        }];
        let mut orders = Vec::new();
        let mut bar = Bar {
            timestamp: 1_000,
            open: 100.0,
            low: 100.0,
            high: 100.0,
            close: 100.0,
            liquidate: false,
            volatility: None,
        };
        reconcile_model_sell_orders(&bar, &mut orders, &mut lots);
        assert_eq!(orders[0].kind, ModelSellKind::ProfitTarget);

        // Cross the lot-specific stop and then follow the market down on the next iteration.
        bar.timestamp = 1_001;
        bar.close = 99.0_f64;
        reconcile_model_sell_orders(&bar, &mut orders, &mut lots);
        assert_eq!(orders[0].kind, ModelSellKind::StopLoss);
        assert!((orders[0].price - 99.0_f64).abs() < f64::EPSILON);
        bar.timestamp = 1_002;
        bar.close = 98.0_f64;
        reconcile_model_sell_orders(&bar, &mut orders, &mut lots);
        assert!((orders[0].price - 98.0_f64).abs() < f64::EPSILON);
        assert_eq!(orders[0].placed_timestamp, 1_002);
    }

    #[test]
    fn mark_liquidation_by_eastern_time() {
        // Apply the shared inclusive start and exclusive end to historical bars.
        let day = prices_day(
            "prices.csv",
            &[
                row(1_786_391_099, 100.0, 100.0, 100.0),
                row(1_786_391_100, 100.0, 100.0, 100.0),
                row(1_786_406_699, 100.0, 100.0, 100.0),
                row(1_786_406_700, 100.0, 100.0, 100.0),
            ],
        );
        let liquidation_flags = day.bars.iter().map(|bar| bar.liquidate).collect::<Vec<_>>();

        assert_eq!(liquidation_flags, vec![false, true, true, false]);
    }

    #[test]
    fn calculate_buy_and_hold_from_chronological_days() {
        // Confirm the strategy uses the first open and final close it receives.
        fn bar(timestamp: i64, open: f64, close: f64) -> MarketBar {
            MarketBar {
                timestamp,
                open,
                high: open,
                low: close,
                close,
            }
        }
        let days = [
            day(
                "monday.csv".to_string(),
                &[bar(1_000, 100.0, 110.0), bar(1_060, 110.0, 120.0)],
            )
            .unwrap(),
            day(
                "tuesday.csv".to_string(),
                &[bar(2_000, 200.0, 210.0), bar(2_060, 210.0, 230.0)],
            )
            .unwrap(),
        ];

        assert!((buy_and_hold(&days, 1_000.0).unwrap() - 2_300.0).abs() < f64::EPSILON);
    }

    #[test]
    fn fill_market_maker_orders() {
        // Confirm discounted buys and marked-up sells reserve and return resources.
        let days = [prices_day(
            "prices.csv",
            &[
                row(36_000, 100.0, 100.0, 100.0),
                row(36_001, 99.0, 100.0, 100.0),
                row(36_002, 100.0, 101.0, 100.0),
            ],
        )];
        let args = market_maker_args(1_000.0, 3_600, 14_400);

        let result = simulate_market_maker(&days, market_maker_config(&args), false).unwrap();
        assert!((result.final_value - 1_020.0).abs() < f64::EPSILON);
        assert_eq!(result.annualized_sharpe, None);
    }

    #[test]
    fn limit_market_maker_bet_size() {
        // Confirm the configured cash floor limits the size of new buy orders.
        let days = [prices_day(
            "prices.csv",
            &[
                row(36_000, 100.0, 100.0, 100.0),
                row(36_001, 99.0, 100.0, 100.0),
                row(36_002, 100.0, 101.0, 100.0),
            ],
        )];
        let mut args = market_maker_args(1_000.0, 3_600, 14_400);
        args.bet_size = 80.0_f64;

        let result = simulate_market_maker(&days, market_maker_config(&args), false).unwrap();
        assert!((result.final_value - 1_016.0).abs() < f64::EPSILON);
    }

    #[test]
    fn compound_market_maker_days() {
        // Confirm each day produces one daily return and passes its final value to the next day.
        let days = [
            prices_day(
                "monday.csv",
                &[
                    row(36_000, 100.0, 100.0, 100.0),
                    row(36_001, 99.0, 100.0, 100.0),
                    row(36_002, 100.0, 101.0, 100.0),
                ],
            ),
            prices_day(
                "tuesday.csv",
                &[
                    row(122_400, 100.0, 100.0, 100.0),
                    row(122_401, 99.0, 100.0, 100.0),
                    row(122_402, 100.0, 101.0, 100.0),
                ],
            ),
        ];
        let args = market_maker_args(1_000.0, 3_600, 14_400);

        let result = simulate_market_maker(&days, market_maker_config(&args), false).unwrap();
        assert!((result.final_value - 1_040.0).abs() < f64::EPSILON);
        assert!(
            result
                .annualized_sharpe
                .is_some_and(|sharpe| sharpe.is_finite() && sharpe > 0.0_f64),
        );
    }

    #[test]
    fn refund_expired_market_maker_orders() {
        // Confirm canceling an expired buy restores its reserved cash.
        let days = [prices_day(
            "prices.csv",
            &[
                row(36_000, 100.0, 100.0, 100.0),
                row(36_001, 200.0, 200.0, 200.0),
            ],
        )];
        let args = market_maker_args(1_000.0, 0, 14_400);

        let result = simulate_market_maker(&days, market_maker_config(&args), false).unwrap();
        assert!((result.final_value - 1_000.0).abs() < f64::EPSILON);
        assert_eq!(result.annualized_sharpe, None);
    }

    #[test]
    fn liquidate_market_maker_inventory() {
        // Confirm the liquidation window cancels orders and sells every held share at the close.
        let bars = vec![
            Bar {
                timestamp: 1_000,
                open: 100.0,
                low: 100.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_001,
                open: 100.0,
                low: 99.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_002,
                open: 90.0,
                low: 90.0,
                high: 90.0,
                close: 90.0,
                liquidate: true,
                volatility: None,
            },
        ];
        let config = MarketMakerConfig {
            initial_cash: 1_000.0,
            bar_volume_limit: 1_000.0,
            buy_ttl: 3_600,
            sell_ttl: 14_400,
            quote_unit: QuoteUnit::Percent,
            discount: 1.0,
            markup: 1.0,
            bet_size: 100.0,
        };

        let result = simulate_market_maker(
            &[Day {
                filename: "prices.csv".to_string(),
                bars,
            }],
            config,
            false,
        )
        .unwrap();
        assert!((result.final_value - 910.0).abs() < f64::EPSILON);
    }

    #[test]
    fn scale_market_maker_quotes_by_volatility() {
        // Quote one forecast volatility away from the close, and not at all before a forecast.
        fn bar(timestamp: i64, low: f64, high: f64, volatility: Option<f64>) -> Bar {
            Bar {
                timestamp,
                open: 100.0,
                low,
                high,
                close: 100.0,
                liquidate: false,
                volatility,
            }
        }
        let bars = vec![
            bar(1_000, 100.0, 100.0, None),
            bar(1_001, 50.0, 100.0, Some(0.01_f64)),
            bar(1_002, 99.0, 100.0, Some(0.01_f64)),
            bar(1_003, 100.0, 101.0, Some(0.01_f64)),
        ];
        let config = MarketMakerConfig {
            initial_cash: 1_000.0,
            bar_volume_limit: 1_000.0,
            buy_ttl: 3_600,
            sell_ttl: 14_400,
            quote_unit: QuoteUnit::Volatility,
            discount: 1.0,
            markup: 1.0,
            bet_size: 100.0,
        };

        let result = simulate_market_maker(
            &[Day {
                filename: "prices.csv".to_string(),
                bars,
            }],
            config,
            false,
        )
        .unwrap();
        assert!((result.final_value - 1_020.0).abs() < 1e-9_f64);
    }

    #[test]
    fn select_best_market_maker_grid_candidate() {
        // Confirm the grid chooses the reproducible parameters with the highest final value.
        let days = [prices_day(
            "prices.csv",
            &[
                row(36_000, 100.0, 100.0, 100.0),
                row(36_001, 99.0, 100.0, 100.0),
                row(36_002, 100.0, 102.0, 100.0),
            ],
        )];
        let args = market_maker_args(1_000.0, 10, 10);
        let result = market_maker_grid(&days, &args).unwrap();

        assert!((result.highest_return.result.final_value - 1_020.0).abs() < f64::EPSILON);
        assert!((result.highest_return.config.discount - 1.0).abs() < f64::EPSILON);
        assert!((result.highest_return.config.markup - 1.0).abs() < f64::EPSILON);
        assert_eq!(result.highest_return.config.buy_ttl, 5);
        assert_eq!(result.highest_return.config.sell_ttl, 5);
        assert!(result.highest_annualized_sharpe.is_none());
    }

    #[test]
    fn partially_fill_market_maker_orders() {
        // Confirm an eligible order needs multiple bars when it exceeds the volume limit.
        let bars = vec![
            Bar {
                timestamp: 1_000,
                open: 100.0,
                low: 100.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_001,
                open: 100.0,
                low: 99.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_002,
                open: 100.0,
                low: 100.0,
                high: 101.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
        ];
        let config = MarketMakerConfig {
            initial_cash: 1_000.0,
            bar_volume_limit: 5.0,
            buy_ttl: 3_600,
            sell_ttl: 14_400,
            quote_unit: QuoteUnit::Percent,
            discount: 1.0,
            markup: 1.0,
            bet_size: 100.0,
        };

        let result = simulate_market_maker(
            &[Day {
                filename: "prices.csv".to_string(),
                bars,
            }],
            config,
            false,
        )
        .unwrap();
        assert!((result.final_value - 1_010.0).abs() < f64::EPSILON);
    }

    #[test]
    fn share_volume_limit_across_market_maker_orders() {
        // Create two pending buy orders before making both eligible on the same bar.
        let bars = vec![
            Bar {
                timestamp: 1_000,
                open: 100.0,
                low: 100.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_001,
                open: 100.0,
                low: 99.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_002,
                open: 100.0,
                low: 99.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_003,
                open: 100.0,
                low: 100.0,
                high: 101.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_004,
                open: 100.0,
                low: 99.0,
                high: 100.0,
                close: 100.0,
                liquidate: false,
                volatility: None,
            },
            Bar {
                timestamp: 1_005,
                open: 90.0,
                low: 90.0,
                high: 90.0,
                close: 90.0,
                liquidate: true,
                volatility: None,
            },
        ];
        let config = MarketMakerConfig {
            initial_cash: 1_000.0,
            bar_volume_limit: 2.0,
            buy_ttl: 3_600,
            sell_ttl: 14_400,
            quote_unit: QuoteUnit::Percent,
            discount: 1.0,
            markup: 1.0,
            bet_size: 100.0,
        };

        // Confirm the two eligible buys consume at most two shares of volume in total.
        let result = simulate_market_maker(
            &[Day {
                filename: "prices.csv".to_string(),
                bars,
            }],
            config,
            false,
        )
        .unwrap();
        assert!((result.final_value - 968.0).abs() < f64::EPSILON);
    }

    #[test]
    fn calculate_annualized_sharpe_from_daily_returns() {
        // Annualize mean excess return divided by the sample standard deviation.
        let sharpe = annualized_sharpe_ratio(&[0.1_f64, 0.2_f64])
            .unwrap()
            .unwrap();
        let expected = (0.15_f64 / 0.005_f64.sqrt()) * TRADING_DAYS_PER_YEAR.sqrt();

        assert!((sharpe - expected).abs() < 1e-12_f64);
        assert_eq!(
            annualized_sharpe_ratio(&[0.0_f64, 0.0_f64]).unwrap(),
            Some(0.0_f64),
        );
        assert_eq!(annualized_sharpe_ratio(&[0.1_f64]).unwrap(), None);
    }

    // Build a bar whose opening price equals its closing price.
    fn row(timestamp: i64, low: f64, high: f64, close: f64) -> MarketBar {
        MarketBar {
            timestamp,
            open: close,
            high,
            low,
            close,
        }
    }

    // Build one day from the given bars.
    fn prices_day(filename: &str, bars: &[MarketBar]) -> Day {
        day(filename.to_string(), bars).unwrap()
    }

    // Construct focused market-maker settings without invoking command-line parsing.
    fn market_maker_args(initial_cash: f64, buy_ttl: u64, sell_ttl: u64) -> Args {
        Args {
            strategy: Strategy::MarketMaker,
            data_paths: Vec::new(),
            symbol: "AAPL".to_string(),
            initial_cash,
            buy_ttl,
            sell_ttl,
            quote_unit: QuoteUnit::Percent,
            discount: 1.0,
            markup: 1.0,
            bet_size: 100.0,
            model_directory: PathBuf::from("model"),
            order_density: 1.0,
            buy_ttls: vec![
                5, 15, 30, 60, 120, 300, 900, 3_600, 7_200, 14_400, 43_200, 86_400,
            ],
            sell_ttls: vec![
                5, 15, 30, 60, 120, 300, 900, 3_600, 7_200, 14_400, 43_200, 86_400,
            ],
            discounts: vec![0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
            markups: vec![0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
            bet_sizes: vec![100.0],
            bar_volume_limit: 1_000.0,
        }
    }
}
