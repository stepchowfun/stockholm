use crate::{
    assessment::{Confidence, Verdict},
    daily_screen::{AssessedMover, DailyScreen},
    market_hours::{
        DAILY_SCREEN_END_TIME, DAILY_SCREEN_START_TIME, SELLING_DURATION, eastern_time,
        usual_sell_start,
    },
    run::{BrokerOrder, Holding, QuotedContract, SharedState, Side, contract_name, smart_routed},
};
use ibapi::{
    Client,
    contracts::{Contract, SecurityType},
    orders::TimeInForce,
};
use jiff::{
    SignedDuration, Timestamp,
    civil::{DateTime, Weekday},
};
use log::info;
use std::{collections::BTreeMap, error::Error};
use tokio::sync::{RwLock, watch};
use uuid::Uuid;

// The bot's orders carry references with this prefix, which tells them apart from other orders.
pub const ORDER_REF_PREFIX: &str = "stockholm:";

// All the picks together get at most this fraction of the account's equity.
const BUDGET: f64 = 0.4_f64;

// Each option the screen picks is for this many shares [ref:standard_options].
const SHARES_PER_CONTRACT: f64 = 100.0_f64;

// Fills and position changes arrive separately, so the bot waits this long after either before it
// trades, for the account's orders and positions to agree.
const SETTLE_DELAY: SignedDuration = SignedDuration::from_secs(10);

// Every option accepts prices in nickels below this price and in dimes from it up, though many
// accept finer ones.
const TICK_BREAK: f64 = 3.0_f64;
const SMALL_TICK: f64 = 0.05_f64;
const LARGE_TICK: f64 = 0.1_f64;

// This order is one the bot is about to place.
#[derive(Debug, PartialEq)]
struct NewOrder {
    // The option, routed through the smart router
    contract: Contract,

    // Whether the order buys or sells
    side: Side,

    // The number of contracts
    quantity: f64,

    // The limit price
    limit: f64,
}

// Buy options after the day's screen, sell them before the market closes, and keep every open order
// at the midpoint of its option's bid and ask. Nothing happens until the initial snapshot of
// positions has arrived and the account's orders and positions have settled.
pub async fn trade(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    daily_screen: &watch::Sender<DailyScreen>,
    traded_screen: &mut Option<Timestamp>,
) -> Result<(), Box<dyn Error>> {
    // Decide what to do under one lock.
    let now = Timestamp::now();
    let selling = selling_time(sell_start(&daily_screen.borrow(), now), now);
    let (cancellations, price_changes, new_orders) = {
        let shared_state = shared_state.read().await;
        let broker_state = &shared_state.broker;
        let Some(positions) = &broker_state.positions else {
            return Ok(());
        };
        if broker_state
            .last_change
            .is_some_and(|last_change| now < last_change + SETTLE_DELAY)
        {
            return Ok(());
        }
        let cancellations = broker_state
            .open_orders
            .iter()
            .filter(|(_, order)| selling && order.side == Side::Buy)
            .map(|(&order_id, _)| order_id)
            .collect::<Vec<_>>();
        let price_changes = plan_price_changes(&broker_state.open_orders, &broker_state.quotes)
            .into_iter()
            .filter(|(order_id, _)| !cancellations.contains(order_id))
            .collect::<Vec<_>>();
        let new_orders = if selling {
            plan_sells(positions, &broker_state.open_orders, &broker_state.quotes)
        } else {
            plan_screen_buys(
                &daily_screen.borrow(),
                traded_screen,
                positions,
                &broker_state.open_orders,
                broker_state.equity_with_loan_value,
                now,
            )
        };
        (cancellations, price_changes, new_orders)
    };

    // Cancel the buys still open once it's time to sell, move the other open orders to the
    // midpoint, and place the new orders.
    for order_id in cancellations {
        cancel_order(client, shared_state, order_id).await?;
    }
    for (order_id, limit) in price_changes {
        change_limit_price(client, shared_state, order_id, limit).await?;
    }
    for order in &new_orders {
        place_order(client, shared_state, order).await?;
    }

    Ok(())
}

// Say whether a screen that finished at one moment can be traded on at another: only if it finished
// in that weekday's screening window, and only until it's time to sell.
fn buying_time(screened_at: Timestamp, sell_at: DateTime, now: Timestamp) -> bool {
    let (screened_at, now) = (eastern_time(screened_at), eastern_time(now));
    !matches!(now.weekday(), Weekday::Saturday | Weekday::Sunday)
        && screened_at.date() == now.date()
        && (DAILY_SCREEN_START_TIME..DAILY_SCREEN_END_TIME).contains(&screened_at.time())
        && now < sell_at
}

// Get when to start selling today from the day's screen. Without one, as after a restart at 2 PM,
// assume the market closes at its usual time, so the bot still sells what it holds.
fn sell_start(daily_screen: &DailyScreen, now: Timestamp) -> DateTime {
    let today = eastern_time(now).date();
    daily_screen
        .last_success
        .as_ref()
        .map(|result| result.sell_at.datetime())
        .filter(|sell_at| sell_at.date() == today)
        .unwrap_or_else(|| usual_sell_start(today))
}

// Say whether it's time to sell: on a weekday, from the given time until the market closes.
fn selling_time(sell_at: DateTime, now: Timestamp) -> bool {
    let now = eastern_time(now);
    !matches!(now.weekday(), Weekday::Saturday | Weekday::Sunday)
        && (sell_at..sell_at + SELLING_DURATION).contains(&now)
}

// Plan the buys for the latest screen, once per screen, if it can be traded on now. So the bot
// never buys twice in a day, there are no buys if the account already has option positions or open
// orders.
fn plan_screen_buys(
    daily_screen: &DailyScreen,
    traded_screen: &mut Option<Timestamp>,
    positions: &BTreeMap<i32, Holding>,
    open_orders: &BTreeMap<i32, BrokerOrder>,
    equity: Option<f64>,
    now: Timestamp,
) -> Vec<NewOrder> {
    // Find a screen that hasn't been traded on and can be now, once the equity is known.
    let Some(result) = &daily_screen.last_success else {
        return Vec::new();
    };
    let screened_at = result.at.timestamp();
    let sell_at = result.sell_at.datetime();
    if *traded_screen == Some(screened_at) || !buying_time(screened_at, sell_at, now) {
        return Vec::new();
    }
    let Some(equity) = equity else {
        return Vec::new();
    };

    // Trade on it once, unless the account already has option positions or open orders.
    *traded_screen = Some(screened_at);
    if positions.values().any(holds_option) || !open_orders.is_empty() {
        info!("Not buying today, since the account already has option positions or open orders.");
        return Vec::new();
    }
    let buys = plan_buys(result.gainers.iter().chain(&result.losers), equity);
    if buys.is_empty() {
        info!("Not buying today, since no pick qualifies.");
    }
    buys
}

// Plan buys of the options that bet against the moves the model judged overreactions with medium
// or high confidence. Each pick gets a share of the equity that depends on the confidence, and all
// the shares are scaled down together if they add up to more than the budget. A pick gets as many
// contracts as its share affords at the midpoint, so one whose option costs too much is skipped.
fn plan_buys<'a>(
    movers: impl IntoIterator<Item = &'a AssessedMover>,
    equity: f64,
) -> Vec<NewOrder> {
    // Find the picks and their shares of the equity.
    let picks = movers
        .into_iter()
        .filter(|mover| mover.assessment.verdict == Verdict::Overreacted)
        .filter_map(|mover| Some((mover, equity_share(mover.assessment.confidence)?)))
        .collect::<Vec<_>>();

    // Fit the shares in the budget.
    let total_share = picks.iter().map(|(_, share)| share).sum::<f64>();
    let scale = (BUDGET / total_share).min(1.0_f64);

    // Size each buy.
    picks
        .into_iter()
        .filter_map(|(mover, share)| {
            let option = &mover.mover.option;
            let limit = limit_price(Side::Buy, option.bid, option.ask);
            let budget = equity * share * scale;
            let cost = limit * SHARES_PER_CONTRACT;
            let quantity = (budget / cost).floor();
            if quantity < 1.0_f64 {
                info!(
                    "Skipping the {} {}, since one contract costs ${cost:.2}, more than its \
                     ${budget:.2} share.",
                    mover.mover.contract.symbol,
                    option.name(),
                );
                return None;
            }
            Some(NewOrder {
                contract: option.contract.clone(),
                side: Side::Buy,
                quantity,
                limit,
            })
        })
        .collect()
}

// Give a pick's share of the equity by the model's confidence. Picks with low confidence get none.
fn equity_share(confidence: Confidence) -> Option<f64> {
    match confidence {
        Confidence::Low => None,
        Confidence::Medium => Some(0.2_f64),
        Confidence::High => Some(0.4_f64),
    }
}

// Plan sells of every long option position, less what open sells already cover. A position without
// a quote with both a bid and an ask waits for one.
fn plan_sells(
    positions: &BTreeMap<i32, Holding>,
    open_orders: &BTreeMap<i32, BrokerOrder>,
    quotes: &BTreeMap<i32, QuotedContract>,
) -> Vec<NewOrder> {
    positions
        .values()
        .filter(|holding| holds_option(holding) && holding.quantity > 0.0_f64)
        .filter_map(|holding| {
            let contract_id = holding.contract.contract_id;
            let open_sell_quantity = open_orders
                .values()
                .filter(|order| {
                    order.contract.contract_id == contract_id && order.side == Side::Sell
                })
                .map(|order| order.remaining_quantity)
                .sum::<f64>();
            let quantity = holding.quantity - open_sell_quantity;
            let (bid, ask) = two_sided(quotes.get(&contract_id)?)?;
            (quantity >= 1.0_f64).then(|| NewOrder {
                contract: smart_routed(&holding.contract),
                side: Side::Sell,
                quantity,
                limit: limit_price(Side::Sell, bid, ask),
            })
        })
        .collect()
}

// Say whether a holding is an open position in an option.
fn holds_option(holding: &Holding) -> bool {
    holding.contract.security_type == Some(SecurityType::Option) && holding.quantity != 0.0_f64
}

// Plan new limit prices for the open orders whose midpoints have moved, keyed by order ID. An order
// without a quote with both a bid and an ask keeps its price.
fn plan_price_changes(
    open_orders: &BTreeMap<i32, BrokerOrder>,
    quotes: &BTreeMap<i32, QuotedContract>,
) -> Vec<(i32, f64)> {
    open_orders
        .iter()
        .filter_map(|(&order_id, order)| {
            let (bid, ask) = two_sided(quotes.get(&order.contract.contract_id)?)?;
            let limit = limit_price(order.side, bid, ask);
            ((limit - order.price).abs() >= 0.005_f64).then_some((order_id, limit))
        })
        .collect()
}

// Get a quote's bid and ask, if it has both and they aren't crossed.
fn two_sided(quoted: &QuotedContract) -> Option<(f64, f64)> {
    let (bid, ask) = (quoted.quote.bid?, quoted.quote.ask?);
    (bid > 0.0_f64 && ask >= bid).then_some((bid, ask))
}

// Price an order at the midpoint of the bid and ask, rounded to a price every option accepts: down
// for a buy and up for a sell. When the spread is too narrow for that, a buy waits at the bid and a
// sell at the ask, which are always accepted prices, rather than crossing the spread.
fn limit_price(side: Side, bid: f64, ask: f64) -> f64 {
    let midpoint = f64::midpoint(bid, ask);
    let tick = if midpoint < TICK_BREAK {
        SMALL_TICK
    } else {
        LARGE_TICK
    };
    let below = (midpoint / tick + 1e-6_f64).floor() * tick;
    let above = (midpoint / tick - 1e-6_f64).ceil() * tick;
    let price = match side {
        Side::Buy => below.max(bid),
        Side::Sell => above.min(ask),
    };
    (price * 100.0_f64).round() / 100.0_f64
}

// Place a limit order, tagged as the bot's. A dry run only logs it.
async fn place_order(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    order: &NewOrder,
) -> Result<(), Box<dyn Error>> {
    // Log the order instead of placing it during a dry run.
    let description = format!(
        "{} {} {} at ${:.2}",
        order.side,
        order.quantity,
        contract_name(&order.contract),
        order.limit,
    );
    if shared_state.read().await.dry_run {
        info!("Dry run: would place an order to {description}.");
        return Ok(());
    }

    // Track the order before sending it, so the next trade sees it even before IBKR reports it.
    let order_ref = format!("{ORDER_REF_PREFIX}{}", Uuid::new_v4().simple());
    let order_id = client.next_order_id();
    shared_state.write().await.broker.open_orders.insert(
        order_id,
        BrokerOrder {
            order_ref: order_ref.clone(),
            contract: order.contract.clone(),
            perm_id: None,
            price: order.limit,
            side: order.side,
            filled_quantity: 0.0_f64,
            remaining_quantity: order.quantity,
        },
    );
    send_limit_order(
        client,
        order_id,
        &order_ref,
        &order.contract,
        order.side,
        order.quantity,
        order.limit,
    )
    .await?;
    info!("Placed order {order_id} to {description}.");

    Ok(())
}

// Move an open order to a new limit price, keeping everything else about it. A dry run only logs
// the change.
async fn change_limit_price(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    order_id: i32,
    limit: f64,
) -> Result<(), Box<dyn Error>> {
    // Look up the order, recording its new price unless this is a dry run.
    let (order_ref, contract, side, total_quantity, dry_run) = {
        let mut shared_state = shared_state.write().await;
        let dry_run = shared_state.dry_run;
        let Some(order) = shared_state.broker.open_orders.get_mut(&order_id) else {
            return Ok(());
        };
        if !dry_run {
            order.price = limit;
        }
        (
            order.order_ref.clone(),
            order.contract.clone(),
            order.side,
            order.filled_quantity + order.remaining_quantity,
            dry_run,
        )
    };

    // Resend the order with its new price, giving its total quantity, filled contracts included.
    if dry_run {
        info!("Dry run: would move order {order_id} to ${limit:.2}.");
        return Ok(());
    }
    send_limit_order(
        client,
        order_id,
        &order_ref,
        &contract,
        side,
        total_quantity,
        limit,
    )
    .await?;
    info!("Moved order {order_id} to ${limit:.2}.");

    Ok(())
}

// Ask IBKR to cancel an order. The order stays tracked until IBKR reports that it's over. A dry
// run only logs the cancellation.
async fn cancel_order(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    order_id: i32,
) -> Result<(), Box<dyn Error>> {
    if shared_state.read().await.dry_run {
        info!("Dry run: would cancel order {order_id}.");
        return Ok(());
    }
    let _subscription = client.cancel_order(order_id).await?;
    info!("Asked IBKR to cancel order {order_id}.");

    Ok(())
}

// Send a new or changed limit order. It lasts until the market closes that day, so an order sent on
// a holiday never works on the next trading day.
async fn send_limit_order(
    client: &Client,
    order_id: i32,
    order_ref: &str,
    contract: &Contract,
    side: Side,
    quantity: f64,
    limit: f64,
) -> Result<(), Box<dyn Error>> {
    let builder = client.order(contract);
    let mut order = match side {
        Side::Buy => builder.buy(quantity),
        Side::Sell => builder.sell(quantity),
    }
    .limit(limit)
    .order_ref(order_ref)
    .build()?;
    order.tif = TimeInForce::GoodTillDate;
    order.good_till_date = eastern_time(Timestamp::now())
        .date()
        .strftime("%Y%m%d")
        .to_string();
    client.submit_order(order_id, contract, &order).await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        NewOrder, buying_time, limit_price, plan_buys, plan_price_changes, plan_screen_buys,
        plan_sells, sell_start, selling_time,
    };
    use crate::{
        assessment::{Assessment, Confidence, Verdict},
        daily_screen::{AssessedMover, DailyScreen, ScreenResult},
        options::tests::quoted_put,
        run::{BrokerOrder, Holding, QuotedContract, Side},
        screen::{Company, Mover},
    };
    use ibapi::{
        contracts::{Contract, SecurityType},
        market_data::realtime::Quote,
    };
    use jiff::{Timestamp, civil::date};
    use std::collections::BTreeMap;

    // Parse a moment with its offset from UTC.
    fn at(text: &str) -> Timestamp {
        text.parse().unwrap()
    }

    // Build a mover whose put has a bid and an ask, with the model's verdict and confidence.
    fn mover(
        symbol: &str,
        bid: f64,
        ask: f64,
        verdict: Verdict,
        confidence: Confidence,
    ) -> AssessedMover {
        AssessedMover {
            mover: Mover {
                contract: Contract::stock(symbol).build(),
                quote: Quote::default(),
                option: quoted_put(symbol, bid, ask),
                bars: Vec::new(),
                company: Company::default(),
            },
            assessment: Assessment {
                verdict,
                confidence,
                explanation: String::new(),
                price_target: 100.0_f64,
                sources: Vec::new(),
            },
        }
    }

    // Build a contract with an ID and a security type, routed nowhere yet.
    fn contract(contract_id: i32, security_type: SecurityType) -> Contract {
        Contract {
            contract_id,
            security_type: Some(security_type),
            exchange: "".into(),
            ..Contract::default()
        }
    }

    // Build an open order with a remaining quantity.
    fn order(contract: Contract, side: Side, price: f64, remaining_quantity: f64) -> BrokerOrder {
        BrokerOrder {
            order_ref: "stockholm:test".to_string(),
            contract,
            perm_id: None,
            price,
            side,
            filled_quantity: 0.0_f64,
            remaining_quantity,
        }
    }

    // Build a contract's quote with a bid and an ask.
    fn quoted(contract: Contract, bid: f64, ask: f64) -> (i32, QuotedContract) {
        let mut quote = Quote::default();
        quote.bid = Some(bid);
        quote.ask = Some(ask);
        (
            contract.contract_id,
            QuotedContract {
                contract,
                quote,
                updated_at: None,
            },
        )
    }

    // Compare prices to the cent.
    fn assert_price(price: f64, expected: f64) {
        assert!(
            (price - expected).abs() < 0.001_f64,
            "{price} != {expected}",
        );
    }

    #[test]
    fn price_at_the_midpoint_on_an_accepted_tick() {
        // Round to dimes from $3 up and to nickels below, down for buys and up for sells.
        assert_price(limit_price(Side::Buy, 14.2_f64, 15.3_f64), 14.7_f64);
        assert_price(limit_price(Side::Sell, 14.2_f64, 15.3_f64), 14.8_f64);
        assert_price(limit_price(Side::Buy, 1.21_f64, 1.3_f64), 1.25_f64);
        assert_price(limit_price(Side::Sell, 1.21_f64, 1.3_f64), 1.3_f64);

        // Keep a midpoint that's already on a tick.
        assert_price(limit_price(Side::Buy, 2.9_f64, 3.1_f64), 3.0_f64);
        assert_price(limit_price(Side::Sell, 2.9_f64, 3.1_f64), 3.0_f64);

        // Wait at the bid or ask when the spread is too narrow to round inside it.
        assert_price(limit_price(Side::Buy, 14.75_f64, 14.8_f64), 14.75_f64);
        assert_price(limit_price(Side::Sell, 14.75_f64, 14.8_f64), 14.8_f64);
        assert_price(limit_price(Side::Buy, 0.01_f64, 0.04_f64), 0.01_f64);
        assert_price(limit_price(Side::Sell, 0.01_f64, 0.04_f64), 0.04_f64);
    }

    #[test]
    fn buy_only_after_a_screen_in_the_window() {
        // Trade on a screen from this weekday's window until it's time to sell.
        let buying_time = |screened_at, now| {
            let sell_at = date(2026, 12, 17).at(15, 30, 0, 0);
            buying_time(at(screened_at), sell_at, at(now))
        };
        let screened_at = "2026-12-17T10:32:00-05:00";
        assert!(buying_time(screened_at, "2026-12-17T10:33:00-05:00"));
        assert!(buying_time(screened_at, "2026-12-17T15:29:59-05:00"));
        assert!(!buying_time(screened_at, "2026-12-17T15:30:00-05:00"));

        // Never trade on a screen from before or after the window, or from another day.
        let now = "2026-12-17T12:30:00-05:00";
        assert!(!buying_time("2026-12-17T10:29:00-05:00", now));
        assert!(!buying_time("2026-12-17T12:01:00-05:00", now));
        assert!(!buying_time("2026-12-16T10:32:00-05:00", now));

        // Never trade on a weekend.
        assert!(!super::buying_time(
            at("2026-12-19T10:32:00-05:00"),
            date(2026, 12, 19).at(15, 30, 0, 0),
            at("2026-12-19T10:33:00-05:00"),
        ));
    }

    #[test]
    fn sell_for_the_last_half_hour_on_weekdays() {
        // Follow the usual hours.
        let sell_at = date(2026, 12, 17).at(15, 30, 0, 0);
        assert!(!selling_time(sell_at, at("2026-12-17T15:29:59-05:00")));
        assert!(selling_time(sell_at, at("2026-12-17T15:30:00-05:00")));
        assert!(selling_time(sell_at, at("2026-12-17T15:59:59-05:00")));
        assert!(!selling_time(sell_at, at("2026-12-17T16:00:00-05:00")));

        // Stop at an early close.
        let sell_at = date(2026, 12, 24).at(12, 30, 0, 0);
        assert!(selling_time(sell_at, at("2026-12-24T12:30:00-05:00")));
        assert!(!selling_time(sell_at, at("2026-12-24T13:00:00-05:00")));

        // Never sell on a weekend.
        let sell_at = date(2026, 12, 19).at(15, 30, 0, 0);
        assert!(!selling_time(sell_at, at("2026-12-19T15:45:00-05:00")));
    }

    #[test]
    fn plan_when_to_sell_from_todays_screen() {
        // Finish a screen on a day when the market closes early.
        let daily_screen = DailyScreen {
            last_success: Some(ScreenResult {
                at: "2026-12-24T10:32:00-05:00[-05:00]".parse().unwrap(),
                sell_at: "2026-12-24T12:30:00-05:00[-05:00]".parse().unwrap(),
                gainers: Vec::new(),
                losers: Vec::new(),
                skipped: Vec::new(),
            }),
            ..DailyScreen::default()
        };

        // Use that day's plan only that day, and otherwise assume the usual hours.
        let christmas_eve = at("2026-12-24T11:00:00-05:00");
        let next_monday = at("2026-12-28T10:00:00-05:00");
        assert_eq!(
            sell_start(&daily_screen, christmas_eve),
            date(2026, 12, 24).at(12, 30, 0, 0),
        );
        assert_eq!(
            sell_start(&daily_screen, next_monday),
            date(2026, 12, 28).at(15, 30, 0, 0),
        );
        assert_eq!(
            sell_start(&DailyScreen::default(), christmas_eve),
            date(2026, 12, 24).at(15, 30, 0, 0),
        );
    }

    #[test]
    fn size_buys_by_confidence_within_the_budget() {
        // Offer picks with every combination that matters, on $10,000 of equity. The medium and
        // high shares add up to 60%, so they're scaled down to 40%: $1,333.33 and $2,666.67.
        let movers = [
            mover(
                "MED",
                1.9_f64,
                2.1_f64,
                Verdict::Overreacted,
                Confidence::Medium,
            ),
            mover(
                "HIGH",
                9.5_f64,
                10.5_f64,
                Verdict::Overreacted,
                Confidence::High,
            ),
            mover(
                "LOW",
                1.9_f64,
                2.1_f64,
                Verdict::Overreacted,
                Confidence::Low,
            ),
            mover(
                "NOT",
                1.9_f64,
                2.1_f64,
                Verdict::DidNotOverreact,
                Confidence::High,
            ),
        ];
        let buys = plan_buys(&movers, 10_000.0_f64);

        // Buy 6 of the $200 medium contracts and 2 of the $1,000 high ones.
        assert_eq!(
            buys.iter()
                .map(|buy| (buy.contract.symbol.as_str(), buy.quantity))
                .collect::<Vec<_>>(),
            vec![("MED", 6.0_f64), ("HIGH", 2.0_f64)],
        );
        assert!(buys.iter().all(|buy| buy.side == Side::Buy));
        assert_price(buys[0].limit, 2.0_f64);
        assert_price(buys[1].limit, 10.0_f64);

        // Skip a pick whose option costs more than its share, giving the budget to no one else.
        let movers = [
            mover(
                "MED",
                1.9_f64,
                2.1_f64,
                Verdict::Overreacted,
                Confidence::Medium,
            ),
            mover(
                "PRICY",
                25.0_f64,
                26.0_f64,
                Verdict::Overreacted,
                Confidence::Medium,
            ),
        ];
        let buys = plan_buys(&movers, 10_000.0_f64);
        assert_eq!(buys.len(), 1_usize);
        assert_eq!(buys[0].quantity, 10.0_f64);
    }

    #[test]
    fn buy_once_per_screen_with_nothing_open() {
        // Finish a screen in the window with one pick.
        let daily_screen = DailyScreen {
            last_success: Some(ScreenResult {
                at: "2026-12-17T10:32:00-05:00[-05:00]".parse().unwrap(),
                sell_at: "2026-12-17T15:30:00-05:00[-05:00]".parse().unwrap(),
                gainers: vec![mover(
                    "MED",
                    1.9_f64,
                    2.1_f64,
                    Verdict::Overreacted,
                    Confidence::Medium,
                )],
                losers: Vec::new(),
                skipped: Vec::new(),
            }),
            ..DailyScreen::default()
        };
        let now = at("2026-12-17T10:33:00-05:00");
        let positions = BTreeMap::new();
        let open_orders = BTreeMap::new();

        // Wait for the equity, then buy once.
        let mut traded_screen = None;
        let mut plan = |positions, open_orders, equity| {
            plan_screen_buys(
                &daily_screen,
                &mut traded_screen,
                positions,
                open_orders,
                equity,
                now,
            )
        };
        assert_eq!(plan(&positions, &open_orders, None), Vec::new());
        assert_eq!(
            plan(&positions, &open_orders, Some(10_000.0_f64)).len(),
            1_usize,
        );
        assert_eq!(
            plan(&positions, &open_orders, Some(10_000.0_f64)),
            Vec::new(),
        );

        // Never buy while the account has an option position or an open order.
        let option = contract(101_i32, SecurityType::Option);
        let with_option = BTreeMap::from([(
            101_i32,
            Holding {
                contract: option.clone(),
                quantity: 1.0_f64,
            },
        )]);
        let with_order = BTreeMap::from([(1_i32, order(option, Side::Sell, 1.0_f64, 1.0_f64))]);
        for (positions, open_orders) in [(&with_option, &open_orders), (&positions, &with_order)] {
            let mut traded_screen = None;
            assert_eq!(
                plan_screen_buys(
                    &daily_screen,
                    &mut traded_screen,
                    positions,
                    open_orders,
                    Some(10_000.0_f64),
                    now,
                ),
                Vec::new(),
            );
            assert!(traded_screen.is_some());
        }
    }

    #[test]
    fn sell_long_options_not_covered_by_open_sells() {
        // Hold 3 contracts of an option with 1 already being sold, a covered option, an option
        // without a quote, a short option, and a stock.
        let partly_covered = contract(101_i32, SecurityType::Option);
        let covered = contract(102_i32, SecurityType::Option);
        let unquoted = contract(103_i32, SecurityType::Option);
        let short = contract(104_i32, SecurityType::Option);
        let stock = contract(105_i32, SecurityType::Stock);
        let positions = [
            (&partly_covered, 3.0_f64),
            (&covered, 2.0_f64),
            (&unquoted, 1.0_f64),
            (&short, -1.0_f64),
            (&stock, 40.0_f64),
        ]
        .into_iter()
        .map(|(contract, quantity)| {
            (
                contract.contract_id,
                Holding {
                    contract: contract.clone(),
                    quantity,
                },
            )
        })
        .collect();
        let open_orders = BTreeMap::from([
            (
                1_i32,
                order(partly_covered.clone(), Side::Sell, 2.0_f64, 1.0_f64),
            ),
            (2_i32, order(covered.clone(), Side::Sell, 2.0_f64, 2.0_f64)),
            (
                3_i32,
                order(partly_covered.clone(), Side::Buy, 2.0_f64, 5.0_f64),
            ),
        ]);
        let quotes = BTreeMap::from([
            quoted(partly_covered.clone(), 1.9_f64, 2.1_f64),
            quoted(covered, 1.9_f64, 2.1_f64),
            quoted(short, 1.9_f64, 2.1_f64),
            quoted(stock, 106.0_f64, 106.3_f64),
        ]);

        // Sell only the 2 uncovered contracts, at the midpoint through the smart router.
        assert_eq!(
            plan_sells(&positions, &open_orders, &quotes),
            vec![NewOrder {
                contract: Contract {
                    exchange: "SMART".into(),
                    ..partly_covered
                },
                side: Side::Sell,
                quantity: 2.0_f64,
                limit: 2.0_f64,
            }],
        );
    }

    #[test]
    fn move_orders_whose_midpoints_moved() {
        // Hold a buy whose midpoint moved, a sell whose midpoint didn't, and an unquoted order.
        let moved = contract(101_i32, SecurityType::Option);
        let unmoved = contract(102_i32, SecurityType::Option);
        let unquoted = contract(103_i32, SecurityType::Option);
        let open_orders = BTreeMap::from([
            (1_i32, order(moved.clone(), Side::Buy, 2.0_f64, 1.0_f64)),
            (2_i32, order(unmoved.clone(), Side::Sell, 2.0_f64, 1.0_f64)),
            (3_i32, order(unquoted, Side::Sell, 2.0_f64, 1.0_f64)),
        ]);
        let quotes = BTreeMap::from([
            quoted(moved, 2.1_f64, 2.3_f64),
            quoted(unmoved, 1.9_f64, 2.1_f64),
        ]);

        // Move only the buy.
        let changes = plan_price_changes(&open_orders, &quotes);
        assert_eq!(changes.len(), 1_usize);
        assert_eq!(changes[0].0, 1_i32);
        assert_price(changes[0].1, 2.2_f64);
    }
}
