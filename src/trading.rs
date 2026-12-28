use crate::{
    daily_screen::DailyScreen,
    market_hours::{SELLING_DURATION, USUAL_OPEN_TIME, eastern_time, usual_sell_start},
    run::{
        BrokerOrder, BrokerState, Holding, QuotedContract, SharedState, Side, contract_name,
        remove_open_order, smart_routed,
    },
    screen::Mover,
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
use std::{collections::BTreeMap, error::Error, mem};
use tokio::sync::{RwLock, watch};
use uuid::Uuid;

// The bot's orders carry references with this prefix, which tells them apart from other orders.
pub const ORDER_REF_PREFIX: &str = "stockholm:";

// The day's picks share this fraction of the account's equity equally.
const BUDGET: f64 = 0.4_f64;

// The bot bids for an option only when it's worth at least this much more than its price, as a
// fraction of the price, and the spread is at most this fraction of the price. The screen limits
// the spread too, but it can widen after that.
const MIN_EDGE: f64 = 0.01_f64;
const MAX_SPREAD: f64 = 0.1_f64;

// A buy keeps its price for at least this long, to give the market time to come to it. After an
// order is refused, the bot also waits this long before it tries that option again.
const TRADE_INTERVAL: SignedDuration = SignedDuration::from_mins(5);

// A sell follows the market more closely, since what the bot holds can lose value quickly. IBKR
// frowns on changing orders much more often than they fill, so it still keeps its price for this
// long, and until the price should change by at least this fraction.
const SELL_INTERVAL: SignedDuration = SignedDuration::from_secs(30);
const MIN_SELL_CHANGE: f64 = 0.02_f64;

// Fills and position changes arrive separately, so the bot waits this long after either, or after
// it sends anything, before it trades the same contract, for its orders and position to agree.
const SETTLE_DELAY: SignedDuration = SignedDuration::from_secs(10);

// Each option the screen picks is for this many shares [ref:standard_options].
const SHARES_PER_CONTRACT: f64 = 100.0_f64;

// Every option accepts prices in multiples of the coarse ticks, and many accept the fine ones. The
// first of each pair is for prices below the break, and the second is for prices from it up.
const TICK_BREAK: f64 = 3.0_f64;
const COARSE_TICKS: (f64, f64) = (0.05_f64, 0.1_f64);
const FINE_TICKS: (f64, f64) = (0.01_f64, 0.05_f64);

// This is one step toward the orders the bot wants to have open.
#[derive(Debug, PartialEq)]
enum Step {
    // Place a new limit order.
    Place {
        // The option, routed through the smart router
        contract: Box<Contract>,

        // Whether the order buys or sells
        side: Side,

        // The number of contracts
        quantity: f64,

        // The limit price
        limit: f64,
    },

    // Change an open order's size or price.
    Change {
        // The connection's ID for the order
        order_id: i32,

        // The number of contracts still to be filled
        remaining_quantity: f64,

        // The limit price
        limit: f64,
    },

    // Cancel an open order.
    Cancel {
        // The connection's ID for the order
        order_id: i32,
    },
}

// Trade the day's picks and sell every other option in the account. This runs often, since it only
// does what's needed to get from the open orders to the ones the bot wants.
pub async fn trade(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    daily_screen: &watch::Sender<DailyScreen>,
) -> Result<(), Box<dyn Error>> {
    // Value the picks and decide what to do under one lock.
    let steps = {
        let broker_state = &mut shared_state.write().await.broker;
        let (daily_screen, now) = (daily_screen.borrow(), Timestamp::now());
        update_valuations(broker_state, picks(&daily_screen, now), now);
        plan_steps(broker_state, &daily_screen, now)
    };

    // Do it.
    for step in steps {
        match step {
            Step::Place {
                contract,
                side,
                quantity,
                limit,
            } => place_order(client, shared_state, *contract, side, quantity, limit).await?,
            Step::Change {
                order_id,
                remaining_quantity,
                limit,
            } => change_order(client, shared_state, order_id, remaining_quantity, limit).await?,
            Step::Cancel { order_id } => cancel_order(client, shared_state, order_id).await?,
        }
    }

    Ok(())
}

// Get the stocks whose options the bot can buy now: the ones the day's screen found, until it's
// time to sell.
pub fn picks(daily_screen: &DailyScreen, now: Timestamp) -> &[Mover] {
    let now = eastern_time(now);
    daily_screen
        .last_success
        .as_ref()
        .filter(|result| {
            let sell_at = result.sell_at.datetime();
            sell_at.date() == now.date() && now < sell_at
        })
        .map_or(&[], |result| &result.movers)
}

// Log how much of each pick's option the bot can afford at the price the screen saw, which explains
// why it might not trade one.
pub fn log_picks(broker_state: &BrokerState, daily_screen: &DailyScreen, now: Timestamp) {
    let picks = picks(daily_screen, now);
    let Some(budget) = budget_per_pick(broker_state, picks) else {
        return;
    };
    for pick in picks {
        let price = f64::midpoint(pick.option.bid, pick.option.ask);
        info!(
            "The bot can afford {} of the {} {} at ${price:.2}, with a budget of ${budget:.2}.",
            affordable_quantity(budget, price),
            pick.contract.symbol,
            pick.option.name(),
        );
    }
}

// Update what each pick's option is worth, and forget the options that are no longer picked.
fn update_valuations(broker_state: &mut BrokerState, picks: &[Mover], now: Timestamp) {
    let mut valuations = mem::take(&mut broker_state.valuations);
    broker_state.valuations = picks
        .iter()
        .map(|pick| {
            // Leave the bot's own order out of the option's price. The stock's bid and ask can
            // cross for a moment, since they arrive separately, but the middle is still good.
            let contract_id = pick.option.contract.contract_id;
            let option = broker_state.quotes.get(&contract_id);
            let stock = broker_state.quotes.get(&pick.contract.contract_id);
            let mut valuation = valuations.remove(&contract_id).unwrap_or_default();
            valuation.update(
                now,
                option.and_then(|quoted| middle(quoted, open_order(broker_state, contract_id))),
                stock.and_then(|quoted| {
                    let positive = |price: &f64| *price > 0.0_f64;
                    let bid = quoted.quote.bid.filter(positive)?;
                    let ask = quoted.quote.ask.filter(positive)?;
                    Some(f64::midpoint(bid, ask))
                }),
                option
                    .and_then(|quoted| quoted.quote.model_greeks.as_ref())
                    .and_then(|greeks| greeks.delta),
            );
            (contract_id, valuation)
        })
        .collect();
}

// Plan the steps to the orders the bot wants. There are none outside market hours or before the
// initial snapshot of positions arrives, and none for a contract until its order and position
// settle.
fn plan_steps(broker_state: &BrokerState, daily_screen: &DailyScreen, now: Timestamp) -> Vec<Step> {
    // Wait until it's possible to trade and clear what the account holds.
    let sell_at = sell_start(daily_screen, now);
    let Some(positions) = &broker_state.positions else {
        return Vec::new();
    };
    if !market_open(sell_at, now) {
        return Vec::new();
    }

    // Consider every option that's picked, held, or being traded.
    let picks = picks(daily_screen, now);
    let picked = picks
        .iter()
        .map(|pick| (pick.option.contract.contract_id, &pick.option.contract))
        .collect::<BTreeMap<_, _>>();
    let held = positions
        .iter()
        .filter(|(_, holding)| holds_option(holding))
        .map(|(&contract_id, holding)| (contract_id, &holding.contract));
    let ordered = broker_state
        .open_orders
        .values()
        .map(|order| (order.contract.contract_id, &order.contract));
    let contracts = held
        .chain(ordered)
        .chain(picked.clone())
        .collect::<BTreeMap<_, _>>();

    // Plan the steps for each one.
    let budget = budget_per_pick(broker_state, picks);
    contracts
        .into_iter()
        .filter(|(contract_id, _)| {
            broker_state
                .last_changes
                .get(contract_id)
                .is_none_or(|&last_change| now >= last_change + SETTLE_DELAY)
        })
        .flat_map(|(contract_id, contract)| {
            // Sell what's held, or else buy what's picked while it's cheap. IBKR doesn't allow open
            // orders on both sides of the same option, so it's never both.
            let quoted = broker_state.quotes.get(&contract_id);
            let open_order = open_order(broker_state, contract_id);
            let value = broker_state
                .valuations
                .get(&contract_id)
                .and_then(|valuation| valuation.value);
            let holding = positions
                .get(&contract_id)
                .filter(|holding| holds_option(holding));
            let (side, order) = if let Some(holding) = holding {
                let limit = quoted.and_then(|quoted| sell_price(quoted, open_order, value));
                (
                    Some(Side::Sell),
                    limit.map(|limit| (holding.quantity, limit)),
                )
            } else if let Some(limit) = quoted
                .filter(|_| picked.contains_key(&contract_id))
                .and_then(|quoted| buy_price(quoted, open_order, value))
            {
                (
                    Some(Side::Buy),
                    budget.map(|budget| (affordable_quantity(budget, limit), limit)),
                )
            } else {
                (None, None)
            };
            plan_contract_steps(broker_state, contract, side, order, now)
        })
        .collect()
}

// Plan the steps to one open order for a contract, on the given side and with the given quantity
// and price, or to none if there's no side. If the quantity and price aren't known, as before the
// first quote arrives, any order on the right side stays as it is.
fn plan_contract_steps(
    broker_state: &BrokerState,
    contract: &Contract,
    side: Option<Side>,
    order: Option<(f64, f64)>,
    now: Timestamp,
) -> Vec<Step> {
    // Cancel every order but one on the right side.
    let (mut right, mut wrong) = broker_state
        .open_orders
        .iter()
        .filter(|(_, order)| order.contract.contract_id == contract.contract_id)
        .partition::<Vec<_>, _>(|(_, order)| Some(order.side) == side && !order.canceling);
    wrong.extend(right.split_off(right.len().min(1_usize)));
    if !wrong.is_empty() {
        return wrong
            .into_iter()
            .map(|(&order_id, _)| Step::Cancel { order_id })
            .collect();
    }

    // Stop if there's nothing to order.
    let (Some(side), Some((quantity, limit))) = (side, order) else {
        return Vec::new();
    };
    if quantity < 1.0_f64 {
        return Vec::new();
    }

    // Place an order if there isn't one, unless the last one was refused recently.
    let Some((&order_id, order)) = right.first().copied() else {
        let refused = broker_state
            .refusals
            .get(&contract.contract_id)
            .is_some_and(|&refused_at| now < refused_at + TRADE_INTERVAL);
        return if refused {
            Vec::new()
        } else {
            vec![Step::Place {
                contract: Box::new(smart_routed(contract)),
                side,
                quantity,
                limit,
            }]
        };
    };

    // Otherwise, reprice it if it's had its price for long enough. Resize a sell right away, so it
    // covers exactly what's held, but only resize a buy along with its price.
    let (interval, min_change) = match side {
        Side::Buy => (TRADE_INTERVAL, 0.0_f64),
        Side::Sell => (SELL_INTERVAL, MIN_SELL_CHANGE * order.price),
    };
    let reprice = now >= order.priced_at + interval
        && differs(limit, order.price)
        && (limit - order.price).abs() >= min_change;
    let resize = side == Side::Sell && differs(quantity, order.remaining_quantity);
    if reprice || resize {
        vec![Step::Change {
            order_id,
            remaining_quantity: quantity,
            limit: if reprice { limit } else { order.price },
        }]
    } else {
        Vec::new()
    }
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

// Say whether the market is open, given when to start selling that day.
fn market_open(sell_at: DateTime, now: Timestamp) -> bool {
    let now = eastern_time(now);
    !matches!(now.weekday(), Weekday::Saturday | Weekday::Sunday)
        && (now.date().to_datetime(USUAL_OPEN_TIME)..sell_at + SELLING_DURATION).contains(&now)
}

// Divide the budget equally among the picks, if the account's equity is known.
fn budget_per_pick(broker_state: &BrokerState, picks: &[Mover]) -> Option<f64> {
    let count = u32::try_from(picks.len()).ok()?;
    Some(broker_state.net_liquidation? * BUDGET / f64::from(count))
}

// Count how many contracts a budget affords at a price.
fn affordable_quantity(budget: f64, price: f64) -> f64 {
    (budget / (price * SHARES_PER_CONTRACT)).floor()
}

// Say whether a holding is a long position in an option.
fn holds_option(holding: &Holding) -> bool {
    holding.contract.security_type == Some(SecurityType::Option) && holding.quantity > 0.0_f64
}

// Find the bot's open order for a contract. The bot cancels any others.
fn open_order(broker_state: &BrokerState, contract_id: i32) -> Option<&BrokerOrder> {
    broker_state
        .open_orders
        .values()
        .find(|order| order.contract.contract_id == contract_id)
}

// Get the price to buy an option at, given the bot's open order for it, if any, and what it's
// worth. That's halfway between the bid and the ask, rounded down to a price the option accepts,
// but only if the option is cheap and its spread is tight. A buy that's already open stays until
// the option is worth less than that.
fn buy_price(
    quoted: &QuotedContract,
    order: Option<&BrokerOrder>,
    value: Option<f64>,
) -> Option<f64> {
    // Forgive floating-point error, since spreads of exactly the maximum are common.
    let (middle, value) = (middle(quoted, order)?, value?);
    let wanted = if order.is_some_and(|order| order.side == Side::Buy) {
        value >= middle
    } else {
        value >= middle * (1.0_f64 + MIN_EDGE)
            && half_spread(quoted, order)? * 2.0_f64 <= middle * MAX_SPREAD + 1e-6_f64
    };
    wanted.then(|| round_to_tick(middle, quoted, f64::floor))
}

// Get the price to sell an option at, given the bot's open order for it, if any, and what it's
// worth, if that's known. That's halfway between the bid and the ask, or what the option is worth
// if that's more, rounded up to a price the option accepts. Without a middle, it's the ask. If the
// ask is the bot's own, that leaves the order alone.
fn sell_price(
    quoted: &QuotedContract,
    order: Option<&BrokerOrder>,
    value: Option<f64>,
) -> Option<f64> {
    middle(quoted, order).map_or_else(
        || ask(quoted),
        |middle| {
            Some(round_to_tick(
                value.map_or(middle, |value| middle.max(value)),
                quoted,
                f64::ceil,
            ))
        },
    )
}

// Get the price halfway between what others bid and ask, given the bot's open order for the
// contract, if any. The bot's own order is often the best bid or ask. Counting it would make the
// bot chase itself, so in that case this goes by the other side of the quote and the spread from
// when the bot priced the order.
fn middle(quoted: &QuotedContract, order: Option<&BrokerOrder>) -> Option<f64> {
    let (bid, ask) = (bid(quoted)?, ask(quoted)?);
    let half_spread = half_spread(quoted, order)?;
    Some(match order.filter(|order| leads_quote(quoted, order)) {
        Some(order) if order.side == Side::Buy => ask - half_spread,
        _ => bid + half_spread,
    })
}

// Get half the distance between what others bid and ask, given the bot's open order for the
// contract, if any. If the order hides one of those, this is what it was when the bot priced the
// order, if that's known.
fn half_spread(quoted: &QuotedContract, order: Option<&BrokerOrder>) -> Option<f64> {
    let (bid, ask) = (bid(quoted)?, ask(quoted)?);
    order
        .filter(|order| leads_quote(quoted, order))
        .map_or(Some((ask - bid) / 2.0_f64), |order| order.half_spread)
}

// Say whether an order is at the best price on its side of the quote.
fn leads_quote(quoted: &QuotedContract, order: &BrokerOrder) -> bool {
    match order.side {
        Side::Buy => bid(quoted),
        Side::Sell => ask(quoted),
    }
    .is_some_and(|best| !differs(best, order.price))
}

// Round a price to one the option accepts, in the direction of the given function. The option
// accepts fine ticks if its bid or ask is between coarse ones.
fn round_to_tick(price: f64, quoted: &QuotedContract, round: fn(f64) -> f64) -> f64 {
    let pick = |ticks: (f64, f64), price| {
        if price < TICK_BREAK { ticks.0 } else { ticks.1 }
    };
    let fine = [bid(quoted), ask(quoted)]
        .into_iter()
        .flatten()
        .any(|quoted| {
            let ticks = quoted / pick(COARSE_TICKS, quoted);
            (ticks - ticks.round()).abs() > 0.01_f64
        });
    let tick = pick(if fine { FINE_TICKS } else { COARSE_TICKS }, price);

    // Don't let floating-point error push a price that's already on a tick to the next one.
    let ticks = price / tick;
    let nearest = ticks.round();
    let ticks = if (ticks - nearest).abs() < 1e-6_f64 {
        nearest
    } else {
        round(ticks)
    };
    (ticks * tick * 100.0_f64).round() / 100.0_f64
}

// Get the highest price anyone is bidding, if there's an ask as well and the two aren't crossed.
fn bid(quoted: &QuotedContract) -> Option<f64> {
    let ask = ask(quoted)?;
    quoted.quote.bid.filter(|&bid| bid > 0.0_f64 && bid <= ask)
}

// Get the lowest price anyone is asking. There may be no bid, as when an option is nearly
// worthless.
fn ask(quoted: &QuotedContract) -> Option<f64> {
    quoted.quote.ask.filter(|&ask| ask > 0.0_f64)
}

// Say whether two prices or quantities differ by more than rounding.
fn differs(left: f64, right: f64) -> bool {
    (left - right).abs() >= 0.005_f64
}

// Place a limit order, tagged as the bot's. A dry run tracks it as open but doesn't send it.
async fn place_order(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    contract: Contract,
    side: Side,
    quantity: f64,
    limit: f64,
) -> Result<(), Box<dyn Error>> {
    // Track the order before sending it, so the bot sees it even before IBKR reports it.
    let description = format!(
        "{side} {quantity} {} at ${limit:.2}",
        contract_name(&contract),
    );
    let order_ref = format!("{ORDER_REF_PREFIX}{}", Uuid::new_v4().simple());
    let order_id = client.next_order_id();
    let dry_run = {
        let mut shared_state = shared_state.write().await;
        let now = Timestamp::now();
        shared_state
            .broker
            .last_changes
            .insert(contract.contract_id, now);
        shared_state.broker.order_requests += 1;
        let half_spread = shared_state
            .broker
            .quotes
            .get(&contract.contract_id)
            .and_then(|quoted| half_spread(quoted, None));
        shared_state.broker.open_orders.insert(
            order_id,
            BrokerOrder {
                order_ref: order_ref.clone(),
                contract: contract.clone(),
                perm_id: None,
                price: limit,
                side,
                filled_quantity: 0.0_f64,
                remaining_quantity: quantity,
                priced_at: now,
                half_spread,
                canceling: false,
            },
        );
        shared_state.dry_run
    };

    // Send it, unless this is a dry run.
    if dry_run {
        info!("Dry run: would place order {order_id} to {description}.");
        return Ok(());
    }
    send_limit_order(
        client, order_id, &order_ref, &contract, side, quantity, limit,
    )
    .await?;
    info!("Placed order {order_id} to {description}.");

    Ok(())
}

// Change how much of an open order remains and its limit price, keeping everything else about it. A
// dry run only changes the tracked order.
async fn change_order(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    order_id: i32,
    remaining_quantity: f64,
    limit: f64,
) -> Result<(), Box<dyn Error>> {
    // Look up the order and record the change.
    let (order_ref, contract, side, filled_quantity, dry_run) = {
        let mut shared_state = shared_state.write().await;
        let dry_run = shared_state.dry_run;
        let now = Timestamp::now();
        let broker_state = &mut shared_state.broker;
        let Some(order) = broker_state.open_orders.get_mut(&order_id) else {
            return Ok(());
        };
        broker_state
            .last_changes
            .insert(order.contract.contract_id, now);
        broker_state.order_requests += 1;
        order.half_spread = broker_state
            .quotes
            .get(&order.contract.contract_id)
            .and_then(|quoted| half_spread(quoted, Some(order)));
        if differs(limit, order.price) {
            order.priced_at = now;
        }
        order.price = limit;
        order.remaining_quantity = remaining_quantity;
        (
            order.order_ref.clone(),
            order.contract.clone(),
            order.side,
            order.filled_quantity,
            dry_run,
        )
    };

    // Resend the order, giving its total quantity, filled contracts included, unless this is a dry
    // run.
    let description = format!("{remaining_quantity} remaining at ${limit:.2}");
    if dry_run {
        info!("Dry run: would change order {order_id} to {description}.");
        return Ok(());
    }
    send_limit_order(
        client,
        order_id,
        &order_ref,
        &contract,
        side,
        filled_quantity + remaining_quantity,
        limit,
    )
    .await?;
    info!("Changed order {order_id} to {description}.");

    Ok(())
}

// Ask IBKR to cancel an order. The order stays tracked until IBKR reports that it's over. A dry run
// only stops tracking it.
async fn cancel_order(
    client: &Client,
    shared_state: &RwLock<SharedState>,
    order_id: i32,
) -> Result<(), Box<dyn Error>> {
    // Record that the bot wants the order canceled.
    let dry_run = {
        let mut shared_state = shared_state.write().await;
        let dry_run = shared_state.dry_run;
        let broker_state = &mut shared_state.broker;
        let Some(order) = broker_state.open_orders.get_mut(&order_id) else {
            return Ok(());
        };
        order.canceling = true;
        broker_state
            .last_changes
            .insert(order.contract.contract_id, Timestamp::now());
        broker_state.order_requests += 1;
        if dry_run {
            remove_open_order(broker_state, order_id, None);
        }
        dry_run
    };

    // Cancel it, unless this is a dry run.
    if dry_run {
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
        Step, affordable_quantity, market_open, picks, plan_steps, sell_start, update_valuations,
    };
    use crate::{
        daily_screen::{DailyScreen, ScreenResult},
        options::tests::quoted_put,
        run::{
            BrokerOrder, BrokerState, Holding, QuotedContract, Side, initial_broker_state,
            smart_routed,
        },
        screen::Mover,
    };
    use ibapi::{
        contracts::{Contract, OptionComputation, SecurityType},
        market_data::realtime::Quote,
    };
    use jiff::{SignedDuration, Timestamp, civil::date};
    use std::collections::BTreeMap;

    // Trade at this moment unless a test says otherwise. It's an hour after the example screen.
    const NOON: &str = "2026-12-17T12:00:00-05:00";

    // Parse a moment with its offset from UTC.
    fn at(text: &str) -> Timestamp {
        text.parse().unwrap()
    }

    // Build an option contract with an ID.
    fn option(contract_id: i32) -> Contract {
        Contract {
            contract_id,
            ..quoted_put("A", 1.9_f64, 2.1_f64).contract
        }
    }

    // Finish a screen that picked options with the given contract IDs, on a day when selling starts
    // at 3:30 PM.
    fn screen(contract_ids: &[i32]) -> DailyScreen {
        DailyScreen {
            last_success: Some(ScreenResult {
                at: "2026-12-17T11:00:00-05:00[-05:00]".parse().unwrap(),
                sell_at: "2026-12-17T15:30:00-05:00[-05:00]".parse().unwrap(),
                movers: contract_ids
                    .iter()
                    .map(|&contract_id| {
                        let mut quoted = quoted_put("A", 1.9_f64, 2.1_f64);
                        quoted.contract = option(contract_id);
                        Mover {
                            contract: Contract::stock("A").build(),
                            quote: Quote::default(),
                            option: quoted,
                        }
                    })
                    .collect(),
                skipped: Vec::new(),
            }),
            ..DailyScreen::default()
        }
    }

    // Build an account with $10,000 of equity and nothing in it, in a market where every option in
    // the tests is quoted at $1.90 bid and $2.10 ask. Nothing is known about what they're worth.
    fn account() -> BrokerState {
        let mut quote = Quote::default();
        quote.bid = Some(1.9_f64);
        quote.ask = Some(2.1_f64);
        BrokerState {
            positions: Some(BTreeMap::new()),
            net_liquidation: Some(10_000.0_f64),
            quotes: (101_i32..=104_i32)
                .map(|contract_id| {
                    (
                        contract_id,
                        QuotedContract {
                            contract: option(contract_id),
                            quote: quote.clone(),
                            updated_at: None,
                        },
                    )
                })
                .collect(),
            ..initial_broker_state()
        }
    }

    // Hold a quantity of an option.
    fn hold(broker_state: &mut BrokerState, contract_id: i32, quantity: f64) {
        broker_state.positions.as_mut().unwrap().insert(
            contract_id,
            Holding {
                contract: option(contract_id),
                quantity,
            },
        );
    }

    // Decide what the picked options are worth.
    fn value(broker_state: &mut BrokerState, contract_ids: &[i32], value: f64) {
        for &contract_id in contract_ids {
            broker_state
                .valuations
                .entry(contract_id)
                .or_default()
                .value = Some(value);
        }
    }

    // Quote every option in the account at the given prices.
    fn quote(broker_state: &mut BrokerState, bid: f64, ask: f64) {
        for quoted in broker_state.quotes.values_mut() {
            quoted.quote.bid = Some(bid);
            quoted.quote.ask = Some(ask);
        }
    }

    // Open an order for an option, priced long ago.
    fn open(
        broker_state: &mut BrokerState,
        order_id: i32,
        contract_id: i32,
        side: Side,
        price: f64,
        remaining_quantity: f64,
    ) {
        broker_state.open_orders.insert(
            order_id,
            BrokerOrder {
                order_ref: "stockholm:test".to_string(),
                contract: option(contract_id),
                perm_id: None,
                price,
                side,
                filled_quantity: 0.0_f64,
                remaining_quantity,
                priced_at: Timestamp::UNIX_EPOCH,
                half_spread: None,
                canceling: false,
            },
        );
    }

    // Describe the placement of an order.
    fn place(contract_id: i32, side: Side, quantity: f64, limit: f64) -> Step {
        Step::Place {
            contract: Box::new(smart_routed(&option(contract_id))),
            side,
            quantity,
            limit,
        }
    }

    #[test]
    fn buy_each_cheap_pick_with_an_equal_share() {
        // Share 40% of $10,000 between two picks and then four, bidding halfway between the bid and
        // the ask. At $200 a contract, $2,000 buys 10 contracts and $1,000 buys 5.
        let four = [101_i32, 102_i32, 103_i32, 104_i32];
        let mut broker_state = account();
        value(&mut broker_state, &four, 2.1_f64);
        assert_eq!(
            plan_steps(&broker_state, &screen(&[101_i32, 102_i32]), at(NOON)),
            [101_i32, 102_i32].map(|id| place(id, Side::Buy, 10.0_f64, 2.0_f64)),
        );
        assert_eq!(
            plan_steps(&broker_state, &screen(&four), at(NOON)),
            four.map(|id| place(id, Side::Buy, 5.0_f64, 2.0_f64)),
        );
    }

    #[test]
    fn buy_only_while_an_option_is_cheap() {
        // Start bidding only if the option is worth 1% more than its price.
        let daily_screen = screen(&[101_i32]);
        let mut broker_state = account();
        value(&mut broker_state, &[101_i32], 2.01_f64);
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            Vec::new(),
        );
        value(&mut broker_state, &[101_i32], 2.03_f64);
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            vec![place(101_i32, Side::Buy, 20.0_f64, 2.0_f64)],
        );

        // Then have that bid open, and the best one. Keep it as long as the option is worth its
        // price, and otherwise cancel it, however recently it was priced.
        quote(&mut broker_state, 2.0_f64, 2.1_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Buy,
            2.0_f64,
            20.0_f64,
        );
        let order = broker_state.open_orders.get_mut(&1_i32).unwrap();
        order.priced_at = at(NOON);
        order.half_spread = Some(0.1_f64);
        value(&mut broker_state, &[101_i32], 2.01_f64);
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            Vec::new(),
        );
        value(&mut broker_state, &[101_i32], 1.99_f64);
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            vec![Step::Cancel { order_id: 1_i32 }],
        );

        // Cancel it too if there's no telling what the option is worth.
        broker_state.valuations.clear();
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            vec![Step::Cancel { order_id: 1_i32 }],
        );
    }

    #[test]
    fn buy_nothing_unaffordable_unknown_or_with_a_wide_spread() {
        // Skip picks when one contract costs more than its share, when the spread is too wide, or
        // when the equity, the quote, the option's value, or the positions aren't known.
        let daily_screen = screen(&[101_i32]);
        let plan = |change: fn(&mut BrokerState)| {
            let mut broker_state = account();
            value(&mut broker_state, &[101_i32], 2.5_f64);
            change(&mut broker_state);
            plan_steps(&broker_state, &daily_screen, at(NOON))
        };
        assert_eq!(plan(|_| {}).len(), 1_usize);
        assert_eq!(
            plan(|state| state.net_liquidation = Some(400.0_f64)),
            Vec::new(),
        );
        assert_eq!(plan(|state| quote(state, 1.8_f64, 2.1_f64)), Vec::new());
        assert_eq!(plan(|state| state.net_liquidation = None), Vec::new());
        assert_eq!(plan(|state| state.quotes.clear()), Vec::new());
        assert_eq!(plan(|state| state.valuations.clear()), Vec::new());
        assert_eq!(plan(|state| state.positions = None), Vec::new());
    }

    #[test]
    fn value_picks_from_their_quotes() {
        // Pick an option that gains 50 cents for each dollar its stock loses, and have the bot's
        // own bid between what others bid and ask.
        let mut broker_state = account();
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Buy,
            2.0_f64,
            20.0_f64,
        );
        broker_state
            .open_orders
            .get_mut(&1_i32)
            .unwrap()
            .half_spread = Some(0.1_f64);
        let quoted = broker_state.quotes.get_mut(&101_i32).unwrap();
        quoted.quote.bid = Some(2.0_f64);
        quoted.quote.model_greeks = Some(OptionComputation {
            delta: Some(-0.5_f64),
            ..OptionComputation::default()
        });
        let mut daily_screen = screen(&[101_i32]);
        daily_screen.last_success.as_mut().unwrap().movers[0]
            .contract
            .contract_id = 201_i32;

        // Quote the stock at $100 for 3 minutes, and then at $99.
        let mut update = |second, stock| {
            let mut quote = Quote::default();
            quote.bid = Some(stock - 0.01_f64);
            quote.ask = Some(stock + 0.01_f64);
            broker_state.quotes.insert(
                201_i32,
                QuotedContract {
                    contract: Contract::stock("A").build(),
                    quote,
                    updated_at: None,
                },
            );
            let now = at(NOON) + SignedDuration::from_secs(second);
            update_valuations(&mut broker_state, picks(&daily_screen, now), now);
            broker_state.valuations[&101_i32].value
        };
        for second in 0_i64..180_i64 {
            assert_eq!(update(second, 100.0_f64), None);
        }
        assert!((update(180_i64, 99.0_f64).unwrap() - 2.5_f64).abs() < 1e-9_f64);

        // Forget it once it's no longer picked.
        update_valuations(&mut broker_state, &[], at(NOON));
        assert!(broker_state.valuations.is_empty());
    }

    #[test]
    fn sell_halfway_between_the_bid_and_the_ask() {
        // Hold one option that was picked and one that wasn't.
        let mut broker_state = account();
        for contract_id in [101_i32, 102_i32] {
            hold(&mut broker_state, contract_id, 3.0_f64);
        }
        assert_eq!(
            plan_steps(&broker_state, &screen(&[101_i32]), at(NOON)),
            [101_i32, 102_i32].map(|id| place(id, Side::Sell, 3.0_f64, 2.0_f64)),
        );
    }

    #[test]
    fn sell_at_what_an_option_is_worth_if_that_is_more() {
        // Hold an option that's picked, so its value is known.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 3.0_f64);
        for (worth, limit) in [(1.8_f64, 2.0_f64), (2.12_f64, 2.15_f64)] {
            value(&mut broker_state, &[101_i32], worth);
            assert_eq!(
                plan_steps(&broker_state, &screen(&[101_i32]), at(NOON)),
                vec![place(101_i32, Side::Sell, 3.0_f64, limit)],
            );
        }
    }

    #[test]
    fn sell_at_prices_the_option_accepts() {
        // Round up to a nickel or a dime unless the quote shows finer prices.
        for (bid, ask, limit) in [
            (1.9_f64, 2.15_f64, 2.05_f64),
            (1.9_f64, 1.95_f64, 1.95_f64),
            (1.91_f64, 2.14_f64, 2.03_f64),
            (0.64_f64, 0.67_f64, 0.66_f64),
            (2.9_f64, 3.2_f64, 3.1_f64),
            (4.1_f64, 4.4_f64, 4.3_f64),
            (4.15_f64, 4.4_f64, 4.3_f64),
            (4.05_f64, 4.4_f64, 4.25_f64),
        ] {
            let mut broker_state = account();
            hold(&mut broker_state, 101_i32, 3.0_f64);
            quote(&mut broker_state, bid, ask);
            assert_eq!(
                plan_steps(&broker_state, &screen(&[]), at(NOON)),
                vec![place(101_i32, Side::Sell, 3.0_f64, limit)],
            );
        }
    }

    #[test]
    fn never_undercut_its_own_sell() {
        // Have a sell open that became the ask after it was priced between $1.90 and $2.10.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 3.0_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Sell,
            2.0_f64,
            3.0_f64,
        );
        broker_state
            .open_orders
            .get_mut(&1_i32)
            .unwrap()
            .half_spread = Some(0.1_f64);
        let mut plan = |bid, ask| {
            quote(&mut broker_state, bid, ask);
            plan_steps(&broker_state, &screen(&[]), at(NOON))
        };
        let change = |limit| {
            vec![Step::Change {
                order_id: 1_i32,
                remaining_quantity: 3.0_f64,
                limit,
            }]
        };

        // Leave it alone while the bid holds, and otherwise stay as far above the bid as before.
        assert_eq!(plan(1.9_f64, 2.0_f64), Vec::new());
        assert_eq!(plan(1.8_f64, 2.0_f64), change(1.9_f64));
        assert_eq!(plan(1.95_f64, 2.0_f64), change(2.05_f64));

        // Go by the ask once it's someone else's.
        assert_eq!(plan(1.7_f64, 1.9_f64), change(1.8_f64));

        // Leave it alone if the bot never saw what others ask.
        broker_state
            .open_orders
            .get_mut(&1_i32)
            .unwrap()
            .half_spread = None;
        quote(&mut broker_state, 1.8_f64, 2.0_f64);
        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at(NOON)),
            Vec::new(),
        );
    }

    #[test]
    fn sell_without_a_bid_but_never_buy_without_one() {
        // Hold one option and pick another, neither of which anyone is bidding for.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 3.0_f64);
        for quoted in broker_state.quotes.values_mut() {
            quoted.quote.bid = None;
        }

        assert_eq!(
            plan_steps(&broker_state, &screen(&[102_i32]), at(NOON)),
            vec![place(101_i32, Side::Sell, 3.0_f64, 2.1_f64)],
        );
    }

    #[test]
    fn sell_only_long_options() {
        // Hold a short option and a stock.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, -1.0_f64);
        hold(&mut broker_state, 102_i32, 40.0_f64);
        broker_state
            .positions
            .as_mut()
            .unwrap()
            .get_mut(&102_i32)
            .unwrap()
            .contract
            .security_type = Some(SecurityType::Stock);

        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at(NOON)),
            Vec::new(),
        );
    }

    #[test]
    fn cancel_the_rest_of_a_buy_before_selling() {
        // Fill part of a buy.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 2.0_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Buy,
            2.0_f64,
            8.0_f64,
        );
        let daily_screen = screen(&[101_i32]);
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            vec![Step::Cancel { order_id: 1_i32 }],
        );

        // Sell only once the buy is over.
        broker_state.open_orders.clear();
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            vec![place(101_i32, Side::Sell, 2.0_f64, 2.0_f64)],
        );
    }

    #[test]
    fn stop_buying_before_the_close() {
        // Have a sell open for what's held and a buy open for another option.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 2.0_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Sell,
            2.0_f64,
            2.0_f64,
        );
        open(
            &mut broker_state,
            2_i32,
            102_i32,
            Side::Buy,
            2.0_f64,
            10.0_f64,
        );
        value(&mut broker_state, &[102_i32], 2.1_f64);
        let daily_screen = screen(&[101_i32, 102_i32]);

        // Leave both alone until it's time to sell. Then cancel only the buy.
        assert_eq!(
            plan_steps(
                &broker_state,
                &daily_screen,
                at("2026-12-17T15:29:59-05:00"),
            ),
            Vec::new(),
        );
        assert_eq!(
            plan_steps(
                &broker_state,
                &daily_screen,
                at("2026-12-17T15:30:00-05:00"),
            ),
            vec![Step::Cancel { order_id: 2_i32 }],
        );
    }

    #[test]
    fn reprice_a_buy_only_after_a_while() {
        // Have a buy open below the bid, priced 5 minutes ago, for an option that's still cheap.
        let mut broker_state = account();
        value(&mut broker_state, &[101_i32], 2.1_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Buy,
            1.8_f64,
            22.0_f64,
        );
        broker_state.open_orders.get_mut(&1_i32).unwrap().priced_at =
            at("2026-12-17T11:55:00-05:00");
        let daily_screen = screen(&[101_i32]);

        // Wait the full 5 minutes. Then move the buy to the middle, with as many contracts as the
        // budget affords there.
        assert_eq!(
            plan_steps(
                &broker_state,
                &daily_screen,
                at("2026-12-17T11:59:59-05:00"),
            ),
            Vec::new(),
        );
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            vec![Step::Change {
                order_id: 1_i32,
                remaining_quantity: 20.0_f64,
                limit: 2.0_f64,
            }],
        );

        // Leave it alone when it's already there.
        broker_state.open_orders.get_mut(&1_i32).unwrap().price = 2.0_f64;
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            Vec::new(),
        );
    }

    #[test]
    fn reprice_a_sell_sooner() {
        // Have a sell open above the middle price, priced 30 seconds ago.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 2.0_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Sell,
            2.2_f64,
            2.0_f64,
        );
        broker_state.open_orders.get_mut(&1_i32).unwrap().priced_at =
            at("2026-12-17T11:59:30-05:00");

        // Wait the full 30 seconds, and then move it to the middle.
        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at("2026-12-17T11:59:59-05:00")),
            Vec::new(),
        );
        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at(NOON)),
            vec![Step::Change {
                order_id: 1_i32,
                remaining_quantity: 2.0_f64,
                limit: 2.0_f64,
            }],
        );

        // Leave it alone when its price would barely change.
        broker_state.open_orders.get_mut(&1_i32).unwrap().price = 2.03_f64;
        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at(NOON)),
            Vec::new(),
        );
    }

    #[test]
    fn resize_a_sell_right_away() {
        // Hold more than a sell priced a moment ago covers, as when a buy fills while it's being
        // canceled.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 5.0_f64);
        open(
            &mut broker_state,
            1_i32,
            101_i32,
            Side::Sell,
            2.3_f64,
            2.0_f64,
        );
        broker_state.open_orders.get_mut(&1_i32).unwrap().priced_at = at(NOON);

        // Cover the rest without changing the price.
        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at(NOON)),
            vec![Step::Change {
                order_id: 1_i32,
                remaining_quantity: 5.0_f64,
                limit: 2.3_f64,
            }],
        );
    }

    #[test]
    fn keep_one_order_per_option() {
        // Open two sells for one holding, and a buy for an option that isn't picked.
        let mut broker_state = account();
        hold(&mut broker_state, 101_i32, 2.0_f64);
        for order_id in [1_i32, 2_i32] {
            open(
                &mut broker_state,
                order_id,
                101_i32,
                Side::Sell,
                2.1_f64,
                1.0_f64,
            );
        }
        open(
            &mut broker_state,
            3_i32,
            102_i32,
            Side::Buy,
            1.9_f64,
            5.0_f64,
        );

        assert_eq!(
            plan_steps(&broker_state, &screen(&[]), at(NOON)),
            vec![
                Step::Cancel { order_id: 2_i32 },
                Step::Cancel { order_id: 3_i32 },
            ],
        );
    }

    #[test]
    fn wait_for_an_option_to_settle_and_after_a_refusal() {
        // Wait 10 seconds after a change to the option's order or position, but not another's.
        let daily_screen = screen(&[101_i32]);
        let mut broker_state = account();
        value(&mut broker_state, &[101_i32], 2.1_f64);
        for (contract_id, seconds, steps) in [
            (101_i32, 9_i64, 0_usize),
            (101_i32, 10_i64, 1_usize),
            (102_i32, 9_i64, 1_usize),
        ] {
            broker_state.last_changes =
                BTreeMap::from([(contract_id, at(NOON) - SignedDuration::from_secs(seconds))]);
            assert_eq!(
                plan_steps(&broker_state, &daily_screen, at(NOON)).len(),
                steps,
            );
        }

        // Wait 5 minutes after an order for the option is refused.
        broker_state
            .refusals
            .insert(101_i32, at("2026-12-17T11:55:01-05:00"));
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            Vec::new(),
        );
        broker_state
            .refusals
            .insert(101_i32, at("2026-12-17T11:55:00-05:00"));
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)).len(),
            1_usize,
        );
    }

    #[test]
    fn pick_only_from_todays_screen_until_it_is_time_to_sell() {
        let daily_screen = screen(&[101_i32]);
        let count = |now| picks(&daily_screen, at(now)).len();
        assert_eq!(count("2026-12-17T11:00:01-05:00"), 1_usize);
        assert_eq!(count("2026-12-17T15:29:59-05:00"), 1_usize);
        assert_eq!(count("2026-12-17T15:30:00-05:00"), 0_usize);
        assert_eq!(count("2026-12-18T11:00:00-05:00"), 0_usize);
        assert_eq!(picks(&DailyScreen::default(), at(NOON)), []);
    }

    #[test]
    fn trade_only_while_the_market_is_open() {
        // Follow the usual hours.
        let sell_at = date(2026, 12, 17).at(15, 30, 0, 0);
        assert!(!market_open(sell_at, at("2026-12-17T09:29:59-05:00")));
        assert!(market_open(sell_at, at("2026-12-17T09:30:00-05:00")));
        assert!(market_open(sell_at, at("2026-12-17T15:59:59-05:00")));
        assert!(!market_open(sell_at, at("2026-12-17T16:00:00-05:00")));

        // Stop at an early close.
        let sell_at = date(2026, 12, 24).at(12, 30, 0, 0);
        assert!(market_open(sell_at, at("2026-12-24T12:59:59-05:00")));
        assert!(!market_open(sell_at, at("2026-12-24T13:00:00-05:00")));

        // Never trade on a weekend.
        let sell_at = date(2026, 12, 19).at(15, 30, 0, 0);
        assert!(!market_open(sell_at, at("2026-12-19T12:00:00-05:00")));
    }

    #[test]
    fn plan_when_to_sell_from_todays_screen() {
        // Finish a screen on a day when the market closes early.
        let daily_screen = DailyScreen {
            last_success: Some(ScreenResult {
                at: "2026-12-24T10:32:00-05:00[-05:00]".parse().unwrap(),
                sell_at: "2026-12-24T12:30:00-05:00[-05:00]".parse().unwrap(),
                movers: Vec::new(),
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
    fn afford_whole_contracts() {
        assert_eq!(affordable_quantity(1_000.0_f64, 1.9_f64), 5.0_f64);
        assert_eq!(affordable_quantity(190.0_f64, 1.9_f64), 1.0_f64);
        assert_eq!(affordable_quantity(189.0_f64, 1.9_f64), 0.0_f64);
    }
}
