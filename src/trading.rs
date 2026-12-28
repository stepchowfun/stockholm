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
use std::{collections::BTreeMap, error::Error};
use tokio::sync::{RwLock, watch};
use uuid::Uuid;

// The bot's orders carry references with this prefix, which tells them apart from other orders.
pub const ORDER_REF_PREFIX: &str = "stockholm:";

// The day's picks share this fraction of the account's equity equally.
const BUDGET: f64 = 0.4_f64;

// A buy keeps its price for at least this long, to give the market time to come to it. After an
// order is refused, the bot also waits this long before it tries that option again.
const TRADE_INTERVAL: SignedDuration = SignedDuration::from_mins(5);

// A sell follows the market more closely, since what the bot holds can lose value quickly. IBKR
// frowns on changing orders much more often than they fill, so it still keeps its price for this
// long.
const SELL_INTERVAL: SignedDuration = SignedDuration::from_secs(30);

// Fills and position changes arrive separately, so the bot waits this long after either, or after
// it sends anything, before it trades, for the account's orders and positions to agree.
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
    // Decide what to do under one lock.
    let steps = plan_steps(
        &shared_state.read().await.broker,
        &daily_screen.borrow(),
        Timestamp::now(),
    );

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
        info!(
            "The bot can afford {} of the {} {} at ${:.2}, with a budget of ${budget:.2}.",
            affordable_quantity(budget, pick.option.bid),
            pick.contract.symbol,
            pick.option.name(),
            pick.option.bid,
        );
    }
}

// Plan the steps to the orders the bot wants. There are none outside market hours, before the
// initial snapshot of positions arrives, or until the account's orders and positions settle.
fn plan_steps(broker_state: &BrokerState, daily_screen: &DailyScreen, now: Timestamp) -> Vec<Step> {
    // Wait until it's possible to trade and clear what the account holds.
    let sell_at = sell_start(daily_screen, now);
    let Some(positions) = &broker_state.positions else {
        return Vec::new();
    };
    if !market_open(sell_at, now)
        || broker_state
            .last_change
            .is_some_and(|last_change| now < last_change + SETTLE_DELAY)
    {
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
        .flat_map(|(contract_id, contract)| {
            // Sell what's held, or else buy what's picked. IBKR doesn't allow open orders on both
            // sides of the same option, so it's never both.
            let quoted = broker_state.quotes.get(&contract_id);
            let holding = positions
                .get(&contract_id)
                .filter(|holding| holds_option(holding));
            let (side, order) = match holding {
                Some(holding) => (
                    Some(Side::Sell),
                    quoted
                        .and_then(|quoted| sell_price(quoted, open_sell(broker_state, contract_id)))
                        .map(|limit| (holding.quantity, limit)),
                ),
                None if picked.contains_key(&contract_id) => (
                    Some(Side::Buy),
                    budget
                        .zip(quoted.and_then(bid))
                        .map(|(budget, bid)| (affordable_quantity(budget, bid), bid)),
                ),
                None => (None, None),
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
    let interval = match side {
        Side::Buy => TRADE_INTERVAL,
        Side::Sell => SELL_INTERVAL,
    };
    let reprice = now >= order.priced_at + interval && differs(limit, order.price);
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

// Find the bot's open order to sell a contract.
fn open_sell(broker_state: &BrokerState, contract_id: i32) -> Option<&BrokerOrder> {
    broker_state
        .open_orders
        .values()
        .find(|order| order.contract.contract_id == contract_id && order.side == Side::Sell)
}

// Get the price to sell at: halfway between the bid and the ask, rounded up to a price the option
// accepts, or the ask if there's no bid. The bot may already have an order open to sell it.
fn sell_price(quoted: &QuotedContract, order: Option<&BrokerOrder>) -> Option<f64> {
    // Use the ask if there's no middle to find. If the ask is the bot's own, that leaves the order
    // alone.
    let ask = ask(quoted)?;
    let Some((bid, half_spread)) = bid(quoted).zip(half_spread(quoted, order)) else {
        return Some(ask);
    };

    // Round up, but don't ask for more than others do.
    let price = round_up_to_tick(bid + half_spread, bid, ask);
    Some(if own_ask(ask, order).is_some() {
        price
    } else {
        price.min(ask)
    })
}

// Get half the distance between the bid and what others ask, given the bot's open order to sell the
// option, if any. The bot's own order is often the lowest ask. Counting it would make the bot
// undercut itself until it reached the bid, so in that case this is what it was when the bot priced
// the order.
fn half_spread(quoted: &QuotedContract, order: Option<&BrokerOrder>) -> Option<f64> {
    let (bid, ask) = (bid(quoted)?, ask(quoted)?);
    own_ask(ask, order).map_or(Some((ask - bid) / 2.0_f64), |order| order.half_spread)
}

// Return the bot's order if it's the one at the ask.
fn own_ask(ask: f64, order: Option<&BrokerOrder>) -> Option<&BrokerOrder> {
    order.filter(|order| order.side == Side::Sell && !differs(ask, order.price))
}

// Round a price up to one the option accepts. The option accepts fine ticks if its bid or ask is
// between coarse ones.
fn round_up_to_tick(price: f64, bid: f64, ask: f64) -> f64 {
    let pick = |ticks: (f64, f64), price| {
        if price < TICK_BREAK { ticks.0 } else { ticks.1 }
    };
    let fine = [bid, ask].into_iter().any(|quoted| {
        let ticks = quoted / pick(COARSE_TICKS, quoted);
        (ticks - ticks.round()).abs() > 0.01_f64
    });
    let tick = pick(if fine { FINE_TICKS } else { COARSE_TICKS }, price);
    let ticks = (price / tick - 1e-6_f64).ceil();
    (ticks * tick * 100.0_f64).round() / 100.0_f64
}

// Get the price to buy at, if there's an ask as well and the two aren't crossed.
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
        shared_state.broker.last_change = Some(now);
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
        broker_state.last_change = Some(now);
        let Some(order) = broker_state.open_orders.get_mut(&order_id) else {
            return Ok(());
        };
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
        shared_state.broker.last_change = Some(Timestamp::now());
        if shared_state.dry_run {
            remove_open_order(&mut shared_state.broker, order_id, None);
        } else if let Some(order) = shared_state.broker.open_orders.get_mut(&order_id) {
            order.canceling = true;
        }
        shared_state.dry_run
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
    use super::{Step, affordable_quantity, market_open, picks, plan_steps, sell_start};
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
        contracts::{Contract, SecurityType},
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
    // the tests is quoted at $1.90 bid and $2.10 ask.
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
    fn buy_each_pick_at_the_bid_with_an_equal_share() {
        // Share 40% of $10,000 between two picks and then four. At $190 a contract, $2,000 buys 10
        // contracts and $1,000 buys 5.
        assert_eq!(
            plan_steps(&account(), &screen(&[101_i32, 102_i32]), at(NOON)),
            [101_i32, 102_i32].map(|id| place(id, Side::Buy, 10.0_f64, 1.9_f64)),
        );
        let four = [101_i32, 102_i32, 103_i32, 104_i32];
        assert_eq!(
            plan_steps(&account(), &screen(&four), at(NOON)),
            four.map(|id| place(id, Side::Buy, 5.0_f64, 1.9_f64)),
        );
    }

    #[test]
    fn buy_nothing_unaffordable_or_unknown() {
        // Skip picks when one contract costs more than its share, or when the equity, the quote,
        // or the positions aren't known.
        let daily_screen = screen(&[101_i32]);
        let plan = |change: fn(&mut BrokerState)| {
            let mut broker_state = account();
            change(&mut broker_state);
            plan_steps(&broker_state, &daily_screen, at(NOON))
        };
        assert_eq!(plan(|_| {}).len(), 1_usize);
        assert_eq!(
            plan(|state| state.net_liquidation = Some(400.0_f64)),
            Vec::new(),
        );
        assert_eq!(plan(|state| state.net_liquidation = None), Vec::new());
        assert_eq!(plan(|state| state.quotes.clear()), Vec::new());
        assert_eq!(plan(|state| state.positions = None), Vec::new());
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
    fn sell_at_prices_the_option_accepts() {
        // Round up to a nickel or a dime unless the quote shows finer prices, and never ask for
        // more than others do.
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
            1.9_f64,
            10.0_f64,
        );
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
        // Have a buy open below the bid, priced 5 minutes ago.
        let mut broker_state = account();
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

        // Wait the full 5 minutes. Then move the buy to the bid, with as many contracts as the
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
                remaining_quantity: 21.0_f64,
                limit: 1.9_f64,
            }],
        );

        // Leave it alone when it's already at the bid, or there's no quote.
        broker_state.open_orders.get_mut(&1_i32).unwrap().price = 1.9_f64;
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            Vec::new(),
        );
        broker_state.open_orders.get_mut(&1_i32).unwrap().price = 1.8_f64;
        broker_state.quotes.clear();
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
    fn wait_for_the_account_to_settle_and_after_a_refusal() {
        // Wait 10 seconds after a change to the account.
        let daily_screen = screen(&[101_i32]);
        let mut broker_state = account();
        broker_state.last_change = Some(at(NOON) - SignedDuration::from_secs(9));
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)),
            Vec::new(),
        );
        broker_state.last_change = Some(at(NOON) - SignedDuration::from_secs(10));
        assert_eq!(
            plan_steps(&broker_state, &daily_screen, at(NOON)).len(),
            1_usize,
        );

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
