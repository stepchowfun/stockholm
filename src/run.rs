use crate::{
    DEFAULT_SYMBOL, count::count, eastern_time::eastern_time, gateway_watchdog, state, web,
};
use clap::Args as ClapArgs;
use ibapi::{
    Client,
    accounts::{AccountSummaryResult, AccountSummaryTags, PositionUpdate},
    contracts::{Contract, ContractDetails},
    market_data::IgnoreSize,
    notices::{CancelReply, Notice},
    orders::{Action, OrderData, OrderStatus, OrderUpdate, Orders},
    prelude::{StreamExt, Subscription, SubscriptionItem},
};
use jiff::{SignedDuration, Timestamp, ZonedDateTime, civil::Time};
use log::{debug, error, info, warn};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    error::Error,
    fmt::{self, Display, Formatter},
    io, mem,
    sync::{Arc, Weak},
};
use tokio::{
    sync::{RwLock, watch},
    time::Instant,
};
use uuid::Uuid;

// These constants configure trading defaults, routing, and failure recovery.
const RUN_DELAY: tokio::time::Duration = tokio::time::Duration::from_secs(1);
const RETRY_DELAY: tokio::time::Duration = tokio::time::Duration::from_secs(10);
const CONNECT_TIMEOUT: tokio::time::Duration = tokio::time::Duration::from_mins(1);
const CONTRACT_DETAILS_TIMEOUT: tokio::time::Duration = tokio::time::Duration::from_secs(30);
const DEFAULT_BUYING_POWER_BUFFER: f64 = 20.0_f64;
const DEFAULT_INITIAL_MARGIN_REQUIREMENT: f64 = 75.0_f64;
const BUY_DISCOUNT_PERCENT: f64 = 1.0_f64;
const SELL_MARKUP_PERCENT: f64 = 0.5_f64;
const DEFAULT_WEB_ADDRESS: &str = "127.0.0.1:8000";
const DEFAULT_GATEWAY_RESTART_AFTER_MINUTES: u64 = 30;
const BUY_ORDER_TTL: SignedDuration = SignedDuration::from_secs(5);
const SELL_ORDER_TTL: SignedDuration = SignedDuration::from_secs(120);
const LIQUIDATION_SELL_ORDER_TTL: SignedDuration = SignedDuration::from_mins(1);
const QUOTE_MAX_AGE: SignedDuration = SignedDuration::from_secs(30);
const CANCEL_RETRY_DELAY: SignedDuration = SignedDuration::from_secs(10);
const ORDER_REF_PREFIX: &str = "stockholm:";
const SMART_EXCHANGE: &str = "SMART";

// Orders that include the EARLY session need this server version, matching ibapi's
// `server_versions::EARLY_SESSION`.
const EARLY_SESSION_SERVER_VERSION: i32 = 228_i32;

// These Eastern times bound the daily liquidation window.
pub const LIQUIDATION_START_TIME: Time = Time::constant(15, 45, 0, 0);
pub const LIQUIDATION_END_TIME: Time = Time::constant(20, 5, 0, 0);

// These arguments configure the trading bot.
#[derive(ClapArgs)]
pub struct Args {
    /// Symbol whose live market data should be streamed.
    #[arg(long, default_value = DEFAULT_SYMBOL)]
    symbol: String,

    /// Percentage of equity withheld when calculating buying power.
    #[arg(
        long,
        default_value_t = DEFAULT_BUYING_POWER_BUFFER,
        value_parser = parse_percent
    )]
    buying_power_buffer: f64,

    /// Initial margin requirement as a percentage in the range (0, 100].
    #[arg(
        long,
        default_value_t = DEFAULT_INITIAL_MARGIN_REQUIREMENT,
        value_parser = parse_positive_percent
    )]
    initial_margin_requirement: f64,

    /// Log orders and cancellations instead of sending them, and leave the state file untouched.
    #[arg(long)]
    dry_run: bool,

    /// Address on which to serve the status page.
    #[arg(long, default_value = DEFAULT_WEB_ADDRESS)]
    web_address: String,

    /// Shell command that restarts IB Gateway (e.g., `systemctl restart ib-gateway`), run whenever
    /// the bot hasn't been connected to it for --gateway-restart-after minutes.
    #[arg(long)]
    gateway_restart_command: Option<String>,

    /// Minutes without a connection to IB Gateway before running --gateway-restart-command, and
    /// between runs while the bot remains disconnected.
    #[arg(
        long,
        default_value_t = DEFAULT_GATEWAY_RESTART_AFTER_MINUTES,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    gateway_restart_after: u64,
}

// This connection-local state tracks values that do not need to survive a restart. Its maps are
// ordered by ID, which the status log and status page rely on to list entries in a stable order.
struct VolatileState {
    // Details for open orders, keyed by their connection-specific order identifier
    open_orders: BTreeMap<i32, VolatileOrder>,

    // Current positions keyed by contract ID, or `None` until the initial snapshot completes;
    // afterward, contracts absent from the map hold no position
    positions: Option<BTreeMap<i32, Holding>>,

    // The most recently reported account equity including loan value
    equity_with_loan_value: Option<f64>,

    // The most recently reported initial margin requirement
    init_margin_req: Option<f64>,

    // The most recent valid bid for each contract, keyed by contract ID
    bids: BTreeMap<i32, Quote>,

    // The most recent valid ask for each contract, keyed by contract ID
    asks: BTreeMap<i32, Quote>,
}

// This price is one side of a quote, paired with its source timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Quote {
    // The quoted price
    price: f64,

    // The source timestamp of the quote
    timestamp: Timestamp,
}

// This holding is the account's position in one contract.
struct Holding {
    // The contract held
    contract: Contract,

    // The number of shares held
    shares: f64,
}

// This runtime state keeps durable and connection-local data behind one lock.
struct RuntimeState {
    // The state serialized to disk and retained across connections
    persistent: state::State,

    // The state rebuilt from Interactive Brokers for each connection
    volatile: VolatileState,

    // This says whether orders and cancellations are only logged and state changes stay in memory.
    // It's a setting fixed for the whole run rather than state; it lives here so every function
    // that saves state can see it.
    dry_run: bool,

    // When the run loop iteration that created this state started
    iteration_started_at: ZonedDateTime,

    // The contract this connection quotes and trades
    trading_contract: Contract,
}

// This is what the status page can see of the bot's connection to Interactive Brokers.
#[derive(Default)]
struct ConnectionSlot {
    // This weak reference to the current connection's state stops being readable as soon as its
    // connection ends.
    state: Weak<RwLock<RuntimeState>>,

    // When the most recent connection ended, if any has
    disconnected_at: Option<ZonedDateTime>,

    // The most recent error that ended a connection or prevented one, if any
    last_error: Option<web::Failure>,

    // The most recent attempt to restart IB Gateway, if any
    last_gateway_restart: Option<web::GatewayRestart>,
}

// These connection-local details describe one open Stockholm order.
struct VolatileOrder {
    // The stable Stockholm-generated reference attached to the order
    order_ref: String,

    // The contract associated with this order
    contract: Contract,

    // The order's limit price
    price: f64,

    // Whether the order buys or sells shares
    side: Side,

    // The number of shares filled so far
    filled_shares: f64,

    // The number of shares still awaiting execution
    remaining_shares: f64,
}

// This direction distinguishes buy orders from sell orders.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Side {
    Buy,
    Sell,
}

// Name the direction as it appears in logs and on the status page.
impl Display for Side {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str(match self {
            Side::Buy => "buy",
            Side::Sell => "sell",
        })
    }
}

// Supply the same defaults when the run subcommand is omitted.
impl Default for Args {
    fn default() -> Self {
        Self {
            symbol: DEFAULT_SYMBOL.to_string(),
            buying_power_buffer: DEFAULT_BUYING_POWER_BUFFER,
            initial_margin_requirement: DEFAULT_INITIAL_MARGIN_REQUIREMENT,
            dry_run: false,
            web_address: DEFAULT_WEB_ADDRESS.to_string(),
            gateway_restart_command: None,
            gateway_restart_after: DEFAULT_GATEWAY_RESTART_AFTER_MINUTES,
        }
    }
}

// Save the persistent state, except in a dry run, which must not disturb a live instance's file.
fn save_state(state: &RuntimeState) -> io::Result<()> {
    if state.dry_run {
        Ok(())
    } else {
        state::save(&state.persistent)
    }
}

// Construct empty connection-local state before broker snapshots arrive.
fn initial_volatile_state() -> VolatileState {
    VolatileState {
        open_orders: BTreeMap::new(),
        positions: None,
        equity_with_loan_value: None,
        init_margin_req: None,
        bids: BTreeMap::new(),
        asks: BTreeMap::new(),
    }
}

// Run the main trading loop.
pub async fn run(address: &str, client_id: i32, args: &Args) -> Result<(), Box<dyn Error>> {
    // Serve the status page for the life of the process, independently of broker connections.
    let (connection_slot, connection_slot_receiver) = watch::channel(ConnectionSlot::default());
    tokio::spawn(web::serve(
        args.web_address.clone(),
        ZonedDateTime::now(),
        args.dry_run,
        connection_slot_receiver,
    ));

    // Make it clear from the start that no orders will reach Interactive Brokers.
    if args.dry_run {
        info!("Dry run: orders and cancellations will be logged but not sent.");
    }

    // Say since when the bot hasn't been connected to the gateway, or `None` while it is, and
    // restart the gateway if configured to when that goes on for too long.
    let (disconnected_since, disconnected_since_receiver) = watch::channel(Some(Instant::now()));
    if let Some(command) = &args.gateway_restart_command {
        tokio::spawn(watch_gateway(
            command.clone(),
            args.gateway_restart_after,
            disconnected_since_receiver,
            connection_slot.clone(),
        ));
    }

    // Restart the application after a delay whenever a top-level operation completes.
    loop {
        // Connect to the configured TWS or IB Gateway instance for this attempt, and run until the
        // connection ends, recording when it did for the status page and the gateway watchdog.
        let iteration_started_at = ZonedDateTime::now();
        let error = match tokio::time::timeout(CONNECT_TIMEOUT, Client::connect(address, client_id))
            .await
        {
            Ok(Ok(client)) => {
                disconnected_since.send_replace(None);
                let result =
                    run_with_connection(&client, args, iteration_started_at, &connection_slot)
                        .await;
                disconnected_since.send_replace(Some(Instant::now()));
                connection_slot
                    .send_modify(|slot| slot.disconnected_at = Some(ZonedDateTime::now()));
                result.err().map(|error| error.to_string())
            }
            Ok(Err(error)) => Some(format!(
                "Connection to Interactive Brokers Gateway failed: {error}",
            )),
            Err(_) => Some(format!(
                "Connection to Interactive Brokers Gateway timed out after {} seconds",
                CONNECT_TIMEOUT.as_secs(),
            )),
        };

        // Log the error that ended or prevented the connection, and show it on the status page.
        if let Some(reason) = error {
            error!("{reason}");
            connection_slot.send_modify(|slot| {
                slot.last_error = Some(web::Failure {
                    at: ZonedDateTime::now(),
                    reason,
                });
            });
        }

        tokio::time::sleep(RETRY_DELAY).await;
    }
}

// Restart IB Gateway with the given command whenever the bot goes `restart_after_minutes` without a
// connection to it, logging each attempt and showing the latest on the status page.
async fn watch_gateway(
    command: String,
    restart_after_minutes: u64,
    disconnected_since: watch::Receiver<Option<Instant>>,
    connection_slot: watch::Sender<ConnectionSlot>,
) {
    let (command, connection_slot) = (&command, &connection_slot);
    gateway_watchdog::run(
        tokio::time::Duration::from_mins(restart_after_minutes),
        disconnected_since,
        move || async move {
            // Run the command, and log how it went.
            warn!(
                "Not connected to Interactive Brokers Gateway for at least {}. Restarting it with \
                `{command}`.",
                count(
                    usize::try_from(restart_after_minutes).unwrap_or(usize::MAX),
                    "minute",
                ),
            );
            let result = gateway_watchdog::run_restart_command(command).await;
            match &result {
                Ok(()) => info!("Restarted Interactive Brokers Gateway."),
                Err(error) => error!("Unable to restart Interactive Brokers Gateway: {error}"),
            }

            // Show the attempt on the status page.
            connection_slot.send_modify(|slot| {
                slot.last_gateway_restart = Some(web::GatewayRestart {
                    at: ZonedDateTime::now(),
                    error: result.err(),
                });
            });
        },
    )
    .await;
}

// Run the control and streaming futures together on one connection.
async fn run_with_connection(
    client: &Client,
    args: &Args,
    iteration_started_at: ZonedDateTime,
    connection_slot: &watch::Sender<ConnectionSlot>,
) -> Result<(), Box<dyn Error>> {
    // Stop before trading on a gateway that ibapi would refuse to send our orders to.
    require_early_session_support(client.server_version())?;

    // Resolve the instrument used for quotes and order placement.
    let mut contract = Contract::stock(&args.symbol)
        .on_exchange(SMART_EXCHANGE)
        .build();
    let matches = client
        .contract_details(&contract)
        .subscribe()
        .await?
        .collect_to_end_within(CONTRACT_DETAILS_TIMEOUT)
        .await?;
    contract.contract_id = resolve_contract_id(&contract, &matches)?;
    info!(
        "Resolved {} to IBKR contract ID {}.",
        contract.symbol,
        contract.contract_id,
    );

    // Load persisted state and pair it with empty state for this connection's broker details. The
    // status page can read it until it's dropped when this connection ends.
    let runtime_state = Arc::new(RwLock::new(RuntimeState {
        persistent: state::load().unwrap_or_else(|error| {
            warn!(
                "Unable to load state from disk. Proceeding with initial state. Details: {error}",
            );
            state::initial()
        }),
        volatile: initial_volatile_state(),
        dry_run: args.dry_run,
        iteration_started_at,
        trading_contract: contract.clone(),
    }));
    connection_slot.send_modify(|slot| slot.state = Arc::downgrade(&runtime_state));

    // Subscribe before reconciling the initial snapshot so intervening order updates are buffered.
    let order_updates = client.order_update_stream().await?;
    fetch_orders(client, &runtime_state).await?;

    // Keep every operating loop alive until any one of them requires a reconnect.
    tokio::try_join!(
        control_loop(
            client,
            &runtime_state,
            &contract,
            args.buying_power_buffer,
            args.initial_margin_requirement,
        ),
        stream_account_summary(client, &runtime_state),
        stream_order_updates(order_updates, &runtime_state),
        stream_positions(client, &runtime_state),
        stream_tick_by_tick(client, &contract, &runtime_state),
        clear_stale_quotes(&runtime_state),
    )?;

    Ok(())
}

// Report on the connection for the status page.
impl web::ConnectionSource for watch::Receiver<ConnectionSlot> {
    async fn connection(&self) -> web::ConnectionReport {
        // Copy what's needed out of the slot, releasing it before waiting for the state's lock.
        let (state, disconnected_at, last_error, last_gateway_restart) = {
            let slot = self.borrow();
            (
                slot.state.upgrade(),
                slot.disconnected_at.clone(),
                slot.last_error.clone(),
                slot.last_gateway_restart.clone(),
            )
        };

        // Describe the connection if it's still alive.
        let current = match state {
            Some(state) => Some(connection_view(&*state.read().await)),
            None => None,
        };
        web::ConnectionReport {
            current,
            disconnected_at,
            last_error,
            last_gateway_restart,
        }
    }
}

// Describe a connection's state for the status page.
fn connection_view(state: &RuntimeState) -> web::Connection {
    // List the positions by contract ID, once the initial snapshot completes.
    let positions = state.volatile.positions.as_ref().map(|positions| {
        positions
            .values()
            .map(|holding| web::Position {
                symbol: holding.contract.symbol.as_str().to_string(),
                shares: holding.shares,
            })
            .collect()
    });

    // Pair up the bids and asks by contract ID. They're only streamed for the trading contract.
    let quotes = state
        .volatile
        .bids
        .keys()
        .chain(state.volatile.asks.keys())
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|contract_id| web::ContractQuotes {
            symbol: if contract_id == state.trading_contract.contract_id {
                state.trading_contract.symbol.as_str().to_string()
            } else {
                "Unknown".to_string()
            },
            bid: state.volatile.bids.get(&contract_id).map(quote_view),
            ask: state.volatile.asks.get(&contract_id).map(quote_view),
        })
        .collect();

    // List the open orders by order ID, with permanent IDs and times from the persistent state.
    let open_orders = state
        .volatile
        .open_orders
        .iter()
        .map(|(order_id, order)| {
            let persistent = state
                .persistent
                .open_orders
                .iter()
                .find(|persistent| persistent.order_ref == order.order_ref);
            web::OpenOrder {
                order_id: *order_id,
                perm_id: persistent.and_then(|persistent| persistent.perm_id),
                side: order.side.to_string(),
                symbol: order.contract.symbol.as_str().to_string(),
                price: order.price,
                filled_shares: order.filled_shares,
                remaining_shares: order.remaining_shares,
                created_at: persistent.map(|persistent| persistent.created_at),
                last_cancelled_at: persistent.and_then(|persistent| persistent.last_cancelled_at),
                order_ref: order.order_ref.clone(),
            }
        })
        .collect();
    web::Connection {
        iteration_started_at: state.iteration_started_at.clone(),
        equity_with_loan_value: state.volatile.equity_with_loan_value,
        init_margin_req: state.volatile.init_margin_req,
        positions,
        quotes,
        open_orders,
    }
}

// Describe one side of a quote for the status page.
fn quote_view(quote: &Quote) -> web::Quote {
    web::Quote {
        price: quote.price,
        timestamp: quote.timestamp,
    }
}

// Reject gateways too old for orders that include the EARLY session.
fn require_early_session_support(server_version: i32) -> io::Result<()> {
    if server_version < EARLY_SESSION_SERVER_VERSION {
        return Err(io::Error::other(format!(
            concat!(
                "IB Gateway reports server version {}, but orders that include the EARLY ",
                "session require server version {} or later.",
            ),
            server_version,
            EARLY_SESSION_SERVER_VERSION,
        )));
    }

    Ok(())
}

// Accept one positive instrument ID even when IBKR returns it for multiple venues.
fn resolve_contract_id(contract: &Contract, matches: &[ContractDetails]) -> io::Result<i32> {
    // Report empty results separately so invalid and ambiguous matches are easy to diagnose.
    let Some(first_match) = matches.first() else {
        return Err(io::Error::other(format!(
            "IBKR returned no contract for {} on {}.",
            contract.symbol,
            contract.exchange,
        )));
    };

    // Reject invalid IDs or any result that points to a different instrument.
    let contract_id = first_match.contract.contract_id;
    if contract_id <= 0_i32
        || matches
            .iter()
            .any(|details| details.contract.contract_id != contract_id)
    {
        return Err(io::Error::other(format!(
            "IBKR returned invalid or ambiguous contract IDs for {} on {}.",
            contract.symbol,
            contract.exchange,
        )));
    }

    Ok(contract_id)
}

// Repeat control steps until one fails.
async fn control_loop(
    client: &Client,
    runtime_state: &RwLock<RuntimeState>,
    contract: &Contract,
    buying_power_buffer: f64,
    initial_margin_requirement: f64,
) -> Result<(), Box<dyn Error>> {
    loop {
        run_control_step(
            client,
            runtime_state,
            contract,
            buying_power_buffer,
            initial_margin_requirement,
        )
        .await?;
        tokio::time::sleep(RUN_DELAY).await;
    }
}

// Stream account summary updates across all accessible accounts.
async fn stream_account_summary(
    client: &Client,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Mark the start of the request before collecting its results.
    debug!("Requesting account summary…");

    // Request every supported summary field across all accessible accounts.
    let mut summaries = client
        .account_summary("All", AccountSummaryTags::ALL)
        .await?;

    // Log the initial summary and subsequent updates for the life of the connection.
    while let Some(item) = summaries.next().await {
        let Some(update) = data_or_resync(item?, "account summary updates")? else {
            continue;
        };
        match update {
            AccountSummaryResult::Summary(summary) => {
                // Retain valid account metrics for use by the control loop.
                update_account_metric(runtime_state, &summary.tag, &summary.value).await?;

                if summary.currency.is_empty() {
                    debug!(
                        "Account summary for {}: {} = {}",
                        summary.account,
                        summary.tag,
                        summary.value,
                    );
                } else {
                    debug!(
                        "Account summary for {}: {} = {} {}",
                        summary.account,
                        summary.tag,
                        summary.value,
                        summary.currency,
                    );
                }
            }
            AccountSummaryResult::End => {
                debug!("Finished listing initial account summary.");
            }
        }
    }

    Err(ibapi::Error::UnexpectedEndOfStream.into())
}

// Stream order updates for the life of the connection.
async fn stream_order_updates(
    mut updates: Subscription<OrderUpdate>,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Log the start of the stream subscribed before the initial order reconciliation.
    debug!("Streaming order updates…");

    // Process and log every order-related event while propagating stream failures.
    while let Some(item) = updates.next().await {
        // Stop tracking an order that IBKR rejected or reports it doesn't have.
        if let Ok(SubscriptionItem::Notice(notice)) = &item
            && let Some(order_id) = notice.request_id
            && forget_missing_order(runtime_state, order_id, notice).await?
        {
            warn!("Stopped tracking order {order_id}, which IBKR doesn't have: {notice}");
        }

        // Skip notices and resynchronize after lost updates.
        let Some(update) = data_or_resync(item?, "order updates")? else {
            continue;
        };

        // Keep persistent identities and volatile details synchronized for managed orders.
        match &update {
            OrderUpdate::OpenOrder(data) if data.order.order_ref.starts_with(ORDER_REF_PREFIX) => {
                update_open_order(runtime_state, data).await?;
            }
            OrderUpdate::OrderStatus(status) => {
                update_order_status(runtime_state, status).await?;
            }
            OrderUpdate::OpenOrder(_)
            | OrderUpdate::OrderBound(_)
            | OrderUpdate::ExecutionData(_)
            | OrderUpdate::CommissionAndFeesReport(_) => {}
        }

        debug!("Order update: {update:?}");
    }

    Err(ibapi::Error::UnexpectedEndOfStream.into())
}

// Stream positions in every contract for the life of the connection.
async fn stream_positions(
    client: &Client,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Subscribe to an initial snapshot followed by incremental position updates.
    let mut updates = client.positions().await?;
    debug!("Streaming positions…");

    // Collect the initial snapshot locally and publish it once complete, then apply later updates
    // directly.
    let mut snapshot = BTreeMap::new();
    while let Some(item) = updates.next().await {
        let Some(update) = data_or_resync(item?, "position updates")? else {
            continue;
        };
        let mut state = runtime_state.write().await;
        match update {
            PositionUpdate::Position(position) => {
                state
                    .volatile
                    .positions
                    .as_mut()
                    .unwrap_or(&mut snapshot)
                    .insert(
                        position.contract.contract_id,
                        Holding {
                            contract: position.contract,
                            shares: position.position,
                        },
                    );
            }
            PositionUpdate::End => {
                state
                    .volatile
                    .positions
                    .get_or_insert_with(|| mem::take(&mut snapshot));
            }
        }
    }

    Err(ibapi::Error::UnexpectedEndOfStream.into())
}

// Periodically clear bid and ask prices whose source timestamps are too old.
async fn clear_stale_quotes(runtime_state: &RwLock<RuntimeState>) -> Result<(), Box<dyn Error>> {
    loop {
        // Reuse the control cadence so stale prices disappear promptly after crossing the limit.
        tokio::time::sleep(RUN_DELAY).await;
        let mut state = runtime_state.write().await;
        clear_stale_quote_prices(&mut state.volatile, Timestamp::now());
    }
}

// Stream tick-by-tick SMART bid and ask prices for the configured symbol.
async fn stream_tick_by_tick(
    client: &Client,
    contract: &Contract,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Subscribe to a continuous quote stream for the trading contract, including updates that
    // change only a size so quotes stay fresh while prices hold steady.
    let exchange = &contract.exchange;
    let mut quotes = client
        .tick_by_tick(contract)
        .bid_ask(IgnoreSize::No)
        .await?;
    debug!(
        "Streaming tick-by-tick quotes for {} from {exchange}…",
        contract.symbol,
    );

    // Update both sides atomically and propagate stream failures to the connection loop.
    while let Some(item) = quotes.next().await {
        // Skip notices and lost quotes, since each quote replaces both sides.
        let quote = match item? {
            SubscriptionItem::Data(quote) => quote,
            SubscriptionItem::Notice(notice) => {
                debug!("Notice on tick-by-tick quotes: {notice}");
                continue;
            }
            SubscriptionItem::Gap(gap) => {
                warn!("Lost tick-by-tick quotes ({gap}). Continuing with the next quote.");
                continue;
            }
        };

        // Convert the broker's timestamp, skipping a quote whose time is out of range.
        let Ok(timestamp) = Timestamp::from_nanosecond(quote.time.unix_timestamp_nanos()) else {
            warn!("Skipping a tick-by-tick quote with an invalid time: {quote:?}");
            continue;
        };
        {
            let mut state = runtime_state.write().await;
            let state = &mut state.volatile;
            update_quote(
                &mut state.bids,
                contract.contract_id,
                quote.price_bid,
                timestamp,
            );
            update_quote(
                &mut state.asks,
                contract.contract_id,
                quote.price_ask,
                timestamp,
            );
        }
        debug!(
            "Tick-by-tick quote for {} ({exchange}): {quote:?}",
            contract.symbol,
        );
    }

    Err(ibapi::Error::UnexpectedEndOfStream.into())
}

// Unwrap a subscription item, logging notices and reporting lost items as an error so the
// connection loop reconnects and rebuilds state from fresh snapshots.
fn data_or_resync<T>(item: SubscriptionItem<T>, stream: &str) -> io::Result<Option<T>> {
    match item {
        SubscriptionItem::Data(data) => Ok(Some(data)),
        SubscriptionItem::Notice(notice) => {
            debug!("Notice on {stream}: {notice}");
            Ok(None)
        }
        SubscriptionItem::Gap(gap) => Err(io::Error::other(format!(
            "Lost {stream} ({gap}). Reconnecting to resynchronize.",
        ))),
    }
}

// Run one control-loop step and submit orders for currently available resources.
async fn run_control_step(
    client: &Client,
    runtime_state: &RwLock<RuntimeState>,
    contract: &Contract,
    buying_power_buffer: f64,
    initial_margin_requirement: f64,
) -> Result<(), Box<dyn Error>> {
    // Select order lifetimes and trading behavior from the current Eastern time.
    let liquidating = is_liquidating();
    cancel_expired_orders(client, runtime_state, contract, liquidating).await?;

    // Snapshot resources and quotes without retaining the state lock across submissions.
    let (buying_power, bid_price, ask_price, sellable_shares) = {
        let state = runtime_state.read().await;
        let state = &state.volatile;
        let open_buy_order_value = calculate_open_buy_order_value(&state.open_orders);
        let buying_power =
            state
                .equity_with_loan_value
                .zip(state.init_margin_req)
                .map(|(equity, margin)| {
                    calculate_buying_power(
                        equity,
                        margin,
                        buying_power_buffer,
                        initial_margin_requirement,
                        open_buy_order_value,
                    )
                });
        let reserved_sell_shares = calculate_open_sell_shares(&state.open_orders, contract);
        let sellable_shares = state.positions.as_ref().map(|positions| {
            let shares = positions
                .get(&contract.contract_id)
                .map_or(0.0_f64, |holding| holding.shares);
            (shares - reserved_sell_shares).max(0.0_f64).floor()
        });
        let bid_price = state
            .bids
            .get(&contract.contract_id)
            .map(|quote| quote.price);
        let ask_price = state
            .asks
            .get(&contract.contract_id)
            .map(|quote| quote.price);
        let open_orders = format_open_orders(&state.open_orders);
        info!(
            concat!(
                "Equity: {}; buying power: {}; open orders: {}; ",
                "bid: {}; ask: {}; liquidating: {}",
            ),
            state
                .equity_with_loan_value
                .map_or_else(|| "unavailable".to_string(), |equity| equity.to_string()),
            buying_power.map_or_else(|| "unavailable".to_string(), |power| power.to_string()),
            open_orders,
            bid_price.map_or_else(|| "unavailable".to_string(), |price| price.to_string()),
            ask_price.map_or_else(|| "unavailable".to_string(), |price| price.to_string()),
            liquidating,
        );
        (buying_power, bid_price, ask_price, sellable_shares)
    };

    // Choose ordinary market-making limits or a liquidation limit at the ask.
    let (buy_limit, sell_limit) = calculate_order_limits(bid_price, ask_price, liquidating);

    // Use all available buying power for one whole-share discounted limit order.
    if let (Some(buying_power), Some(limit)) = (buying_power, buy_limit)
        && limit > 0.0_f64
    {
        let shares = (buying_power / limit).floor();
        if shares >= 1.0_f64 {
            place_limit_buy(client, contract, shares, limit, runtime_state).await?;
        }
    }

    // Offer shares only after the initial position snapshot establishes inventory.
    if let (Some(limit), Some(sellable_shares)) = (sell_limit, sellable_shares)
        && limit > 0.0_f64
        && sellable_shares > 0.0_f64
    {
        place_limit_sell(client, contract, sellable_shares, limit, runtime_state).await?;
    }

    Ok(())
}

// Format open orders consistently for the control-loop status log.
fn format_open_orders(open_orders: &BTreeMap<i32, VolatileOrder>) -> String {
    // Include the execution progress needed to understand reserved cash and shares, in order ID
    // order so repeated status lines remain easy to compare.
    let open_orders = open_orders
        .values()
        .map(|order| {
            format!(
                "{} {} @ ${:.2} ({} filled, {} remaining)",
                order.side,
                order.contract.symbol,
                order.price,
                order.filled_shares,
                order.remaining_shares,
            )
        })
        .collect::<Vec<_>>()
        .join(", ");

    format!("[{open_orders}]")
}

// Cancel expired orders whose most recent cancellation attempt is old enough to retry.
async fn cancel_expired_orders(
    client: &Client,
    runtime_state: &RwLock<RuntimeState>,
    contract: &Contract,
    liquidating: bool,
) -> Result<(), Box<dyn Error>> {
    // Join order representations and persist cancellation attempts under one state guard.
    let (cancellation_attempts, dry_run) = {
        let mut state = runtime_state.write().await;
        let volatile_orders = state
            .volatile
            .open_orders
            .iter()
            .map(|(&order_id, order)| {
                (
                    order.order_ref.clone(),
                    (order_id, order.side, order.contract.contract_id),
                )
            })
            .collect::<HashMap<_, _>>();
        let mut attempts = Vec::new();
        for order in &mut state.persistent.open_orders {
            let Some((order_id, side, contract_id)) = volatile_orders.get(&order.order_ref) else {
                continue;
            };
            let liquidation_order = liquidating && *contract_id == contract.contract_id;
            if cancellation_due(order, *side, liquidation_order) {
                order.last_cancelled_at = Some(Timestamp::now());
                attempts.push((*order_id, order.order_ref.clone()));
            }
        }
        if !attempts.is_empty() {
            save_state(&state)?;
        }
        (attempts, state.dry_run)
    };

    // Send every due cancellation and leave resources reserved until terminal updates arrive or
    // IBKR reports that it has no such order. A dry run only logs the cancellations.
    for (order_id, order_ref) in cancellation_attempts {
        if dry_run {
            info!("Dry run: would cancel expired order {order_id} ({order_ref}).");
        } else {
            info!("Cancelling expired order {order_id} ({order_ref})…");
            let _subscription = client.cancel_order(order_id).await?;
        }
    }

    Ok(())
}

// Determine whether the Eastern clock is inside the daily liquidation window.
fn is_liquidating() -> bool {
    let eastern_time = eastern_time(Timestamp::now()).time();

    eastern_time >= LIQUIDATION_START_TIME && eastern_time < LIQUIDATION_END_TIME
}

// Place a limit order to buy the requested number of shares.
async fn place_limit_buy(
    client: &Client,
    contract: &Contract,
    shares: f64,
    limit: f64,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Build an order eligible for every trading session, with a stable Stockholm-generated
    // correlation reference.
    let order_ref = format!("{ORDER_REF_PREFIX}{}", Uuid::new_v4().simple());
    let mut order = client
        .order(contract)
        .buy(shares)
        .limit(limit)
        .outside_rth()
        .order_ref(&order_ref)
        .build()?;
    order.include_early = true;

    // Log the order instead of recording and submitting it during a dry run.
    if runtime_state.read().await.dry_run {
        info!(
            "Dry run: would submit limit buy ({order_ref}): {shares} {} @ ${limit:.2}",
            contract.symbol,
        );
        return Ok(());
    }

    // Record both representations and persist the pending order before submitting it.
    let order_id = client.next_order_id();
    {
        let mut state = runtime_state.write().await;
        state.persistent.open_orders.push(state::OpenOrder {
            order_ref: order_ref.clone(),
            perm_id: None,
            created_at: Timestamp::now(),
            last_cancelled_at: None,
        });
        state.volatile.open_orders.insert(
            order_id,
            VolatileOrder {
                order_ref: order_ref.clone(),
                contract: contract.clone(),
                price: limit,
                side: Side::Buy,
                filled_shares: 0.0_f64,
                remaining_shares: shares,
            },
        );
        save_state(&state)?;
    }

    // Submit the order only after its state has been safely persisted.
    client.submit_order(order_id, contract, &order).await?;
    info!(
        "Submitted limit buy {order_id} ({order_ref}): {shares} {} @ ${limit:.2}",
        contract.symbol,
    );

    Ok(())
}

// Place a limit order to sell the requested number of shares.
async fn place_limit_sell(
    client: &Client,
    contract: &Contract,
    shares: f64,
    limit: f64,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Build an order eligible for every trading session, with a stable Stockholm-generated
    // correlation reference.
    let order_ref = format!("{ORDER_REF_PREFIX}{}", Uuid::new_v4().simple());
    let mut order = client
        .order(contract)
        .sell(shares)
        .limit(limit)
        .outside_rth()
        .order_ref(&order_ref)
        .build()?;
    order.include_early = true;

    // Log the order instead of recording and submitting it during a dry run.
    if runtime_state.read().await.dry_run {
        info!(
            "Dry run: would submit limit sell ({order_ref}): {shares} {} @ ${limit:.2}",
            contract.symbol,
        );
        return Ok(());
    }

    // Record both representations and persist the pending order before submitting it.
    let order_id = client.next_order_id();
    {
        let mut state = runtime_state.write().await;
        state.persistent.open_orders.push(state::OpenOrder {
            order_ref: order_ref.clone(),
            perm_id: None,
            created_at: Timestamp::now(),
            last_cancelled_at: None,
        });
        state.volatile.open_orders.insert(
            order_id,
            VolatileOrder {
                order_ref: order_ref.clone(),
                contract: contract.clone(),
                price: limit,
                side: Side::Sell,
                filled_shares: 0.0_f64,
                remaining_shares: shares,
            },
        );
        save_state(&state)?;
    }

    // Submit the order only after its state has been safely persisted.
    client.submit_order(order_id, contract, &order).await?;
    info!(
        "Submitted limit sell {order_id} ({order_ref}): {shares} {} @ ${limit:.2}",
        contract.symbol,
    );

    Ok(())
}

// Reconcile current open orders placed by Stockholm.
async fn fetch_orders(
    client: &Client,
    runtime_state: &RwLock<RuntimeState>,
) -> Result<(), Box<dyn Error>> {
    // Mark the start of the request before collecting its results.
    debug!("Requesting Stockholm open orders…");

    // Request every current open order across associated accounts and API clients.
    let mut orders = client.all_open_orders().await?;
    let mut order_count: usize = 0;
    let mut open_order_refs = HashSet::new();
    let mut highest_own_order_id = None;

    // Process the complete snapshot of open orders.
    while let Some(item) = orders.next().await {
        // Refuse an incomplete snapshot, which would prune orders that are still open.
        let Some(order) = data_or_resync(item?, "open orders")? else {
            continue;
        };
        match order {
            Orders::OpenOrder(data) => {
                // Note this client's highest order ID, since IBKR refuses new IDs at or below it.
                if data.order.client_id == client.client_id() {
                    highest_own_order_id = highest_own_order_id.max(Some(data.order.order_id));
                }

                // Track only orders carrying Stockholm's reference prefix.
                if data.order.order_ref.starts_with(ORDER_REF_PREFIX) {
                    order_count += 1;
                    open_order_refs.insert(data.order.order_ref.clone());
                    update_open_order(runtime_state, &data).await?;
                    debug!("Stockholm open order: {data:?}");
                }
            }
            Orders::OrderStatus(status) => {
                update_order_status(runtime_state, &status).await?;
            }
        }
    }

    // Move past this client's surviving order IDs, which a restarted gateway may suggest reusing.
    if let Some(highest_own_order_id) = highest_own_order_id {
        let mut skipped: usize = 0;
        while client.next_order_id() <= highest_own_order_id {
            skipped += 1;
        }
        if skipped > 0 {
            info!("Skipped {skipped} order IDs to stay above open order {highest_own_order_id}.");
        }
    }

    // Prune both representations together using IB's complete open-order snapshot.
    {
        let mut state = runtime_state.write().await;
        let previous_len = state.persistent.open_orders.len();
        state
            .persistent
            .open_orders
            .retain(|order| open_order_refs.contains(&order.order_ref));
        state
            .volatile
            .open_orders
            .retain(|_, order| open_order_refs.contains(&order.order_ref));
        if state.persistent.open_orders.len() != previous_len {
            save_state(&state)?;
        }
    }

    // Confirm that the complete response arrived even when it contained no orders.
    if order_count == 0 {
        debug!("No Stockholm open orders found.");
    } else if order_count == 1 {
        debug!("Finished listing 1 Stockholm open order.");
    } else {
        debug!("Finished listing {order_count} Stockholm open orders.");
    }

    Ok(())
}

// Update tracked metrics from matching account-summary fields.
async fn update_account_metric(
    runtime_state: &RwLock<RuntimeState>,
    tag: &str,
    value: &str,
) -> io::Result<()> {
    // Ignore nonnumeric and nonfinite account-summary values.
    let Ok(value) = value.parse::<f64>() else {
        return Ok(());
    };
    if !value.is_finite() {
        return Ok(());
    }

    // Ignore unrelated fields and retain recognized metrics.
    let mut state = runtime_state.write().await;
    match tag {
        AccountSummaryTags::EQUITY_WITH_LOAN_VALUE => {
            state.volatile.equity_with_loan_value = Some(value);
        }
        AccountSummaryTags::INIT_MARGIN_REQ => state.volatile.init_margin_req = Some(value),
        _ => {}
    }

    Ok(())
}

// Record the latest details for an open Stockholm order.
async fn update_open_order(
    runtime_state: &RwLock<RuntimeState>,
    data: &OrderData,
) -> io::Result<()> {
    // Require a broker identity so tracked orders can be matched to the correct position.
    if data.contract.contract_id <= 0_i32 {
        return Err(io::Error::other(format!(
            "IBKR returned no valid contract ID for Stockholm order {}.",
            data.order.order_ref,
        )));
    }

    // Validate connection-specific details before changing either representation.
    let volatile_order = VolatileOrder {
        order_ref: data.order.order_ref.clone(),
        contract: data.contract.clone(),
        price: data
            .order
            .limit_price
            .ok_or_else(|| io::Error::other("A Stockholm order is missing its limit price."))?,
        side: match data.order.action {
            Action::Buy => Side::Buy,
            Action::Sell => Side::Sell,
            Action::SellShort | Action::SellLong => {
                return Err(io::Error::other(
                    "A Stockholm order has an unsupported institutional side.",
                ));
            }
        },
        filled_shares: data.order.filled_quantity,
        remaining_shares: data.order.total_quantity - data.order.filled_quantity,
    };

    // Refresh volatile details and persistent identifiers under one state guard.
    let perm_id = (data.order.perm_id != 0).then_some(data.order.perm_id);
    let mut state = runtime_state.write().await;
    state
        .volatile
        .open_orders
        .insert(data.order.order_id, volatile_order);
    let changed = if let Some(order) = state
        .persistent
        .open_orders
        .iter_mut()
        .find(|order| order.order_ref == data.order.order_ref)
    {
        let changed = order.perm_id != perm_id;
        order.perm_id = perm_id;
        changed
    } else {
        state.persistent.open_orders.push(state::OpenOrder {
            order_ref: data.order.order_ref.clone(),
            perm_id,
            created_at: Timestamp::now(),
            last_cancelled_at: None,
        });
        true
    };
    if changed {
        save_state(&state)?;
    }

    Ok(())
}

// Apply a status and persist any terminal removal under one state guard.
async fn update_order_status(
    runtime_state: &RwLock<RuntimeState>,
    status: &OrderStatus,
) -> io::Result<()> {
    // Keep the state guard until both representations and durable state are updated.
    let mut state = runtime_state.write().await;
    let persistent_changed = if status.status.is_terminal() {
        remove_open_order(
            &mut state,
            status.order_id,
            (status.perm_id != 0).then_some(status.perm_id),
        )
    } else {
        if let Some(order) = state.volatile.open_orders.get_mut(&status.order_id) {
            order.filled_shares = status.filled;
            order.remaining_shares = status.remaining;
        }
        false
    };
    if persistent_changed {
        save_state(&state)?;
    }

    Ok(())
}

// Stop tracking an order when a notice shows IBKR doesn't have it, and report whether it stopped.
async fn forget_missing_order(
    runtime_state: &RwLock<RuntimeState>,
    order_id: i32,
    notice: &Notice,
) -> io::Result<bool> {
    // Consider only orders tracked on this connection, noting whether IBKR has acknowledged them.
    let mut state = runtime_state.write().await;
    let Some(order_ref) = state
        .volatile
        .open_orders
        .get(&order_id)
        .map(|order| order.order_ref.clone())
    else {
        return Ok(false);
    };
    let acknowledged = state
        .persistent
        .open_orders
        .iter()
        .any(|order| order.order_ref == order_ref && order.perm_id.is_some());
    if !order_missing_at_ibkr(notice, acknowledged) {
        return Ok(false);
    }

    // Remove both representations and persist the removal under one state guard.
    if remove_open_order(&mut state, order_id, None) {
        save_state(&state)?;
    }

    Ok(true)
}

// Decide whether an order notice means IBKR doesn't have the order: a cancellation found no such
// order, or an error arrived before IBKR acknowledged the order, which means IBKR refused it.
fn order_missing_at_ibkr(notice: &Notice, acknowledged: bool) -> bool {
    notice.cancel_reply() == Some(CancelReply::NotFound)
        || (!acknowledged && notice.is_error() && !notice.is_order_change_rejection())
}

// Remove an order from both representations, reporting whether persistent state changed.
fn remove_open_order(state: &mut RuntimeState, order_id: i32, perm_id: Option<i64>) -> bool {
    // Match by the connection's order ID, or by permanent ID for orders without local details.
    let order_ref = state
        .volatile
        .open_orders
        .remove(&order_id)
        .map(|order| order.order_ref);
    let previous_len = state.persistent.open_orders.len();
    if let Some(order_ref) = order_ref {
        state
            .persistent
            .open_orders
            .retain(|order| order.order_ref != order_ref);
    } else if let Some(perm_id) = perm_id {
        state
            .persistent
            .open_orders
            .retain(|order| order.perm_id != Some(perm_id));
    }

    state.persistent.open_orders.len() != previous_len
}

// Parse a finite percentage that is strictly positive and at most one hundred.
fn parse_positive_percent(value: &str) -> Result<f64, String> {
    // Reject invalid percentages before they reach the trading control loop.
    match value.parse::<f64>() {
        Ok(value) if value > 0.0_f64 && value <= 100.0_f64 => Ok(value),
        _ => Err("The percentage must be a finite number in the range (0, 100].".to_string()),
    }
}

// Parse a finite percentage in the inclusive range from zero to one hundred.
fn parse_percent(value: &str) -> Result<f64, String> {
    // Reject invalid percentages before they reach the trading control loop.
    match value.parse::<f64>() {
        Ok(value) if (0.0_f64..=100.0_f64).contains(&value) => Ok(value),
        _ => Err("The percentage must be a finite number in the range [0, 100].".to_string()),
    }
}

// Total the notional still reserved by active buy orders.
fn calculate_open_buy_order_value(open_orders: &BTreeMap<i32, VolatileOrder>) -> f64 {
    // Reserve only the unfilled notional of orders that increase the long position.
    open_orders
        .values()
        .filter(|order| order.side == Side::Buy)
        .map(|order| order.price * order.remaining_shares)
        .sum()
}

// Total the shares still reserved by active sell orders.
fn calculate_open_sell_shares(
    open_orders: &BTreeMap<i32, VolatileOrder>,
    contract: &Contract,
) -> f64 {
    // Reserve only unfilled sells for the contract whose position we track.
    open_orders
        .values()
        .filter(|order| {
            order.contract.contract_id == contract.contract_id && order.side == Side::Sell
        })
        .map(|order| order.remaining_shares)
        .sum()
}

// Calculate the limits used by the current normal or liquidation behavior.
fn calculate_order_limits(
    bid_price: Option<f64>,
    ask_price: Option<f64>,
    liquidating: bool,
) -> (Option<f64>, Option<f64>) {
    if liquidating {
        (None, ask_price.map(round_up_to_cent))
    } else {
        (
            bid_price.map(|price| {
                round_down_to_cent(price * (1.0_f64 - BUY_DISCOUNT_PERCENT / 100.0_f64))
            }),
            ask_price
                .map(|price| round_up_to_cent(price * (1.0_f64 + SELL_MARKUP_PERCENT / 100.0_f64))),
        )
    }
}

// Record one side of a contract's quote, or forget it when IBKR reports no valid price.
fn update_quote(
    quotes: &mut BTreeMap<i32, Quote>,
    contract_id: i32,
    price: f64,
    timestamp: Timestamp,
) {
    if price > 0.0_f64 {
        quotes.insert(contract_id, Quote { price, timestamp });
    } else {
        quotes.remove(&contract_id);
    }
}

// Clear each quote side independently once its source timestamp exceeds the age limit.
fn clear_stale_quote_prices(state: &mut VolatileState, now: Timestamp) {
    let cutoff = now - QUOTE_MAX_AGE;
    state.bids.retain(|_, quote| quote.timestamp >= cutoff);
    state.asks.retain(|_, quote| quote.timestamp >= cutoff);
}

// Determine whether an open order has expired and is eligible for another cancellation attempt.
fn cancellation_due(order: &state::OpenOrder, side: Side, liquidating: bool) -> bool {
    // Apply the liquidation lifetime or the normal side-specific lifetime.
    let time_to_live = if liquidating {
        match side {
            Side::Buy => SignedDuration::ZERO,
            Side::Sell => LIQUIDATION_SELL_ORDER_TTL,
        }
    } else {
        match side {
            Side::Buy => BUY_ORDER_TTL,
            Side::Sell => SELL_ORDER_TTL,
        }
    };

    // Space repeated cancellation requests even after the order has expired.
    Timestamp::now() >= order.created_at + time_to_live
        && order.last_cancelled_at.is_none_or(|last_cancelled_at| {
            Timestamp::now() >= last_cancelled_at + CANCEL_RETRY_DELAY
        })
}

// Calculate buffered buying power and round it down to the nearest cent.
fn calculate_buying_power(
    equity_with_loan_value: f64,
    init_margin_req: f64,
    buying_power_buffer: f64,
    initial_margin_requirement: f64,
    open_buy_order_value: f64,
) -> f64 {
    // Reserve buffered equity and the margin needed by unfilled buy orders.
    let margin_ratio = initial_margin_requirement / 100.0_f64;
    let effective_equity = equity_with_loan_value * (1.0_f64 - buying_power_buffer / 100.0_f64);
    let open_buy_order_margin = open_buy_order_value * margin_ratio;
    let margin_capacity = (effective_equity - init_margin_req - open_buy_order_margin).max(0.0_f64);
    round_down_to_cent(margin_capacity / margin_ratio)
}

// Round a positive limit price down to an accepted cent boundary.
fn round_down_to_cent(price: f64) -> f64 {
    (price * 100.0_f64).floor() / 100.0_f64
}

// Round a positive limit price up to an accepted cent boundary.
fn round_up_to_cent(price: f64) -> f64 {
    (price * 100.0_f64).ceil() / 100.0_f64
}

#[cfg(test)]
mod tests {
    use super::{
        Args, ConnectionSlot, Holding, QUOTE_MAX_AGE, Quote, RuntimeState, Side, VolatileOrder,
        calculate_buying_power, calculate_open_buy_order_value, calculate_open_sell_shares,
        calculate_order_limits, clear_stale_quote_prices, connection_view, data_or_resync,
        format_open_orders, initial_volatile_state, order_missing_at_ibkr, remove_open_order,
        require_early_session_support, resolve_contract_id, round_down_to_cent, round_up_to_cent,
        update_account_metric, update_quote,
    };
    use crate::{
        state,
        web::{self, ConnectionSource},
    };
    use clap::Parser;
    use ibapi::{
        accounts::AccountSummaryTags,
        contracts::{Contract, ContractDetails},
        notices::Notice,
        prelude::{Gap, SubscriptionItem},
    };
    use jiff::{SignedDuration, Timestamp, ZonedDateTime};
    use std::{collections::BTreeMap, sync::Arc};
    use tokio::sync::{RwLock, watch};

    // This parser exposes the run arguments for focused tests.
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn default_symbol() {
        // Confirm the run command falls back to the shared default symbol.
        let cli = TestCli::try_parse_from(["run"]).unwrap();

        assert_eq!(cli.args.symbol, "AAPL");
        assert!((cli.args.buying_power_buffer - 20.0_f64).abs() < f64::EPSILON);
        assert!((cli.args.initial_margin_requirement - 75.0_f64).abs() < f64::EPSILON);
        assert!(!cli.args.dry_run);
        assert_eq!(cli.args.web_address, "127.0.0.1:8000");
        assert!(cli.args.gateway_restart_command.is_none());
        assert_eq!(cli.args.gateway_restart_after, 30);
    }

    #[test]
    fn dry_run_flag() {
        // Confirm the run command accepts the dry-run flag.
        let cli = TestCli::try_parse_from(["run", "--dry-run"]).unwrap();

        assert!(cli.args.dry_run);
    }

    #[test]
    fn gateway_restart_flags() {
        // Confirm the run command accepts a restart command and interval, but not a zero interval.
        let cli = TestCli::try_parse_from([
            "run",
            "--gateway-restart-command",
            "systemctl restart ib-gateway",
            "--gateway-restart-after",
            "45",
        ])
        .unwrap();
        let zero = TestCli::try_parse_from(["run", "--gateway-restart-after", "0"]);

        assert_eq!(
            cli.args.gateway_restart_command.as_deref(),
            Some("systemctl restart ib-gateway"),
        );
        assert_eq!(cli.args.gateway_restart_after, 45);
        assert!(zero.is_err());
    }

    #[test]
    fn explicit_symbol() {
        // Confirm the run command accepts an explicit symbol.
        let cli = TestCli::try_parse_from(["run", "--symbol", "AAPL"]).unwrap();

        assert_eq!(cli.args.symbol, "AAPL");
    }

    #[test]
    fn validate_initial_margin_requirement() {
        // Accept both interior and upper-bound percentages while rejecting invalid values.
        let valid = TestCli::try_parse_from(["run", "--initial-margin-requirement", "100"]);
        let zero = TestCli::try_parse_from(["run", "--initial-margin-requirement", "0"]);
        let excessive = TestCli::try_parse_from(["run", "--initial-margin-requirement", "100.1"]);
        let nonfinite = TestCli::try_parse_from(["run", "--initial-margin-requirement", "NaN"]);

        assert!((valid.unwrap().args.initial_margin_requirement - 100.0_f64).abs() < f64::EPSILON);
        assert!(zero.is_err());
        assert!(excessive.is_err());
        assert!(nonfinite.is_err());
    }

    #[test]
    fn validate_buying_power_buffer() {
        // Accept both buffer boundaries while rejecting out-of-range and nonfinite values.
        let zero = TestCli::try_parse_from(["run", "--buying-power-buffer", "0"]);
        let full = TestCli::try_parse_from(["run", "--buying-power-buffer", "100"]);
        let excessive = TestCli::try_parse_from(["run", "--buying-power-buffer", "100.1"]);
        let negative = TestCli::try_parse_from(["run", "--buying-power-buffer", "-1"]);
        let nonfinite = TestCli::try_parse_from(["run", "--buying-power-buffer", "NaN"]);

        assert!(zero.is_ok());
        assert!(full.is_ok());
        assert!(excessive.is_err());
        assert!(negative.is_err());
        assert!(nonfinite.is_err());
    }

    #[test]
    fn buffer_and_round_down_buying_power() {
        // Apply the equity buffer before the margin formula and floor the result to cents.
        let buying_power = calculate_buying_power(1_000.0, 100.0, 20.0, 75.0, 0.0);

        assert!((buying_power - 933.33_f64).abs() < f64::EPSILON);
    }

    #[test]
    fn clamp_negative_buying_power() {
        // Report zero once existing margin exceeds the buffered margin budget.
        let buying_power = calculate_buying_power(1_000.0, 900.0, 20.0, 75.0, 0.0);

        assert!(buying_power.abs() < f64::EPSILON);
    }

    #[test]
    fn reserve_open_buy_order_margin() {
        // Deduct the unfilled buy notional after converting it to required margin.
        let buying_power = calculate_buying_power(1_000.0, 100.0, 20.0, 75.0, 200.0);

        assert!((buying_power - 733.33_f64).abs() < f64::EPSILON);
    }

    #[test]
    fn resynchronize_only_after_lost_items() {
        // Pass data through, skip notices, and reject gaps so the connection loop reconnects.
        let notice = Notice {
            request_id: None,
            code: 2104,
            message: "Market data farm connection is OK".to_string(),
            error_time: None,
            advanced_order_reject_json: None,
        };

        assert_eq!(
            data_or_resync(SubscriptionItem::Data(7_i32), "test updates").unwrap(),
            Some(7_i32),
        );
        assert_eq!(
            data_or_resync(SubscriptionItem::<i32>::Notice(notice), "test updates").unwrap(),
            None,
        );
        assert!(
            data_or_resync(
                SubscriptionItem::<i32>::Gap(Gap::Lagged { skipped: 3 }),
                "test updates",
            )
            .is_err(),
        );
    }

    #[test]
    fn recognize_orders_missing_at_ibkr() {
        // Model order notices IBKR sends with the order's ID.
        let notice = |code, message: &str| Notice {
            request_id: Some(1_i32),
            code,
            message: message.to_string(),
            error_time: None,
            advanced_order_reject_json: None,
        };
        let rejection = notice(10_378_i32, "EARLY order is not supported.");
        let not_found = notice(
            10_147_i32,
            "OrderId 1 that needs to be cancelled is not found.",
        );
        let finished = notice(
            10_148_i32,
            "OrderId 1 that needs to be cancelled cannot be cancelled, state: Filled.",
        );
        let warning = notice(2_109_i32, "Order Event Warning");
        let cancelled = notice(202_i32, "Order Canceled - reason:");

        // Treat errors before acknowledgment as refusals, but never refused cancellations.
        assert!(order_missing_at_ibkr(&rejection, false));
        assert!(!order_missing_at_ibkr(&rejection, true));
        assert!(!order_missing_at_ibkr(&finished, false));

        // Treat a cancellation that found no order as missing whether or not it was acknowledged.
        assert!(order_missing_at_ibkr(&not_found, false));
        assert!(order_missing_at_ibkr(&not_found, true));

        // Leave informational notices to the order's statuses.
        assert!(!order_missing_at_ibkr(&warning, false));
        assert!(!order_missing_at_ibkr(&cancelled, false));
    }

    #[test]
    fn remove_orders_by_order_or_permanent_id() {
        // Track one order with connection details and one known only by its permanent ID.
        let mut aapl = Contract::stock("AAPL").build();
        aapl.contract_id = 101_i32;
        let mut state = RuntimeState {
            persistent: state::initial(),
            volatile: initial_volatile_state(),
            dry_run: false,
            iteration_started_at: ZonedDateTime::now(),
            trading_contract: Contract::stock("AAPL").build(),
        };
        for (order_ref, perm_id) in [("stockholm:local", None), ("stockholm:remote", Some(7_i64))] {
            state.persistent.open_orders.push(state::OpenOrder {
                order_ref: order_ref.to_string(),
                perm_id,
                created_at: Timestamp::UNIX_EPOCH,
                last_cancelled_at: None,
            });
        }
        state.volatile.open_orders.insert(
            1_i32,
            VolatileOrder {
                order_ref: "stockholm:local".to_string(),
                contract: aapl,
                price: 10.0,
                side: Side::Buy,
                filled_shares: 0.0,
                remaining_shares: 2.0,
            },
        );

        // Remove each order through the identifier available for it, and nothing for unknown IDs.
        assert!(!remove_open_order(&mut state, 2_i32, None));
        assert!(remove_open_order(&mut state, 1_i32, None));
        assert!(state.volatile.open_orders.is_empty());
        assert!(remove_open_order(&mut state, 3_i32, Some(7_i64)));
        assert!(state.persistent.open_orders.is_empty());
    }

    #[test]
    fn require_early_session_server_version() {
        // Accept the first server version that supports EARLY-session orders and reject older ones.
        assert!(require_early_session_support(228_i32).is_ok());
        assert!(require_early_session_support(229_i32).is_ok());
        assert!(require_early_session_support(227_i32).is_err());
    }

    #[test]
    fn resolve_only_unambiguous_contract_ids() {
        // Model lookup rows for the same stock routed to different venues.
        let stock = Contract::stock("AAPL").build();
        let details = |contract_id, exchange| ContractDetails {
            contract: Contract {
                contract_id,
                exchange,
                ..stock.clone()
            },
            ..ContractDetails::default()
        };
        let smart = details(101_i32, "SMART".into());
        let arca = details(101_i32, "ARCA".into());

        // Accept equivalent rows and reject absent, invalid, or distinct IDs.
        assert_eq!(
            resolve_contract_id(&stock, &[smart.clone(), arca]).unwrap(),
            101_i32,
        );
        assert!(resolve_contract_id(&stock, &[]).is_err());
        assert!(resolve_contract_id(&stock, &[details(0_i32, "SMART".into())]).is_err());
        assert!(resolve_contract_id(&stock, &[smart, details(102_i32, "SMART".into())]).is_err());
    }

    #[test]
    fn total_outstanding_order_reservations() {
        // Use different routing for the sell while retaining the same contract ID.
        let mut aapl = Contract::stock("AAPL").build();
        aapl.contract_id = 101_i32;
        let aapl_on_arca = Contract {
            exchange: "ARCA".into(),
            ..aapl.clone()
        };
        let open_orders = BTreeMap::from([
            (
                1_i32,
                VolatileOrder {
                    order_ref: "stockholm:buy".to_string(),
                    contract: aapl.clone(),
                    price: 10.0,
                    side: Side::Buy,
                    filled_shares: 3.0,
                    remaining_shares: 2.0,
                },
            ),
            (
                2_i32,
                VolatileOrder {
                    order_ref: "stockholm:sell".to_string(),
                    contract: aapl_on_arca,
                    price: 20.0,
                    side: Side::Sell,
                    filled_shares: 0.0,
                    remaining_shares: 4.0,
                },
            ),
        ]);

        // Reserve orders by ID even when another instrument has the same symbol.
        let other_contract = Contract {
            contract_id: 102_i32,
            ..aapl.clone()
        };
        assert!((calculate_open_buy_order_value(&open_orders) - 20.0_f64).abs() < f64::EPSILON);
        assert!((calculate_open_sell_shares(&open_orders, &aapl) - 4.0_f64).abs() < f64::EPSILON);
        assert!(calculate_open_sell_shares(&open_orders, &other_contract).abs() < f64::EPSILON);
    }

    #[test]
    fn select_limits_for_current_trading_behavior() {
        // Suppress buys and quote directly at the ask only while liquidating.
        assert_eq!(
            calculate_order_limits(Some(10.129_f64), Some(10.231_f64), false),
            (Some(10.02_f64), Some(10.29_f64)),
        );
        assert_eq!(
            calculate_order_limits(Some(10.129_f64), Some(10.231_f64), true),
            (None, Some(10.24_f64)),
        );
        assert_eq!(
            calculate_order_limits(Some(10.129_f64), None, true),
            (None, None),
        );
    }

    #[test]
    fn track_quotes_per_contract() {
        // Record valid prices for two contracts without either affecting the other.
        let now = Timestamp::UNIX_EPOCH;
        let mut quotes = BTreeMap::new();
        update_quote(&mut quotes, 101_i32, 10.0_f64, now);
        update_quote(&mut quotes, 102_i32, 20.0_f64, now);
        assert_eq!(
            quotes.get(&101_i32),
            Some(&Quote {
                price: 10.0_f64,
                timestamp: now,
            }),
        );

        // Forget only the contract whose latest quote has no valid price.
        update_quote(&mut quotes, 101_i32, 0.0_f64, now);
        assert!(!quotes.contains_key(&101_i32));
        assert!(quotes.contains_key(&102_i32));
    }

    #[test]
    fn clear_only_stale_quotes() {
        // Give each contract a bid and ask on opposite sides of the age limit.
        let now = Timestamp::UNIX_EPOCH + SignedDuration::from_hours(1);
        let expired = now - QUOTE_MAX_AGE - SignedDuration::from_secs(1);
        let mut state = initial_volatile_state();
        update_quote(&mut state.bids, 101_i32, 10.0_f64, expired);
        update_quote(&mut state.asks, 101_i32, 10.1_f64, now);
        update_quote(&mut state.bids, 102_i32, 20.0_f64, now);
        update_quote(&mut state.asks, 102_i32, 20.1_f64, expired);

        // Clear each stale side while keeping fresh sides, including at the exact limit.
        update_quote(&mut state.bids, 103_i32, 30.0_f64, now - QUOTE_MAX_AGE);
        clear_stale_quote_prices(&mut state, now);
        assert!(!state.bids.contains_key(&101_i32));
        assert!(state.asks.contains_key(&101_i32));
        assert!(state.bids.contains_key(&102_i32));
        assert!(!state.asks.contains_key(&102_i32));
        assert!(state.bids.contains_key(&103_i32));
    }

    #[test]
    fn round_limit_prices_conservatively() {
        // Keep buys below and sells above fractional-cent strategy prices.
        assert!((round_down_to_cent(10.129_f64) - 10.12_f64).abs() < f64::EPSILON);
        assert!((round_up_to_cent(10.121_f64) - 10.13_f64).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn retain_only_valid_account_metrics() {
        // Confirm only finite numeric tracked summaries update volatile state.
        let state = RwLock::new(RuntimeState {
            persistent: state::initial(),
            volatile: initial_volatile_state(),
            dry_run: false,
            iteration_started_at: ZonedDateTime::now(),
            trading_contract: Contract::stock("AAPL").build(),
        });
        update_account_metric(&state, AccountSummaryTags::EQUITY_WITH_LOAN_VALUE, "1234.5")
            .await
            .unwrap();
        update_account_metric(&state, AccountSummaryTags::INIT_MARGIN_REQ, "234.5")
            .await
            .unwrap();
        update_account_metric(&state, AccountSummaryTags::INIT_MARGIN_REQ, "NaN")
            .await
            .unwrap();
        update_account_metric(&state, AccountSummaryTags::NET_LIQUIDATION, "9999")
            .await
            .unwrap();

        let state = state.read().await;
        assert_eq!(state.volatile.equity_with_loan_value, Some(1234.5_f64));
        assert_eq!(state.volatile.init_margin_req, Some(234.5_f64));
    }

    #[test]
    fn format_open_orders_by_order_id() {
        // Describe a buy and a sell, inserted out of order.
        let mut open_orders = BTreeMap::new();
        for (order_id, side, price) in [(9_i32, Side::Sell, 10.5_f64), (3_i32, Side::Buy, 9.25_f64)]
        {
            open_orders.insert(
                order_id,
                VolatileOrder {
                    order_ref: format!("stockholm:{order_id}"),
                    contract: Contract::stock("AAPL").build(),
                    price,
                    side,
                    filled_shares: 1.0,
                    remaining_shares: 2.0,
                },
            );
        }

        // Confirm each order is described in order ID order with its side in lowercase.
        assert_eq!(
            format_open_orders(&open_orders),
            concat!(
                "[buy AAPL @ $9.25 (1 filled, 2 remaining), ",
                "sell AAPL @ $10.50 (1 filled, 2 remaining)]",
            ),
        );
    }

    // Build a connection's state with nothing reported yet, trading AAPL as contract 102.
    fn example_runtime_state() -> RuntimeState {
        let mut trading_contract = Contract::stock("AAPL").build();
        trading_contract.contract_id = 102_i32;
        RuntimeState {
            persistent: state::initial(),
            volatile: initial_volatile_state(),
            dry_run: false,
            iteration_started_at: "2026-12-12T10:00:00-05:00[-05:00]".parse().unwrap(),
            trading_contract,
        }
    }

    #[test]
    fn connection_view_lists_account_details() {
        // Track account metrics, and positions and quotes for two contracts, inserted out of order.
        // Only one of the contracts is the trading contract, and only it has a bid.
        let mut state = example_runtime_state();
        state.volatile.equity_with_loan_value = Some(1000.0_f64);
        state.volatile.init_margin_req = Some(250.0_f64);
        let holding = |symbol, shares| Holding {
            contract: Contract::stock(symbol).build(),
            shares,
        };
        state.volatile.positions = Some(BTreeMap::from([
            (102_i32, holding("AAPL", 7.0_f64)),
            (101_i32, holding("VGT", 5.0_f64)),
        ]));
        let quote = |price| Quote {
            price,
            timestamp: Timestamp::from_second(1_800_000_000_i64).unwrap(),
        };
        state.volatile.bids = BTreeMap::from([(102_i32, quote(20.0_f64))]);
        state.volatile.asks =
            BTreeMap::from([(102_i32, quote(20.1_f64)), (101_i32, quote(10.1_f64))]);
        let connection = connection_view(&state);

        // Confirm the iteration's start time and the account metrics carry over.
        assert_eq!(connection.iteration_started_at, state.iteration_started_at);
        assert_eq!(connection.equity_with_loan_value, Some(1000.0_f64));
        assert_eq!(connection.init_margin_req, Some(250.0_f64));

        // Confirm the positions and paired quotes are sorted by contract ID, with their symbols.
        assert_eq!(
            connection.positions.map(|positions| {
                positions
                    .iter()
                    .map(|position| (position.symbol.clone(), position.shares))
                    .collect::<Vec<_>>()
            }),
            Some(vec![
                ("VGT".to_string(), 5.0_f64),
                ("AAPL".to_string(), 7.0_f64),
            ]),
        );
        let quoted_at = Timestamp::from_second(1_800_000_000_i64).unwrap();
        assert_eq!(
            connection
                .quotes
                .iter()
                .map(|quotes| {
                    (
                        quotes.symbol.as_str(),
                        quotes.bid.as_ref().map(|bid| (bid.price, bid.timestamp)),
                        quotes.ask.as_ref().map(|ask| (ask.price, ask.timestamp)),
                    )
                })
                .collect::<Vec<_>>(),
            [
                ("Unknown", None, Some((10.1_f64, quoted_at))),
                (
                    "AAPL",
                    Some((20.0_f64, quoted_at)),
                    Some((20.1_f64, quoted_at)),
                ),
            ],
        );
    }

    #[test]
    fn connection_view_lists_open_orders() {
        // Track two orders, inserted out of order, only one of which has a permanent ID and a
        // cancellation attempt.
        let mut state = example_runtime_state();
        for (order_id, side, perm_id) in
            [(9_i32, Side::Sell, Some(90_i64)), (3_i32, Side::Buy, None)]
        {
            state.persistent.open_orders.push(state::OpenOrder {
                order_ref: format!("stockholm:{order_id}"),
                perm_id,
                created_at: Timestamp::UNIX_EPOCH,
                last_cancelled_at: perm_id
                    .map(|_| Timestamp::UNIX_EPOCH + SignedDuration::from_mins(1)),
            });
            state.volatile.open_orders.insert(
                order_id,
                VolatileOrder {
                    order_ref: format!("stockholm:{order_id}"),
                    contract: Contract::stock("AAPL").build(),
                    price: 10.0,
                    side,
                    filled_shares: 0.0,
                    remaining_shares: 1.0,
                },
            );
        }

        // Confirm the orders are sorted by order ID, with permanent IDs and times from the
        // persistent state.
        assert_eq!(
            connection_view(&state)
                .open_orders
                .iter()
                .map(|order| {
                    (
                        order.order_id,
                        order.perm_id,
                        order.side.clone(),
                        order.symbol.clone(),
                        order.created_at,
                        order.last_cancelled_at,
                    )
                })
                .collect::<Vec<_>>(),
            [
                (
                    3_i32,
                    None,
                    "buy".to_string(),
                    "AAPL".to_string(),
                    Some(Timestamp::UNIX_EPOCH),
                    None,
                ),
                (
                    9_i32,
                    Some(90_i64),
                    "sell".to_string(),
                    "AAPL".to_string(),
                    Some(Timestamp::UNIX_EPOCH),
                    Some(Timestamp::from_second(60_i64).unwrap()),
                ),
            ],
        );
    }

    #[tokio::test]
    async fn connection_slot_follows_state_lifetime() {
        // Confirm there's no connection before any state is registered.
        let (connection_slot, status) = watch::channel(ConnectionSlot::default());
        let report = status.connection().await;
        assert!(report.current.is_none());
        assert!(report.disconnected_at.is_none());
        assert!(report.last_error.is_none());
        assert!(report.last_gateway_restart.is_none());

        // Register a connection's state and confirm the page sees it.
        let state = Arc::new(RwLock::new(example_runtime_state()));
        connection_slot.send_modify(|slot| slot.state = Arc::downgrade(&state));
        assert!(status.connection().await.current.is_some());

        // Drop the state, as when a connection ends, and confirm the page sees no connection, even
        // before the end of the connection is recorded.
        drop(state);
        assert!(status.connection().await.current.is_none());

        // Record the end of the connection and its error, and confirm the page sees them.
        let disconnected_at = ZonedDateTime::now();
        connection_slot.send_modify(|slot| {
            slot.disconnected_at = Some(disconnected_at.clone());
            slot.last_error = Some(web::Failure {
                at: disconnected_at.clone(),
                reason: "Connection reset".to_string(),
            });
        });
        let report = status.connection().await;
        assert!(report.current.is_none());
        assert_eq!(report.disconnected_at, Some(disconnected_at.clone()));
        let last_error = report.last_error.unwrap();
        assert_eq!(last_error.at, disconnected_at);
        assert_eq!(last_error.reason, "Connection reset");

        // Record a failed gateway restart, and confirm the page sees it.
        connection_slot.send_modify(|slot| {
            slot.last_gateway_restart = Some(web::GatewayRestart {
                at: disconnected_at.clone(),
                error: Some("exit status: 1".to_string()),
            });
        });
        let last_gateway_restart = status.connection().await.last_gateway_restart.unwrap();
        assert_eq!(last_gateway_restart.at, disconnected_at);
        assert_eq!(
            last_gateway_restart.error.as_deref(),
            Some("exit status: 1"),
        );
    }
}
