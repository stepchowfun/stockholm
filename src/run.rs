use crate::{
    SMART_EXCHANGE, assessment, connection,
    daily_screen::{self, DailyScreen},
    persistent_state, screen, web,
};
use async_openai::{Client as OpenAIClient, config::OpenAIConfig};
use clap::Args as ClapArgs;
use ibapi::{
    Client,
    accounts::{AccountSummaryResult, AccountSummaryTags, PositionUpdate},
    contracts::{Contract, ContractDetails},
    market_data::realtime::Quote,
    notices::{CancelReply, Notice},
    orders::{Action, OrderData, OrderStatus, OrderUpdate, Orders},
    prelude::{StreamExt, Subscription, SubscriptionItem},
};
use jiff::{SignedDuration, Timestamp, ZonedDateTime};
use log::{debug, info, warn};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    error::Error,
    fmt::{self, Display, Formatter},
    io, mem,
    sync::{Arc, Weak},
};
use tokio::{
    sync::{RwLock, watch},
    task::{AbortHandle, JoinSet},
};
use uuid::Uuid;

// These constants configure timing, order lifetimes, and failure recovery.
const RUN_DELAY: tokio::time::Duration = tokio::time::Duration::from_secs(1);
const CONTRACT_DETAILS_TIMEOUT: tokio::time::Duration = tokio::time::Duration::from_secs(30);
const DEFAULT_WEB_ADDRESS: &str = "127.0.0.1:8000";
const BUY_ORDER_TTL: SignedDuration = SignedDuration::from_secs(5);
const SELL_ORDER_TTL: SignedDuration = SignedDuration::from_secs(120);
const QUOTE_RETRY_DELAY: SignedDuration = SignedDuration::from_secs(10);
const CANCEL_RETRY_DELAY: SignedDuration = SignedDuration::from_secs(10);
const ORDER_REF_PREFIX: &str = "stockholm:";

// Orders that include the EARLY session need this server version, matching ibapi's
// `server_versions::EARLY_SESSION`.
const EARLY_SESSION_SERVER_VERSION: i32 = 228_i32;

// These arguments configure the trading bot.
#[derive(ClapArgs)]
pub struct Args {
    /// Log orders and cancellations instead of sending them, and leave the state file untouched.
    #[arg(long)]
    dry_run: bool,

    /// Address on which to serve the status page.
    #[arg(long, default_value = DEFAULT_WEB_ADDRESS)]
    web_address: String,

    // How to recover when the bot can't connect to IB Gateway
    #[command(flatten)]
    connection: connection::Args,
}

// Supply the same defaults when the run subcommand is omitted.
impl Default for Args {
    fn default() -> Self {
        Self {
            dry_run: false,
            web_address: DEFAULT_WEB_ADDRESS.to_string(),
            connection: connection::Args::default(),
        }
    }
}

// This is everything the bot keeps in memory for one connection to Interactive Brokers. Dropping
// it, as when the connection ends, cancels its background tasks.
struct ConnectionState {
    // The data also used by the streams, the background tasks, and the status page
    shared: Arc<RwLock<SharedState>>,

    // The background task running the daily screen, if there is one
    daily_screen: JoinSet<()>,

    // The background tasks streaming quotes, each of which ends with its contract ID and why it
    // ended
    quote_streams: JoinSet<(i32, String)>,

    // How to cancel each contract's quote stream, keyed by contract ID
    quote_stream_handles: HashMap<i32, AbortHandle>,

    // When each contract's quote stream last ended unexpectedly, keyed by contract ID, while that
    // was recent enough to delay subscribing again
    quote_stream_failures: BTreeMap<i32, Timestamp>,
}

// This data is shared behind one lock, so our record of the orders and what Interactive Brokers
// reports about them change together. Background tasks refer to it, so if it owned any, it would
// never be dropped. Deriving `Clone` rules that out, since a `JoinSet` can't be cloned, and
// requires every type stored here to derive it too [tag:shared_state_is_clone].
#[derive(Clone)]
pub struct SharedState {
    // Our own record, loaded from disk for each connection and saved whenever it changes
    pub persistent: persistent_state::PersistentState,

    // What Interactive Brokers has reported on this connection
    pub broker: BrokerState,

    // This says whether orders and cancellations are only logged and state changes stay in memory.
    // It's a setting fixed for the whole run rather than state; it lives here so every function
    // that saves state can see it.
    pub dry_run: bool,
}

// This state is rebuilt from what Interactive Brokers reports on each connection. Its maps are
// ordered by ID, which the status log and status page rely on to list entries in a stable order.
// `Clone` is derived due to [ref:shared_state_is_clone].
#[derive(Clone)]
pub struct BrokerState {
    // Details for open orders, keyed by their connection-specific order identifier
    pub open_orders: BTreeMap<i32, BrokerOrder>,

    // Current positions keyed by contract ID, or `None` until the initial snapshot completes;
    // afterward, contracts absent from the map, or with a quantity of zero after a position
    // closes, hold no position
    pub positions: Option<BTreeMap<i32, Holding>>,

    // The most recently reported account equity including loan value
    pub equity_with_loan_value: Option<f64>,

    // The most recently reported initial margin requirement
    pub init_margin_req: Option<f64>,

    // The contracts whose quotes are streamed, keyed by contract ID
    pub quotes: BTreeMap<i32, QuotedContract>,
}

// These details, reported by Interactive Brokers, describe one open Stockholm order. `Clone` is
// derived due to [ref:shared_state_is_clone].
#[derive(Clone)]
pub struct BrokerOrder {
    // The stable Stockholm-generated reference attached to the order
    pub order_ref: String,

    // The contract associated with this order
    pub contract: Contract,

    // The order's limit price
    pub price: f64,

    // Whether the order buys or sells
    pub side: Side,

    // The quantity filled so far
    pub filled_quantity: f64,

    // The quantity still awaiting execution
    pub remaining_quantity: f64,
}

// This direction distinguishes buy orders from sell orders.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Side {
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

// This holding is the account's position in one contract. `Clone` is derived due to
// [ref:shared_state_is_clone].
#[derive(Clone)]
pub struct Holding {
    // The contract held
    pub contract: Contract,

    // The quantity held: shares, or contracts for options, and negative for a short position
    pub quantity: f64,
}

// This contract's quotes are streamed, and its market data is kept up to date. `Clone` is derived
// due to [ref:shared_state_is_clone].
#[derive(Clone)]
pub struct QuotedContract {
    // The contract quoted
    pub contract: Contract,

    // The latest market data, empty until the first update arrives
    pub quote: Quote,

    // When the latest update arrived, if one has
    pub updated_at: Option<Timestamp>,
}

// Save the persistent state, except in a dry run, which must not disturb a live instance's file.
fn save_state(shared_state: &SharedState) -> io::Result<()> {
    if shared_state.dry_run {
        Ok(())
    } else {
        persistent_state::save(&shared_state.persistent)
    }
}

// Construct empty broker state before any reports arrive.
pub fn initial_broker_state() -> BrokerState {
    BrokerState {
        open_orders: BTreeMap::new(),
        positions: None,
        equity_with_loan_value: None,
        init_margin_req: None,
        quotes: BTreeMap::new(),
    }
}

// Run the trading bot, reconnecting to IB Gateway whenever the connection ends.
pub async fn run(address: &str, client_id: i32, args: &Args) -> Result<(), Box<dyn Error>> {
    // Set up the OpenAI client for the daily screen first, so a missing API key stops the bot
    // before it trades.
    let openai = assessment::client()?;

    // Serve the status page for the life of the process, independently of broker connections.
    let (shared_state_sender, shared_state_receiver) = watch::channel(Weak::new());
    let (connection_history, connection_history_receiver) =
        watch::channel(web::ConnectionHistory::default());
    let (daily_screen, daily_screen_receiver) = watch::channel(DailyScreen::default());
    tokio::spawn(web::serve(
        args.web_address.clone(),
        ZonedDateTime::now(),
        args.dry_run,
        shared_state_receiver,
        connection_history_receiver,
        daily_screen_receiver,
    ));

    // Make it clear from the start that no orders will reach Interactive Brokers.
    if args.dry_run {
        info!("Dry run: orders and cancellations will be logged but not sent.");
    }

    // Trade on every connection to Interactive Brokers for the life of the process.
    connection::run(
        address,
        client_id,
        &args.connection,
        connection_history,
        async |client| {
            run_with_connection(client, &openai, args, &shared_state_sender, &daily_screen).await
        },
    )
    .await
}

// Run the control and streaming futures together on one connection.
async fn run_with_connection(
    client: &Arc<Client>,
    openai: &OpenAIClient<OpenAIConfig>,
    args: &Args,
    shared_state_sender: &watch::Sender<Weak<RwLock<SharedState>>>,
    daily_screen: &watch::Sender<DailyScreen>,
) -> Result<(), Box<dyn Error>> {
    // Stop before trading on a gateway that ibapi would refuse to send our orders to.
    require_early_session_support(client.server_version())?;

    // Load our own record and pair it with empty state for what the broker will report. The
    // status page can read it until it's dropped when this connection ends.
    let shared_state = Arc::new(RwLock::new(SharedState {
        persistent: persistent_state::load().unwrap_or_else(|error| {
            warn!(
                "Unable to load state from disk. Proceeding with initial state. Details: {error}",
            );
            persistent_state::initial()
        }),
        broker: initial_broker_state(),
        dry_run: args.dry_run,
    }));
    shared_state_sender.send_replace(Arc::downgrade(&shared_state));

    // Start without any background tasks, which the control steps add.
    let mut connection_state = ConnectionState {
        shared: shared_state.clone(),
        daily_screen: JoinSet::new(),
        quote_streams: JoinSet::new(),
        quote_stream_handles: HashMap::new(),
        quote_stream_failures: BTreeMap::new(),
    };

    // Subscribe before reconciling the initial snapshot so intervening order updates are buffered.
    let order_updates = client.order_update_stream().await?;
    fetch_orders(client, &shared_state).await?;

    // Keep every operating loop alive until any one of them requires a reconnect. The daily screen
    // uses the screen command's defaults.
    let screen_args = screen::Args::default();
    tokio::try_join!(
        // Run control steps until one fails.
        async {
            loop {
                if let Err(error) = run_control_step(
                    client,
                    openai,
                    &screen_args,
                    daily_screen,
                    &mut connection_state,
                )
                .await
                {
                    break Err::<(), _>(error);
                }
                tokio::time::sleep(RUN_DELAY).await;
            }
        },
        stream_account_summary(client, &shared_state),
        stream_order_updates(order_updates, &shared_state),
        stream_positions(client, &shared_state),
    )?;

    Ok(())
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

// Look up a contract's IBKR contract ID, which quotes and orders need.
#[expect(dead_code, reason = "Kept for the options strategy.")]
async fn resolve_contract(client: &Client, contract: &mut Contract) -> Result<(), Box<dyn Error>> {
    let matches = client
        .contract_details(contract)
        .subscribe()
        .await?
        .collect_to_end_within(CONTRACT_DETAILS_TIMEOUT)
        .await?;
    contract.contract_id = resolve_contract_id(contract, &matches)?;
    info!(
        "Resolved {} to IBKR contract ID {}.",
        contract.symbol,
        contract.contract_id,
    );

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

// Run one control-loop step: log the bot's status, stream quotes for every contract held, and
// start the daily screen if it's due.
async fn run_control_step(
    client: &Arc<Client>,
    openai: &OpenAIClient<OpenAIConfig>,
    screen_args: &screen::Args,
    daily_screen: &watch::Sender<DailyScreen>,
    connection_state: &mut ConnectionState,
) -> Result<(), Box<dyn Error>> {
    // Log the account and open orders.
    {
        let shared_state = connection_state.shared.read().await;
        let broker_state = &shared_state.broker;
        info!(
            "Equity: {}; initial margin requirement: {}; open orders: {}",
            broker_state
                .equity_with_loan_value
                .map_or_else(|| "unavailable".to_string(), |equity| equity.to_string()),
            broker_state
                .init_margin_req
                .map_or_else(|| "unavailable".to_string(), |margin| margin.to_string()),
            format_open_orders(&broker_state.open_orders),
        );
    }

    // Keep a quote stream for every contract held.
    reconcile_quote_streams(client, connection_state).await?;

    // Collect the daily screen if it has finished. It records its own result for the status page,
    // so only a panic needs handling, and it fails the step.
    while let Some(result) = connection_state.daily_screen.try_join_next() {
        result?;
    }

    // Start the daily screen in the background if it's due and one isn't already in progress, so a
    // slow screen never holds up a step.
    if connection_state.daily_screen.is_empty() && daily_screen.borrow().due(Timestamp::now()) {
        let (client, openai, screen_args, daily_screen) = (
            client.clone(),
            openai.clone(),
            screen_args.clone(),
            daily_screen.clone(),
        );
        connection_state.daily_screen.spawn(async move {
            daily_screen::attempt(&client, &openai, &screen_args, &daily_screen).await;
        });
    }

    Ok(())
}

// Stream account summary updates across all accessible accounts.
async fn stream_account_summary(
    client: &Client,
    shared_state: &RwLock<SharedState>,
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
                // Retain valid account metrics for the control steps and the status page.
                update_account_metric(shared_state, &summary.tag, &summary.value).await?;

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
    shared_state: &RwLock<SharedState>,
) -> Result<(), Box<dyn Error>> {
    // Log the start of the stream subscribed before the initial order reconciliation.
    debug!("Streaming order updates…");

    // Process and log every order-related event while propagating stream failures.
    while let Some(item) = updates.next().await {
        // Stop tracking an order that IBKR rejected or reports it doesn't have.
        if let Ok(SubscriptionItem::Notice(notice)) = &item
            && let Some(order_id) = notice.request_id
            && forget_missing_order(shared_state, order_id, notice).await?
        {
            warn!("Stopped tracking order {order_id}, which IBKR doesn't have: {notice}");
        }

        // Skip notices and resynchronize after lost updates.
        let Some(update) = data_or_resync(item?, "order updates")? else {
            continue;
        };

        // Keep persistent identities and broker details synchronized for managed orders.
        match &update {
            OrderUpdate::OpenOrder(data) if data.order.order_ref.starts_with(ORDER_REF_PREFIX) => {
                update_open_order(shared_state, data).await?;
            }
            OrderUpdate::OrderStatus(status) => {
                update_order_status(shared_state, status).await?;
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
    shared_state: &RwLock<SharedState>,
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
        let mut shared_state = shared_state.write().await;
        match update {
            PositionUpdate::Position(position) => {
                shared_state
                    .broker
                    .positions
                    .as_mut()
                    .unwrap_or(&mut snapshot)
                    .insert(
                        position.contract.contract_id,
                        Holding {
                            contract: position.contract,
                            quantity: position.position,
                        },
                    );
            }
            PositionUpdate::End => {
                shared_state
                    .broker
                    .positions
                    .get_or_insert_with(|| mem::take(&mut snapshot));
            }
        }
    }

    Err(ibapi::Error::UnexpectedEndOfStream.into())
}

// Start and stop quote streams so there's one for every contract held, after collecting the streams
// that ended. A stream that ended unexpectedly starts again after a delay, if it's still needed.
async fn reconcile_quote_streams(
    client: &Arc<Client>,
    connection_state: &mut ConnectionState,
) -> Result<(), Box<dyn Error>> {
    // Collect the streams that ended, ignoring those cancelled in earlier steps, and record when
    // they failed. A panic fails the step.
    let now = Timestamp::now();
    let mut ended = Vec::new();
    while let Some(result) = connection_state.quote_streams.try_join_next_with_id() {
        let (task_id, (contract_id, reason)) = match result {
            Ok(ended) => ended,
            Err(error) if error.is_cancelled() => continue,
            Err(error) => return Err(error.into()),
        };
        if connection_state
            .quote_stream_handles
            .get(&contract_id)
            .is_some_and(|handle| handle.id() == task_id)
        {
            connection_state.quote_stream_handles.remove(&contract_id);
            connection_state
                .quote_stream_failures
                .insert(contract_id, now);
            ended.push(contract_id);
            warn!(
                "The quote stream for contract {contract_id} ended. Retrying in {} seconds if it's \
                 still needed. Details: {reason}",
                QUOTE_RETRY_DELAY.as_secs(),
            );
        }
    }

    // Forget failures old enough to retry.
    connection_state
        .quote_stream_failures
        .retain(|_, failed_at| now < *failed_at + QUOTE_RETRY_DELAY);

    // Under one lock, forget the quotes of the streams that ended, decide which streams to start
    // and stop, and update the quotes to match. Each new stream gets an empty quote for it to fill
    // in.
    let (to_start, to_stop) = {
        let mut shared_state = connection_state.shared.write().await;
        let broker_state = &mut shared_state.broker;
        for contract_id in ended {
            broker_state.quotes.remove(&contract_id);
        }
        let (to_start, to_stop) = plan_quote_streams(
            &quote_contracts(broker_state.positions.as_ref()),
            &connection_state
                .quote_stream_handles
                .keys()
                .copied()
                .collect(),
            &connection_state.quote_stream_failures,
        );
        for contract_id in &to_stop {
            broker_state.quotes.remove(contract_id);
        }
        for contract in &to_start {
            broker_state.quotes.insert(
                contract.contract_id,
                QuotedContract {
                    contract: contract.clone(),
                    quote: Quote::default(),
                    updated_at: None,
                },
            );
        }
        (to_start, to_stop)
    };

    // Stop the streams no longer needed.
    for contract_id in to_stop {
        if let Some(handle) = connection_state.quote_stream_handles.remove(&contract_id) {
            handle.abort();
        }
        debug!("Stopped the quote stream for contract {contract_id}.");
    }

    // Start the streams newly needed.
    for contract in to_start {
        let contract_id = contract.contract_id;
        let (client, shared_state) = (client.clone(), connection_state.shared.clone());
        let handle = connection_state.quote_streams.spawn(async move {
            let reason = match stream_quotes(&client, &contract, &shared_state).await {
                Ok(()) => "The stream ended.".to_string(),
                Err(error) => error.to_string(),
            };
            (contract_id, reason)
        });
        connection_state
            .quote_stream_handles
            .insert(contract_id, handle);
    }

    Ok(())
}

// List the contracts that need quotes, keyed by contract ID: every contract with a nonzero
// position, routed through the smart router. There are none until the initial snapshot completes.
fn quote_contracts(positions: Option<&BTreeMap<i32, Holding>>) -> BTreeMap<i32, Contract> {
    positions
        .into_iter()
        .flatten()
        .filter(|(_, holding)| holding.quantity.abs() > 0.0_f64)
        .map(|(&contract_id, holding)| {
            let mut contract = holding.contract.clone();
            contract.exchange = SMART_EXCHANGE.into();
            (contract_id, contract)
        })
        .collect()
}

// Compare the contracts that need quotes with those already streamed, returning the contracts
// whose streams should start and the IDs of those whose streams should stop. A contract whose
// stream recently failed waits for its retry.
fn plan_quote_streams(
    needed: &BTreeMap<i32, Contract>,
    streamed: &HashSet<i32>,
    failures: &BTreeMap<i32, Timestamp>,
) -> (Vec<Contract>, Vec<i32>) {
    let to_start = needed
        .iter()
        .filter(|(contract_id, _)| {
            !streamed.contains(contract_id) && !failures.contains_key(contract_id)
        })
        .map(|(_, contract)| contract.clone())
        .collect();
    let mut to_stop = streamed
        .iter()
        .filter(|contract_id| !needed.contains_key(contract_id))
        .copied()
        .collect::<Vec<_>>();
    to_stop.sort_unstable();
    (to_start, to_stop)
}

// Stream a contract's market data into its quote until the stream fails. Its quote must already be
// in the state, and updates stop once it's gone.
async fn stream_quotes(
    client: &Client,
    contract: &Contract,
    shared_state: &RwLock<SharedState>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    // Subscribe to streaming market data, which IBKR sends whenever a price or size changes.
    let mut ticks = client.market_data(contract).subscribe().await?;
    debug!(
        "Streaming quotes for {} ({}).",
        contract.symbol,
        contract.contract_id,
    );

    // Fold each update into the quote, logging notices and failing on lost updates, which would
    // leave the quote wrong until the next change.
    while let Some(item) = ticks.next().await {
        let tick = match item? {
            SubscriptionItem::Data(tick) => tick,
            SubscriptionItem::Notice(notice) => {
                if notice.is_error() {
                    warn!("Notice on quotes for {}: {notice}", contract.symbol);
                } else {
                    debug!("Notice on quotes for {}: {notice}", contract.symbol);
                }
                continue;
            }
            SubscriptionItem::Gap(gap) => {
                return Err(format!("Lost quotes for {} ({gap}).", contract.symbol).into());
            }
        };
        if let Some(quoted) = shared_state
            .write()
            .await
            .broker
            .quotes
            .get_mut(&contract.contract_id)
        {
            quoted.quote.apply(&tick);
            quoted.updated_at = Some(Timestamp::now());
        }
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

// Format open orders consistently for the control-loop status log.
fn format_open_orders(open_orders: &BTreeMap<i32, BrokerOrder>) -> String {
    // Include the execution progress needed to understand reserved cash and quantities, in order ID
    // order so repeated status lines remain easy to compare.
    let open_orders = open_orders
        .values()
        .map(|order| {
            format!(
                "{} {} @ ${:.2} ({} filled, {} remaining)",
                order.side,
                order.contract.symbol,
                order.price,
                order.filled_quantity,
                order.remaining_quantity,
            )
        })
        .collect::<Vec<_>>()
        .join(", ");

    format!("[{open_orders}]")
}

// Cancel expired orders whose most recent cancellation attempt is old enough to retry.
#[expect(dead_code, reason = "Kept for the options strategy.")]
async fn cancel_expired_orders(
    client: &Client,
    shared_state: &RwLock<SharedState>,
) -> Result<(), Box<dyn Error>> {
    // Join order representations and persist cancellation attempts under one state guard.
    let (cancellation_attempts, dry_run) = {
        let mut shared_state = shared_state.write().await;
        let broker_orders = shared_state
            .broker
            .open_orders
            .iter()
            .map(|(&order_id, order)| (order.order_ref.clone(), (order_id, order.side)))
            .collect::<HashMap<_, _>>();
        let mut attempts = Vec::new();
        for order in &mut shared_state.persistent.open_orders {
            let Some((order_id, side)) = broker_orders.get(&order.order_ref) else {
                continue;
            };
            if cancellation_due(order, *side) {
                order.last_cancelled_at = Some(Timestamp::now());
                attempts.push((*order_id, order.order_ref.clone()));
            }
        }
        if !attempts.is_empty() {
            save_state(&shared_state)?;
        }
        (attempts, shared_state.dry_run)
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

// Place a limit order to buy or sell the requested quantity.
#[expect(dead_code, reason = "Kept for the options strategy.")]
async fn place_limit_order(
    client: &Client,
    contract: &Contract,
    side: Side,
    quantity: f64,
    limit: f64,
    shared_state: &RwLock<SharedState>,
) -> Result<(), Box<dyn Error>> {
    // Build an order eligible for every trading session, with a stable Stockholm-generated
    // correlation reference.
    let order_ref = format!("{ORDER_REF_PREFIX}{}", Uuid::new_v4().simple());
    let builder = client.order(contract);
    let mut order = match side {
        Side::Buy => builder.buy(quantity),
        Side::Sell => builder.sell(quantity),
    }
    .limit(limit)
    .outside_rth()
    .order_ref(&order_ref)
    .build()?;
    order.include_early = true;

    // Log the order instead of recording and submitting it during a dry run.
    if shared_state.read().await.dry_run {
        info!(
            "Dry run: would submit limit {side} ({order_ref}): {quantity} {} @ ${limit:.2}",
            contract.symbol,
        );
        return Ok(());
    }

    // Record both representations and persist the pending order before submitting it.
    let order_id = client.next_order_id();
    {
        let mut shared_state = shared_state.write().await;
        shared_state
            .persistent
            .open_orders
            .push(persistent_state::OpenOrder {
                order_ref: order_ref.clone(),
                perm_id: None,
                created_at: Timestamp::now(),
                last_cancelled_at: None,
            });
        shared_state.broker.open_orders.insert(
            order_id,
            BrokerOrder {
                order_ref: order_ref.clone(),
                contract: contract.clone(),
                price: limit,
                side,
                filled_quantity: 0.0_f64,
                remaining_quantity: quantity,
            },
        );
        save_state(&shared_state)?;
    }

    // Submit the order only after its state has been safely persisted.
    client.submit_order(order_id, contract, &order).await?;
    info!(
        "Submitted limit {side} {order_id} ({order_ref}): {quantity} {} @ ${limit:.2}",
        contract.symbol,
    );

    Ok(())
}

// Reconcile current open orders placed by Stockholm.
async fn fetch_orders(
    client: &Client,
    shared_state: &RwLock<SharedState>,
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
                    update_open_order(shared_state, &data).await?;
                    debug!("Stockholm open order: {data:?}");
                }
            }
            Orders::OrderStatus(status) => {
                update_order_status(shared_state, &status).await?;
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
        let mut shared_state = shared_state.write().await;
        let previous_len = shared_state.persistent.open_orders.len();
        shared_state
            .persistent
            .open_orders
            .retain(|order| open_order_refs.contains(&order.order_ref));
        shared_state
            .broker
            .open_orders
            .retain(|_, order| open_order_refs.contains(&order.order_ref));
        if shared_state.persistent.open_orders.len() != previous_len {
            save_state(&shared_state)?;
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
    shared_state: &RwLock<SharedState>,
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
    let mut shared_state = shared_state.write().await;
    match tag {
        AccountSummaryTags::EQUITY_WITH_LOAN_VALUE => {
            shared_state.broker.equity_with_loan_value = Some(value);
        }
        AccountSummaryTags::INIT_MARGIN_REQ => shared_state.broker.init_margin_req = Some(value),
        _ => {}
    }

    Ok(())
}

// Record the latest details for an open Stockholm order.
async fn update_open_order(shared_state: &RwLock<SharedState>, data: &OrderData) -> io::Result<()> {
    // Require a broker identity so tracked orders can be matched to the correct position.
    if data.contract.contract_id <= 0_i32 {
        return Err(io::Error::other(format!(
            "IBKR returned no valid contract ID for Stockholm order {}.",
            data.order.order_ref,
        )));
    }

    // Validate connection-specific details before changing either representation.
    let broker_order = BrokerOrder {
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
        filled_quantity: data.order.filled_quantity,
        remaining_quantity: data.order.total_quantity - data.order.filled_quantity,
    };

    // Refresh broker details and persistent identifiers under one state guard.
    let perm_id = (data.order.perm_id != 0).then_some(data.order.perm_id);
    let mut shared_state = shared_state.write().await;
    shared_state
        .broker
        .open_orders
        .insert(data.order.order_id, broker_order);
    let changed = if let Some(order) = shared_state
        .persistent
        .open_orders
        .iter_mut()
        .find(|order| order.order_ref == data.order.order_ref)
    {
        let changed = order.perm_id != perm_id;
        order.perm_id = perm_id;
        changed
    } else {
        shared_state
            .persistent
            .open_orders
            .push(persistent_state::OpenOrder {
                order_ref: data.order.order_ref.clone(),
                perm_id,
                created_at: Timestamp::now(),
                last_cancelled_at: None,
            });
        true
    };
    if changed {
        save_state(&shared_state)?;
    }

    Ok(())
}

// Apply a status and persist any terminal removal under one state guard.
async fn update_order_status(
    shared_state: &RwLock<SharedState>,
    status: &OrderStatus,
) -> io::Result<()> {
    // Keep the state guard until both representations and durable state are updated.
    let mut shared_state = shared_state.write().await;
    let persistent_changed = if status.status.is_terminal() {
        remove_open_order(
            &mut shared_state,
            status.order_id,
            (status.perm_id != 0).then_some(status.perm_id),
        )
    } else {
        if let Some(order) = shared_state.broker.open_orders.get_mut(&status.order_id) {
            order.filled_quantity = status.filled;
            order.remaining_quantity = status.remaining;
        }
        false
    };
    if persistent_changed {
        save_state(&shared_state)?;
    }

    Ok(())
}

// Stop tracking an order when a notice shows IBKR doesn't have it, and report whether it stopped.
async fn forget_missing_order(
    shared_state: &RwLock<SharedState>,
    order_id: i32,
    notice: &Notice,
) -> io::Result<bool> {
    // Consider only orders tracked on this connection, noting whether IBKR has acknowledged them.
    let mut shared_state = shared_state.write().await;
    let Some(order_ref) = shared_state
        .broker
        .open_orders
        .get(&order_id)
        .map(|order| order.order_ref.clone())
    else {
        return Ok(false);
    };
    let acknowledged = shared_state
        .persistent
        .open_orders
        .iter()
        .any(|order| order.order_ref == order_ref && order.perm_id.is_some());
    if !order_missing_at_ibkr(notice, acknowledged) {
        return Ok(false);
    }

    // Remove both representations and persist the removal under one state guard.
    if remove_open_order(&mut shared_state, order_id, None) {
        save_state(&shared_state)?;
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
fn remove_open_order(shared_state: &mut SharedState, order_id: i32, perm_id: Option<i64>) -> bool {
    // Match by the connection's order ID, or by permanent ID for orders without local details.
    let order_ref = shared_state
        .broker
        .open_orders
        .remove(&order_id)
        .map(|order| order.order_ref);
    let previous_len = shared_state.persistent.open_orders.len();
    if let Some(order_ref) = order_ref {
        shared_state
            .persistent
            .open_orders
            .retain(|order| order.order_ref != order_ref);
    } else if let Some(perm_id) = perm_id {
        shared_state
            .persistent
            .open_orders
            .retain(|order| order.perm_id != Some(perm_id));
    }

    shared_state.persistent.open_orders.len() != previous_len
}

// Total the notional still reserved by active buy orders.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Kept for the options strategy.")
)]
fn calculate_open_buy_order_value(open_orders: &BTreeMap<i32, BrokerOrder>) -> f64 {
    // Reserve only the unfilled notional of orders that increase the long position.
    open_orders
        .values()
        .filter(|order| order.side == Side::Buy)
        .map(|order| order.price * order.remaining_quantity)
        .sum()
}

// Total the quantity still reserved by active sell orders.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Kept for the options strategy.")
)]
fn calculate_open_sell_quantity(
    open_orders: &BTreeMap<i32, BrokerOrder>,
    contract: &Contract,
) -> f64 {
    // Reserve only unfilled sells for the contract whose position we track.
    open_orders
        .values()
        .filter(|order| {
            order.contract.contract_id == contract.contract_id && order.side == Side::Sell
        })
        .map(|order| order.remaining_quantity)
        .sum()
}

// Determine whether an open order has expired and is eligible for another cancellation attempt.
fn cancellation_due(order: &persistent_state::OpenOrder, side: Side) -> bool {
    // Apply the side-specific lifetime.
    let time_to_live = match side {
        Side::Buy => BUY_ORDER_TTL,
        Side::Sell => SELL_ORDER_TTL,
    };

    // Space repeated cancellation requests even after the order has expired.
    Timestamp::now() >= order.created_at + time_to_live
        && order.last_cancelled_at.is_none_or(|last_cancelled_at| {
            Timestamp::now() >= last_cancelled_at + CANCEL_RETRY_DELAY
        })
}

// Calculate buffered buying power and round it down to the nearest cent.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Kept for the options strategy.")
)]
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
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Kept for the options strategy.")
)]
fn round_up_to_cent(price: f64) -> f64 {
    (price * 100.0_f64).ceil() / 100.0_f64
}

#[cfg(test)]
mod tests {
    use super::{
        Args, BrokerOrder, Holding, SharedState, Side, calculate_buying_power,
        calculate_open_buy_order_value, calculate_open_sell_quantity, data_or_resync,
        format_open_orders, initial_broker_state, order_missing_at_ibkr, plan_quote_streams,
        quote_contracts, remove_open_order, require_early_session_support, resolve_contract_id,
        round_down_to_cent, round_up_to_cent, update_account_metric,
    };
    use crate::persistent_state;
    use clap::Parser;
    use ibapi::{
        accounts::AccountSummaryTags,
        contracts::{Contract, ContractDetails},
        notices::Notice,
        prelude::{Gap, SubscriptionItem},
    };
    use jiff::Timestamp;
    use std::collections::{BTreeMap, HashSet};
    use tokio::sync::RwLock;

    // This parser exposes the run arguments for focused tests.
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn default_args() {
        // Confirm the run command's defaults.
        let cli = TestCli::try_parse_from(["run"]).unwrap();

        assert!(!cli.args.dry_run);
        assert_eq!(cli.args.web_address, "127.0.0.1:8000");
    }

    #[test]
    fn dry_run_flag() {
        // Confirm the run command accepts the dry-run flag.
        let cli = TestCli::try_parse_from(["run", "--dry-run"]).unwrap();

        assert!(cli.args.dry_run);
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
        let mut shared_state = SharedState {
            persistent: persistent_state::initial(),
            broker: initial_broker_state(),
            dry_run: false,
        };
        for (order_ref, perm_id) in [("stockholm:local", None), ("stockholm:remote", Some(7_i64))] {
            shared_state
                .persistent
                .open_orders
                .push(persistent_state::OpenOrder {
                    order_ref: order_ref.to_string(),
                    perm_id,
                    created_at: Timestamp::UNIX_EPOCH,
                    last_cancelled_at: None,
                });
        }
        shared_state.broker.open_orders.insert(
            1_i32,
            BrokerOrder {
                order_ref: "stockholm:local".to_string(),
                contract: aapl,
                price: 10.0,
                side: Side::Buy,
                filled_quantity: 0.0,
                remaining_quantity: 2.0,
            },
        );

        // Remove each order through the identifier available for it, and nothing for unknown IDs.
        assert!(!remove_open_order(&mut shared_state, 2_i32, None));
        assert!(remove_open_order(&mut shared_state, 1_i32, None));
        assert!(shared_state.broker.open_orders.is_empty());
        assert!(remove_open_order(&mut shared_state, 3_i32, Some(7_i64)));
        assert!(shared_state.persistent.open_orders.is_empty());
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
                BrokerOrder {
                    order_ref: "stockholm:buy".to_string(),
                    contract: aapl.clone(),
                    price: 10.0,
                    side: Side::Buy,
                    filled_quantity: 3.0,
                    remaining_quantity: 2.0,
                },
            ),
            (
                2_i32,
                BrokerOrder {
                    order_ref: "stockholm:sell".to_string(),
                    contract: aapl_on_arca,
                    price: 20.0,
                    side: Side::Sell,
                    filled_quantity: 0.0,
                    remaining_quantity: 4.0,
                },
            ),
        ]);

        // Reserve orders by ID even when another instrument has the same symbol.
        let other_contract = Contract {
            contract_id: 102_i32,
            ..aapl.clone()
        };
        assert!((calculate_open_buy_order_value(&open_orders) - 20.0_f64).abs() < f64::EPSILON);
        assert!((calculate_open_sell_quantity(&open_orders, &aapl) - 4.0_f64).abs() < f64::EPSILON);
        assert!(calculate_open_sell_quantity(&open_orders, &other_contract).abs() < f64::EPSILON);
    }

    #[test]
    fn quote_every_contract_held() {
        // Quote nothing before the initial snapshot completes.
        assert!(quote_contracts(None).is_empty());

        // Quote long and short positions, but not closed ones, through the smart router.
        let holding = |symbol: &str, contract_id, quantity| {
            let contract = Contract {
                contract_id,
                symbol: symbol.into(),
                exchange: "".into(),
                ..Contract::default()
            };
            (contract_id, Holding { contract, quantity })
        };
        let positions = BTreeMap::from([
            holding("AAPL", 101_i32, 10.0_f64),
            holding("VGT", 102_i32, 0.0_f64),
            holding("MSFT", 103_i32, -2.0_f64),
        ]);
        let contracts = quote_contracts(Some(&positions));
        assert_eq!(
            contracts.keys().copied().collect::<Vec<_>>(),
            vec![101_i32, 103_i32],
        );
        assert!(
            contracts
                .values()
                .all(|contract| contract.exchange == "SMART"),
        );
    }

    #[test]
    fn plan_quote_streams_from_differences() {
        // Need three contracts, one of whose streams recently failed, while streaming one of them
        // and two others.
        let contract = |contract_id| Contract {
            contract_id,
            ..Contract::default()
        };
        let needed = BTreeMap::from([
            (101_i32, contract(101_i32)),
            (102_i32, contract(102_i32)),
            (103_i32, contract(103_i32)),
        ]);
        let streamed = HashSet::from([101_i32, 105_i32, 104_i32]);
        let failures = BTreeMap::from([(103_i32, Timestamp::UNIX_EPOCH)]);

        // Start only the missing stream that isn't waiting to retry, and stop the others in order.
        let (to_start, to_stop) = plan_quote_streams(&needed, &streamed, &failures);
        assert_eq!(
            to_start
                .iter()
                .map(|contract| contract.contract_id)
                .collect::<Vec<_>>(),
            vec![102_i32],
        );
        assert_eq!(to_stop, vec![104_i32, 105_i32]);
    }

    #[test]
    fn round_limit_prices_conservatively() {
        // Keep buys below and sells above fractional-cent strategy prices.
        assert!((round_down_to_cent(10.129_f64) - 10.12_f64).abs() < f64::EPSILON);
        assert!((round_up_to_cent(10.121_f64) - 10.13_f64).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn retain_only_valid_account_metrics() {
        // Confirm only finite numeric tracked summaries update the broker state.
        let shared_state = RwLock::new(SharedState {
            persistent: persistent_state::initial(),
            broker: initial_broker_state(),
            dry_run: false,
        });
        update_account_metric(
            &shared_state,
            AccountSummaryTags::EQUITY_WITH_LOAN_VALUE,
            "1234.5",
        )
        .await
        .unwrap();
        update_account_metric(&shared_state, AccountSummaryTags::INIT_MARGIN_REQ, "234.5")
            .await
            .unwrap();
        update_account_metric(&shared_state, AccountSummaryTags::INIT_MARGIN_REQ, "NaN")
            .await
            .unwrap();
        update_account_metric(&shared_state, AccountSummaryTags::NET_LIQUIDATION, "9999")
            .await
            .unwrap();

        let shared_state = shared_state.read().await;
        assert_eq!(shared_state.broker.equity_with_loan_value, Some(1234.5_f64));
        assert_eq!(shared_state.broker.init_margin_req, Some(234.5_f64));
    }

    #[test]
    fn format_open_orders_by_order_id() {
        // Describe a buy and a sell, inserted out of order.
        let mut open_orders = BTreeMap::new();
        for (order_id, side, price) in [(9_i32, Side::Sell, 10.5_f64), (3_i32, Side::Buy, 9.25_f64)]
        {
            open_orders.insert(
                order_id,
                BrokerOrder {
                    order_ref: format!("stockholm:{order_id}"),
                    contract: Contract::stock("AAPL").build(),
                    price,
                    side,
                    filled_quantity: 1.0,
                    remaining_quantity: 2.0,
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
}
