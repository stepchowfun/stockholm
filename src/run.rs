use crate::{
    SMART_EXCHANGE, connection,
    daily_screen::{self, DailyScreen},
    market_hours::parse_ibkr_time,
    screen::{self, Mover},
    trading::{self, ORDER_REF_PREFIX},
    web,
};
use clap::Args as ClapArgs;
use ibapi::{
    Client,
    accounts::{AccountSummaryResult, AccountSummaryTags, PositionUpdate},
    contracts::Contract,
    market_data::realtime::Quote,
    notices::{CancelReply, Notice},
    orders::{
        Action, ExecutionData, ExecutionFilter, ExecutionSide, Executions, OrderData, OrderStatus,
        OrderStatusKind, OrderUpdate, Orders,
    },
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
use tokio::sync::{RwLock, watch};
use tokio_util::task::AbortOnDropHandle;

// These constants configure timing and the status page.
const RUN_DELAY: tokio::time::Duration = tokio::time::Duration::from_secs(1);
const DEFAULT_WEB_ADDRESS: &str = "127.0.0.1:8000";
const QUOTE_RETRY_DELAY: SignedDuration = SignedDuration::from_secs(10);

// These arguments configure the trading bot.
#[derive(ClapArgs)]
pub struct Args {
    /// Log orders, price changes, and cancellations instead of sending them.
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
    daily_screen: Option<AbortOnDropHandle<()>>,

    // The background task streaming each contract's quotes, keyed by contract ID, which ends with
    // why it ended
    quote_streams: HashMap<i32, AbortOnDropHandle<String>>,

    // When each contract's quote stream last ended unexpectedly, keyed by contract ID, while that
    // was recent enough to delay subscribing again
    quote_stream_failures: BTreeMap<i32, Timestamp>,
}

// This data is shared behind one lock with the streams, the background tasks, and the status page.
// Background tasks refer to it, so it must not own any, or it would never be dropped.
pub struct SharedState {
    // What Interactive Brokers has reported on this connection
    pub broker: BrokerState,

    // This says whether orders, price changes, and cancellations are only logged. It's a setting
    // fixed for the whole run rather than state; it lives here so every function that sends orders
    // can see it.
    pub dry_run: bool,
}

// This state is rebuilt from what Interactive Brokers reports on each connection. Its maps are
// ordered by ID, which the status log and status page rely on to list entries in a stable order.
pub struct BrokerState {
    // Details for open orders, keyed by their connection-specific order identifier
    pub open_orders: BTreeMap<i32, BrokerOrder>,

    // Current positions keyed by contract ID, or `None` until the initial snapshot completes;
    // afterward, contracts absent from the map, or with a quantity of zero after a position
    // closes, hold no position
    pub positions: Option<BTreeMap<i32, Holding>>,

    // The most recently reported account equity including loan value
    pub equity_with_loan_value: Option<f64>,

    // The contracts whose quotes are streamed, keyed by contract ID
    pub quotes: BTreeMap<i32, QuotedContract>,

    // The latest purchase today of each contract, keyed by contract ID
    pub last_buys: BTreeMap<i32, Buy>,

    // When each contract's order last ended without being filled or canceled by the bot, such as
    // when IBKR refused it, keyed by contract ID
    pub refusals: BTreeMap<i32, Timestamp>,

    // When an order or a position last changed, or the bot last sent an order or a change to one,
    // if that has happened on this connection
    pub last_change: Option<Timestamp>,
}

// These details, reported by Interactive Brokers, describe one open Stockholm order.
pub struct BrokerOrder {
    // The stable Stockholm-generated reference attached to the order
    pub order_ref: String,

    // The contract associated with this order
    pub contract: Contract,

    // The permanent order identifier, once Interactive Brokers has assigned one
    pub perm_id: Option<i64>,

    // The order's limit price
    pub price: f64,

    // Whether the order buys or sells
    pub side: Side,

    // The quantity filled so far
    pub filled_quantity: f64,

    // The quantity still awaiting execution
    pub remaining_quantity: f64,

    // When the bot set the limit price, or when it learned about the order if that was before this
    // connection
    pub priced_at: Timestamp,

    // Whether the bot has asked to cancel the order
    pub canceling: bool,
}

// This purchase filled all or part of a buy.
pub struct Buy {
    // The price paid, without commission
    pub price: f64,

    // When it happened
    pub at: Timestamp,
}

// This direction distinguishes buy orders from sell orders.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

// Name a contract by its local symbol, which tells options apart, or by its symbol without one.
pub fn contract_name(contract: &Contract) -> &str {
    if contract.local_symbol.is_empty() {
        contract.symbol.as_str()
    } else {
        &contract.local_symbol
    }
}

// This holding is the account's position in one contract.
pub struct Holding {
    // The contract held
    pub contract: Contract,

    // The quantity held: shares, or contracts for options, and negative for a short position
    pub quantity: f64,
}

// This contract's quotes are streamed, and its market data is kept up to date.
pub struct QuotedContract {
    // The contract quoted
    pub contract: Contract,

    // The latest market data, empty until the first update arrives
    pub quote: Quote,

    // When the latest update arrived, if one has
    pub updated_at: Option<Timestamp>,
}

// Run the trading bot, reconnecting to IB Gateway whenever the connection ends.
pub async fn run(ib_address: &str, ib_client_id: i32, args: &Args) -> Result<(), Box<dyn Error>> {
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
        info!("Dry run: orders, price changes, and cancellations will be logged but not sent.");
    }

    // Trade on every connection to Interactive Brokers for the life of the process.
    connection::run(
        ib_address,
        ib_client_id,
        &args.connection,
        connection_history,
        async |client| run_with_connection(client, args, &shared_state_sender, &daily_screen).await,
    )
    .await
}

// Run the control and streaming futures together on one connection.
async fn run_with_connection(
    client: &Arc<Client>,
    args: &Args,
    shared_state_sender: &watch::Sender<Weak<RwLock<SharedState>>>,
    daily_screen: &watch::Sender<DailyScreen>,
) -> Result<(), Box<dyn Error>> {
    // Start with empty state for what the broker will report. The status page can read it until
    // it's dropped when this connection ends.
    let shared_state = Arc::new(RwLock::new(SharedState {
        broker: initial_broker_state(),
        dry_run: args.dry_run,
    }));
    shared_state_sender.send_replace(Arc::downgrade(&shared_state));

    // Start without any background tasks, which the control steps add.
    let mut connection_state = ConnectionState {
        shared: shared_state.clone(),
        daily_screen: None,
        quote_streams: HashMap::new(),
        quote_stream_failures: BTreeMap::new(),
    };

    // Subscribe before reconciling the initial snapshots so intervening order updates are buffered.
    let order_updates = client.order_update_stream().await?;
    fetch_orders(client, &shared_state).await?;
    fetch_buys(client, &shared_state).await?;

    // Keep every operating loop alive until any one of them requires a reconnect. The daily screen
    // uses the screen command's defaults.
    let screen_args = screen::Args::default();
    tokio::try_join!(
        // Run control steps until one fails.
        async {
            loop {
                if let Err(error) =
                    run_control_step(client, &screen_args, daily_screen, &mut connection_state)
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

// Construct empty broker state before any reports arrive.
pub fn initial_broker_state() -> BrokerState {
    BrokerState {
        open_orders: BTreeMap::new(),
        positions: None,
        equity_with_loan_value: None,
        quotes: BTreeMap::new(),
        last_buys: BTreeMap::new(),
        refusals: BTreeMap::new(),
        last_change: None,
    }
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
                    update_open_order(shared_state, &data).await?;
                    debug!("Stockholm open order: {data:?}");
                }
            }
            Orders::OrderStatus(status) => {
                update_order_status(shared_state, &status).await;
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

// Collect today's purchases, so the bot knows when it bought what it holds even after a restart.
async fn fetch_buys(
    client: &Client,
    shared_state: &RwLock<SharedState>,
) -> Result<(), Box<dyn Error>> {
    debug!("Requesting today's executions…");
    let mut executions = client.executions(ExecutionFilter::default()).await?;
    while let Some(item) = executions.next().await {
        if let Some(Executions::ExecutionData(data)) = data_or_resync(item?, "executions")? {
            record_buy(&mut shared_state.write().await.broker, &data);
        }
    }

    Ok(())
}

// Remember an execution if it's the latest purchase of its contract.
fn record_buy(broker_state: &mut BrokerState, data: &ExecutionData) {
    // Skip sales.
    let execution = &data.execution;
    if execution.side != ExecutionSide::Bought {
        return;
    }

    // If the time is in an unknown format, call it a new purchase, since most executions arrive as
    // they happen.
    let at = parse_ibkr_time(&execution.time).unwrap_or_else(|| {
        warn!("Unable to parse the execution time {:?}.", execution.time);
        Timestamp::now()
    });

    // Keep the latest purchase, since executions can arrive out of order.
    let contract_id = data.contract.contract_id;
    if broker_state
        .last_buys
        .get(&contract_id)
        .is_none_or(|last_buy| last_buy.at <= at)
    {
        broker_state.last_buys.insert(
            contract_id,
            Buy {
                price: execution.price,
                at,
            },
        );
    }
}

// Run one control-loop step: log the bot's status, stream quotes for every contract the bot trades,
// start the daily screen if it's due, and trade.
async fn run_control_step(
    client: &Arc<Client>,
    screen_args: &screen::Args,
    daily_screen: &watch::Sender<DailyScreen>,
    connection_state: &mut ConnectionState,
) -> Result<(), Box<dyn Error>> {
    // Log the account and open orders.
    {
        let shared_state = connection_state.shared.read().await;
        let broker_state = &shared_state.broker;
        info!(
            "Equity: {}; open orders: {}",
            broker_state
                .equity_with_loan_value
                .map_or_else(|| "unavailable".to_string(), |equity| equity.to_string()),
            format_open_orders(&broker_state.open_orders),
        );
    }

    // Keep a quote stream for every contract the bot trades.
    let picks = trading::picks(&daily_screen.borrow(), Timestamp::now()).to_vec();
    reconcile_quote_streams(client, connection_state, &picks).await?;

    // If the daily screen has finished, make room for the next one and log what the bot will trade.
    // The task handles its own errors, so awaiting it returns immediately and only fails if the
    // task panicked, which fails the step.
    if let Some(task) = connection_state
        .daily_screen
        .take_if(|task| task.is_finished())
    {
        task.await?;
        trading::log_picks(
            &connection_state.shared.read().await.broker,
            &daily_screen.borrow(),
            Timestamp::now(),
        );
    }

    // Start the daily screen in the background if it's due and one isn't already in progress, so a
    // slow screen never holds up a step.
    if connection_state.daily_screen.is_none() && daily_screen.borrow().due(Timestamp::now()) {
        let (client, screen_args, daily_screen) =
            (client.clone(), screen_args.clone(), daily_screen.clone());
        connection_state.daily_screen = Some(AbortOnDropHandle::new(tokio::spawn(async move {
            daily_screen::attempt(&client, &screen_args, &daily_screen).await;
        })));
    }

    trading::trade(client, &connection_state.shared, daily_screen).await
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

// Start and stop quote streams so there's one for every contract picked, held, or with an open
// order, after collecting the streams that ended. A stream that ended unexpectedly starts again
// after a delay, if it's still needed.
async fn reconcile_quote_streams(
    client: &Arc<Client>,
    connection_state: &mut ConnectionState,
    picks: &[Mover],
) -> Result<(), Box<dyn Error>> {
    // Collect the streams that ended, recording when they failed. A panic fails the step.
    let now = Timestamp::now();
    let ended = connection_state
        .quote_streams
        .extract_if(|_, task| task.is_finished())
        .collect::<Vec<_>>();
    for (contract_id, task) in ended {
        let reason = task.await?;
        connection_state
            .quote_stream_failures
            .insert(contract_id, now);
        warn!(
            "The quote stream for contract {contract_id} ended. Retrying in {} seconds if it's \
             still needed. Details: {reason}",
            QUOTE_RETRY_DELAY.as_secs(),
        );
    }

    // Forget failures old enough to retry.
    connection_state
        .quote_stream_failures
        .retain(|_, failed_at| now < *failed_at + QUOTE_RETRY_DELAY);

    // Under one lock, decide which streams to start and stop, stop the ones no longer needed, and
    // update the quotes to match. Each new stream gets an empty quote for it to fill in.
    let to_start = {
        let mut shared_state = connection_state.shared.write().await;
        let broker_state = &mut shared_state.broker;
        let (to_start, to_stop) = plan_quote_streams(
            &quote_contracts(
                picks,
                broker_state.positions.as_ref(),
                &broker_state.open_orders,
            ),
            &connection_state.quote_streams.keys().copied().collect(),
            &connection_state.quote_stream_failures,
        );
        for contract_id in to_stop {
            connection_state.quote_streams.remove(&contract_id);
            debug!("Stopped the quote stream for contract {contract_id}.");
        }
        broker_state
            .quotes
            .retain(|contract_id, _| connection_state.quote_streams.contains_key(contract_id));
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
        to_start
    };

    // Start the streams newly needed.
    for contract in to_start {
        let contract_id = contract.contract_id;
        let (client, shared_state) = (client.clone(), connection_state.shared.clone());
        connection_state.quote_streams.insert(
            contract_id,
            AbortOnDropHandle::new(tokio::spawn(async move {
                match stream_quotes(&client, &contract, &shared_state).await {
                    Ok(()) => "The stream ended.".to_string(),
                    Err(error) => error.to_string(),
                }
            })),
        );
    }

    Ok(())
}

// List the contracts that need quotes, keyed by contract ID: every option picked, every contract
// with a nonzero position, once the initial snapshot completes, and every contract with an open
// order, routed through the smart router.
fn quote_contracts(
    picks: &[Mover],
    positions: Option<&BTreeMap<i32, Holding>>,
    open_orders: &BTreeMap<i32, BrokerOrder>,
) -> BTreeMap<i32, Contract> {
    positions
        .into_iter()
        .flatten()
        .filter(|(_, holding)| holding.quantity.abs() > 0.0_f64)
        .map(|(_, holding)| &holding.contract)
        .chain(open_orders.values().map(|order| &order.contract))
        .chain(picks.iter().map(|mover| &mover.option.contract))
        .map(|contract| (contract.contract_id, smart_routed(contract)))
        .collect()
}

// Route a contract through the smart router, as quotes and orders need.
pub fn smart_routed(contract: &Contract) -> Contract {
    Contract {
        exchange: SMART_EXCHANGE.into(),
        ..contract.clone()
    }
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

// Update the equity from its account-summary field.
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

    // Ignore unrelated fields and retain the equity.
    if tag == AccountSummaryTags::EQUITY_WITH_LOAN_VALUE {
        shared_state.write().await.broker.equity_with_loan_value = Some(value);
    }

    Ok(())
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
            && forget_missing_order(shared_state, order_id, notice).await
        {
            warn!("Stopped tracking order {order_id}, which IBKR doesn't have: {notice}");
        }

        // Skip notices and resynchronize after lost updates.
        let Some(update) = data_or_resync(item?, "order updates")? else {
            continue;
        };

        // Keep the details of the bot's orders up to date.
        match &update {
            OrderUpdate::OpenOrder(data) if data.order.order_ref.starts_with(ORDER_REF_PREFIX) => {
                update_open_order(shared_state, data).await?;
            }
            OrderUpdate::OrderStatus(status) => {
                update_order_status(shared_state, status).await;
            }
            OrderUpdate::ExecutionData(data) => {
                let broker_state = &mut shared_state.write().await.broker;
                record_buy(broker_state, data);
                broker_state.last_change = Some(Timestamp::now());
            }
            OrderUpdate::OpenOrder(_)
            | OrderUpdate::OrderBound(_)
            | OrderUpdate::CommissionAndFeesReport(_) => {}
        }

        debug!("Order update: {update:?}");
    }

    Err(ibapi::Error::UnexpectedEndOfStream.into())
}

// Stop tracking an order when a notice shows IBKR doesn't have it, and report whether it stopped.
async fn forget_missing_order(
    shared_state: &RwLock<SharedState>,
    order_id: i32,
    notice: &Notice,
) -> bool {
    // Consider only orders tracked on this connection, noting whether IBKR has acknowledged them.
    let broker_state = &mut shared_state.write().await.broker;
    let Some(acknowledged) = broker_state
        .open_orders
        .get(&order_id)
        .map(|order| order.perm_id.is_some())
    else {
        return false;
    };
    if !order_missing_at_ibkr(notice, acknowledged) {
        return false;
    }

    // Stop tracking it.
    if let Some(order) = remove_open_order(broker_state, order_id, None) {
        record_refusal(broker_state, &order);
    }
    true
}

// Decide whether an order notice means IBKR doesn't have the order: a cancellation found no such
// order, or an error arrived before IBKR acknowledged the order, which means IBKR refused it.
fn order_missing_at_ibkr(notice: &Notice, acknowledged: bool) -> bool {
    notice.cancel_reply() == Some(CancelReply::NotFound)
        || (!acknowledged && notice.is_error() && !notice.is_order_change_rejection())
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

    // Keep what only the bot knows about the order, if it's already tracked.
    let broker_state = &mut shared_state.write().await.broker;
    let (priced_at, canceling) = broker_state
        .open_orders
        .get(&data.order.order_id)
        .map_or_else(
            || (Timestamp::now(), false),
            |order| (order.priced_at, order.canceling),
        );

    // Validate the details before recording them.
    let broker_order = BrokerOrder {
        order_ref: data.order.order_ref.clone(),
        contract: data.contract.clone(),
        perm_id: (data.order.perm_id != 0).then_some(data.order.perm_id),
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
        priced_at,
        canceling,
    };

    // Record the details.
    broker_state
        .open_orders
        .insert(data.order.order_id, broker_order);
    broker_state.last_change = Some(Timestamp::now());

    Ok(())
}

// Apply an order's status, forgetting the order once it's over.
async fn update_order_status(shared_state: &RwLock<SharedState>, status: &OrderStatus) {
    let broker_state = &mut shared_state.write().await.broker;
    if status.status.is_terminal() {
        let order = remove_open_order(
            broker_state,
            status.order_id,
            (status.perm_id != 0).then_some(status.perm_id),
        );
        if let Some(order) = order
            && status.status != OrderStatusKind::Filled
        {
            record_refusal(broker_state, &order);
        }
    } else if let Some(order) = broker_state.open_orders.get_mut(&status.order_id) {
        order.filled_quantity = status.filled;
        order.remaining_quantity = status.remaining;
    }
    broker_state.last_change = Some(Timestamp::now());
}

// Stop tracking an order, returning it if it was tracked. It's found by the connection's order ID,
// or by its permanent ID if the connection's ID doesn't match.
pub fn remove_open_order(
    broker_state: &mut BrokerState,
    order_id: i32,
    perm_id: Option<i64>,
) -> Option<BrokerOrder> {
    broker_state.open_orders.remove(&order_id).or_else(|| {
        let order_id = broker_state
            .open_orders
            .iter()
            .find(|(_, order)| perm_id.is_some() && order.perm_id == perm_id)
            .map(|(&order_id, _)| order_id)?;
        broker_state.open_orders.remove(&order_id)
    })
}

// Note when an order ended without being filled, unless the bot asked to cancel it, so the bot
// waits before it tries again.
fn record_refusal(broker_state: &mut BrokerState, order: &BrokerOrder) {
    if !order.canceling {
        broker_state
            .refusals
            .insert(order.contract.contract_id, Timestamp::now());
    }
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
        shared_state.broker.last_change = Some(Timestamp::now());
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

#[cfg(test)]
mod tests {
    use super::{
        Args, BrokerOrder, Holding, SharedState, Side, data_or_resync, format_open_orders,
        initial_broker_state, order_missing_at_ibkr, plan_quote_streams, quote_contracts,
        record_buy, record_refusal, remove_open_order, update_account_metric,
    };
    use crate::{options::tests::quoted_put, screen::Mover};
    use clap::Parser;
    use ibapi::{
        accounts::AccountSummaryTags,
        contracts::Contract,
        market_data::realtime::Quote,
        notices::Notice,
        orders::{Execution, ExecutionData, ExecutionSide},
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
                    perm_id: None,
                    price,
                    side,
                    filled_quantity: 1.0,
                    remaining_quantity: 2.0,
                    priced_at: Timestamp::UNIX_EPOCH,
                    canceling: false,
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

    #[test]
    fn quote_every_contract_picked_held_or_ordered() {
        // Model contracts that aren't routed anywhere yet, and an open order for one of them.
        let contract = |symbol: &str, contract_id| Contract {
            contract_id,
            symbol: symbol.into(),
            exchange: "".into(),
            ..Contract::default()
        };
        let open_orders = BTreeMap::from([(
            1_i32,
            BrokerOrder {
                order_ref: "stockholm:1".to_string(),
                contract: contract("NVDA", 104_i32),
                perm_id: None,
                price: 1.0,
                side: Side::Buy,
                filled_quantity: 0.0,
                remaining_quantity: 1.0,
                priced_at: Timestamp::UNIX_EPOCH,
                canceling: false,
            },
        )]);

        // Quote only the order's contract before the initial snapshot of positions completes.
        assert_eq!(
            quote_contracts(&[], None, &open_orders)
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![104_i32],
        );

        // Quote long and short positions, but not closed ones, the order's contract, and the option
        // picked, through the smart router.
        let holding = |symbol: &str, contract_id, quantity| {
            (
                contract_id,
                Holding {
                    contract: contract(symbol, contract_id),
                    quantity,
                },
            )
        };
        let positions = BTreeMap::from([
            holding("AAPL", 101_i32, 10.0_f64),
            holding("VGT", 102_i32, 0.0_f64),
            holding("MSFT", 103_i32, -2.0_f64),
        ]);
        let mut option = quoted_put("TSLA", 1.9_f64, 2.1_f64);
        option.contract.contract_id = 105_i32;
        let picks = [Mover {
            contract: contract("TSLA", 106_i32),
            quote: Quote::default(),
            option,
        }];
        let contracts = quote_contracts(&picks, Some(&positions), &open_orders);
        assert_eq!(
            contracts.keys().copied().collect::<Vec<_>>(),
            vec![101_i32, 103_i32, 104_i32, 105_i32],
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

    #[tokio::test]
    async fn retain_only_valid_equity() {
        // Confirm only a finite numeric equity updates the broker state.
        let shared_state = RwLock::new(SharedState {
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
        update_account_metric(
            &shared_state,
            AccountSummaryTags::EQUITY_WITH_LOAN_VALUE,
            "NaN",
        )
        .await
        .unwrap();
        update_account_metric(&shared_state, AccountSummaryTags::NET_LIQUIDATION, "9999")
            .await
            .unwrap();

        let shared_state = shared_state.read().await;
        assert_eq!(shared_state.broker.equity_with_loan_value, Some(1234.5_f64));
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
        let rejection = notice(
            110_i32,
            "The price does not conform to the minimum price variation for this contract.",
        );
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
        // Track two orders, one with a permanent ID.
        let mut broker_state = initial_broker_state();
        for (order_id, perm_id) in [(1_i32, None), (2_i32, Some(7_i64))] {
            broker_state.open_orders.insert(
                order_id,
                BrokerOrder {
                    order_ref: format!("stockholm:{order_id}"),
                    contract: Contract::stock("AAPL").build(),
                    perm_id,
                    price: 10.0,
                    side: Side::Buy,
                    filled_quantity: 0.0,
                    remaining_quantity: 2.0,
                    priced_at: Timestamp::UNIX_EPOCH,
                    canceling: false,
                },
            );
        }

        // Remove an order by its ID, another by its permanent ID when the ID doesn't match, and
        // nothing for unknown IDs.
        assert!(remove_open_order(&mut broker_state, 3_i32, None).is_none());
        assert!(remove_open_order(&mut broker_state, 3_i32, Some(8_i64)).is_none());
        assert!(remove_open_order(&mut broker_state, 1_i32, None).is_some());
        assert!(remove_open_order(&mut broker_state, 3_i32, Some(7_i64)).is_some());
        assert!(broker_state.open_orders.is_empty());
    }

    #[test]
    fn remember_refused_orders_but_not_canceled_ones() {
        // End an order the bot was canceling and then one it wasn't.
        let mut broker_state = initial_broker_state();
        let order = |contract_id, canceling| BrokerOrder {
            order_ref: "stockholm:1".to_string(),
            contract: Contract {
                contract_id,
                ..Contract::default()
            },
            perm_id: None,
            price: 10.0,
            side: Side::Buy,
            filled_quantity: 0.0,
            remaining_quantity: 2.0,
            priced_at: Timestamp::UNIX_EPOCH,
            canceling,
        };
        record_refusal(&mut broker_state, &order(101_i32, true));
        record_refusal(&mut broker_state, &order(102_i32, false));

        assert_eq!(
            broker_state.refusals.keys().copied().collect::<Vec<_>>(),
            vec![102_i32],
        );
    }

    #[test]
    fn remember_the_latest_purchase() {
        // Report two purchases out of order and then a sale.
        let mut broker_state = initial_broker_state();
        let execution = |side, price, time: &str| ExecutionData {
            contract: Contract {
                contract_id: 101_i32,
                ..Contract::default()
            },
            execution: Execution {
                side,
                price,
                time: time.to_string(),
                ..Execution::default()
            },
            ..ExecutionData::default()
        };
        for (side, price, time) in [
            (
                ExecutionSide::Bought,
                2.1_f64,
                "20261221 10:45:00 US/Eastern",
            ),
            (
                ExecutionSide::Bought,
                2.0_f64,
                "20261221 10:40:00 US/Eastern",
            ),
            (ExecutionSide::Sold, 2.2_f64, "20261221 10:50:00 US/Eastern"),
        ] {
            record_buy(&mut broker_state, &execution(side, price, time));
        }

        // Confirm the later purchase is kept.
        let last_buy = &broker_state.last_buys[&101_i32];
        assert!((last_buy.price - 2.1_f64).abs() < f64::EPSILON);
        assert_eq!(
            last_buy.at,
            "2026-12-21T15:45:00Z".parse::<Timestamp>().unwrap(),
        );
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
}
