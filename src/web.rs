use crate::{
    TIMESTAMP_FORMAT,
    daily_screen::{AssessedMover, DailyScreen},
    run::SharedState,
    screen::SkippedMover,
};
use axum::{Router, extract::State, response::Html, routing::get};
use ibapi::contracts::Contract;
use jiff::{SignedDuration, Timestamp, ZonedDateTime};
use log::{error, info};
use std::{
    fmt::Write,
    io,
    sync::{Arc, Weak},
};
use tokio::{
    net::TcpListener,
    sync::{RwLock, watch},
    time::Duration,
};

// This delay separates attempts to bind the status page address.
const BIND_RETRY_DELAY: Duration = Duration::from_secs(5);

// This stylesheet is inlined into the status page so it needs nothing else to load. It follows the
// browser's light or dark preference.
const STYLE: &str = "\
      :root {
        color-scheme: light dark;
        --muted: #59636e;
        --border: #d1d9e0;
        --stripe: #f6f8fa;
      }
      @media (prefers-color-scheme: dark) {
        :root {
          --muted: #9198a1;
          --border: #3d444d;
          --stripe: #151b23;
        }
      }
      body {
        margin: 2rem auto;
        padding: 0 1rem;
        max-width: 64rem;
        font: 15px/1.5 system-ui, -apple-system, \"Segoe UI\", sans-serif;
      }
      h1 {
        margin: 0 0 1rem;
        font-size: 1.5rem;
      }
      h2 {
        margin: 2rem 0 0.5rem;
        font-size: 1.1rem;
      }
      h3 {
        margin: 1.5rem 0 0.5rem;
        font-size: 1rem;
      }
      details {
        margin: 0.5rem 0;
      }
      details p {
        margin: 0.5rem 0;
        color: inherit;
      }
      dl {
        display: grid;
        grid-template-columns: max-content 1fr;
        gap: 0.25rem 1.5rem;
        margin: 0;
      }
      dt,
      th,
      p {
        color: var(--muted);
      }
      dd,
      p {
        margin: 0;
      }
      table {
        border-collapse: collapse;
        font-variant-numeric: tabular-nums;
      }
      th,
      td {
        padding: 0.3rem 1rem 0.3rem 0;
        border-bottom: 1px solid var(--border);
        text-align: left;
        font-weight: normal;
      }
      th {
        font-size: 0.85rem;
      }
      tbody tr:nth-child(even) {
        background: var(--stripe);
      }
";

// This script is inlined into the status page to show times in the browser's time zone. Hovering
// over a time shows it in the server's time zone, as it appears in the logs.
const SCRIPT: &str = "\
      for (const element of document.querySelectorAll(\"time\")) {
        element.title = element.textContent;
        element.textContent = new Date(element.dateTime).toLocaleString(undefined, {
          dateStyle: \"medium\",
          timeStyle: \"long\",
        });
      }
";

// This is what the status page can see of the bot's past and present connections to Interactive
// Brokers.
#[derive(Clone, Default)]
pub struct ConnectionHistory {
    // When the most recent connection was made, if any has been
    pub connected_at: Option<ZonedDateTime>,

    // When the most recent connection ended, if any has
    pub disconnected_at: Option<ZonedDateTime>,

    // The most recent error that ended a connection or prevented one, if any
    pub last_error: Option<Failure>,

    // The most recent attempt to restart IB Gateway, if any
    pub last_gateway_restart: Option<GatewayRestart>,
}

// This error ended a connection, prevented one, or made a daily screen fail.
#[derive(Clone)]
pub struct Failure {
    // When the error happened
    pub at: ZonedDateTime,

    // What went wrong
    pub reason: String,
}

// This attempt to restart IB Gateway happened after the bot went too long without a connection.
#[derive(Clone)]
pub struct GatewayRestart {
    // When the restart command finished
    pub at: ZonedDateTime,

    // What went wrong, or `None` if the command succeeded
    pub error: Option<String>,
}

// This information is shared by every status page request.
struct Status {
    // When the process started
    started_at: ZonedDateTime,

    // Whether orders and cancellations are only logged rather than sent
    dry_run: bool,

    // This weak reference to the current connection's state stops being readable as soon as its
    // connection ends.
    shared_state: watch::Receiver<Weak<RwLock<SharedState>>>,

    // What happened to the bot's connections and attempts to make them
    history: watch::Receiver<ConnectionHistory>,

    // The results of the daily screens, which outlive any one connection
    daily_screen: watch::Receiver<DailyScreen>,
}

// Serve the status page, retrying instead of failing so trading is unaffected and the page comes up
// once the address can be bound, e.g., after a network interface appears at boot.
pub async fn serve(
    address: String,
    started_at: ZonedDateTime,
    dry_run: bool,
    shared_state: watch::Receiver<Weak<RwLock<SharedState>>>,
    history: watch::Receiver<ConnectionHistory>,
    daily_screen: watch::Receiver<DailyScreen>,
) {
    let status = Arc::new(Status {
        started_at,
        dry_run,
        shared_state,
        history,
        daily_screen,
    });

    // Bind and serve in a loop, logging every failure so a missing status page is obvious in the
    // logs.
    loop {
        match TcpListener::bind(address.as_str()).await {
            Ok(listener) => {
                info!("Serving the status page at http://{address}.");
                if let Err(error) = serve_on(listener, status.clone()).await {
                    error!("The status page at {address} stopped. Details: {error}");
                }
            }
            Err(error) => error!(
                "Unable to serve the status page at {address}. Retrying in {} seconds. Details: \
                 {error}",
                BIND_RETRY_DELAY.as_secs(),
            ),
        }
        tokio::time::sleep(BIND_RETRY_DELAY).await;
    }
}

// Serve the status page on a bound listener.
async fn serve_on(listener: TcpListener, status: Arc<Status>) -> io::Result<()> {
    let router = Router::new()
        .route("/", get(status_page))
        .with_state(status);
    axum::serve(listener, router).await
}

// Respond with the status page, reporting on the connection as of this request.
async fn status_page(State(status): State<Arc<Status>>) -> Html<String> {
    // Copy what's needed out of the channels, releasing them before waiting for the state.
    let shared_state = status.shared_state.borrow().upgrade();
    let history = status.history.borrow().clone();
    let daily_screen = status.daily_screen.borrow().clone();

    // Render the page, reading the current connection's state if it's still alive.
    let shared_state = match &shared_state {
        Some(shared_state) => Some(shared_state.read().await),
        None => None,
    };
    Html(render(
        &status.started_at,
        status.dry_run,
        shared_state.as_deref(),
        &history,
        &daily_screen,
        &ZonedDateTime::now(),
    ))
}

// Build the HTML for the status page, given the current connection's state, if there is one, and
// the daily screens, which are shown whether or not there's a connection.
fn render(
    started_at: &ZonedDateTime,
    dry_run: bool,
    shared_state: Option<&SharedState>,
    history: &ConnectionHistory,
    daily_screen: &DailyScreen,
    now: &ZonedDateTime,
) -> String {
    let details = shared_state.map_or_else(String::new, |shared_state| {
        render_connection_details(shared_state, now)
    });
    let daily_screen = render_daily_screen(daily_screen, now);
    format!(
        "\
<!DOCTYPE html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
    <title>Stockholm</title>
    <style>
{STYLE}    </style>
  </head>
  <body>
    <h1>Stockholm</h1>
    <dl>
      <dt>Version</dt>
      <dd>{}</dd>
      <dt>Mode</dt>
      <dd>{}</dd>
      <dt>Started</dt>
      <dd>{}</dd>
{}    </dl>
{details}{daily_screen}    <script>
{SCRIPT}    </script>
  </body>
</html>
",
        env!("CARGO_PKG_VERSION"),
        if dry_run {
            "Dry run: orders and cancellations are only logged"
        } else {
            "Live"
        },
        format_past_time(started_at, now),
        render_summary(shared_state.is_some(), history, now),
    )
}

// Build the summary entries about the connection: whether there is one, when the last one ended,
// the last error, and the last gateway restart.
fn render_summary(connected: bool, history: &ConnectionHistory, now: &ZonedDateTime) -> String {
    // Writing to a `String` can't fail, so the results of `write!` are ignored below.
    let mut html = String::new();

    // Say since when the bot has been connected, and when the previous connection ended, if there
    // was one. Without a connection, say since when it has not been connected.
    if connected {
        if let Some(connected_at) = &history.connected_at {
            let _ = write!(
                html,
                "      <dt>Connected since</dt>\n      <dd>{}</dd>\n",
                format_past_time(connected_at, now),
            );
        }
        if let Some(disconnected_at) = &history.disconnected_at {
            let _ = write!(
                html,
                "      <dt>Previous connection ended</dt>\n      <dd>{}</dd>\n",
                format_past_time(disconnected_at, now),
            );
        }
    } else {
        let _ = write!(
            html,
            "      <dt>Connection</dt>\n      <dd>{}</dd>\n",
            history.disconnected_at.as_ref().map_or_else(
                || "Not connected yet".to_string(),
                |since| format!("Not connected since {}", format_past_time(since, now)),
            ),
        );
    }

    // Say what went wrong most recently, escaping the error's text.
    if let Some(failure) = &history.last_error {
        let _ = write!(
            html,
            "      <dt>Last error</dt>\n      <dd>{}: {}</dd>\n",
            format_past_time(&failure.at, now),
            escape(&failure.reason),
        );
    }

    // Say when the gateway was last restarted and whether that worked, escaping any error's text.
    if let Some(restart) = &history.last_gateway_restart {
        let _ = write!(
            html,
            "      <dt>Last gateway restart</dt>\n      <dd>{}: {}</dd>\n",
            format_past_time(&restart.at, now),
            restart.error.as_ref().map_or_else(
                || "Succeeded".to_string(),
                |error| format!("Failed: {}", escape(error)),
            ),
        );
    }
    html
}

// Build the HTML for the details of the current connection. Its maps are ordered by ID, so each
// table lists its rows by contract ID or order ID.
#[allow(
    clippy::too_many_lines,
    reason = "The tables are built side by side so the page's sections read in order."
)]
fn render_connection_details(shared_state: &SharedState, now: &ZonedDateTime) -> String {
    // List the positions, which are unknown until the initial snapshot completes. Text that comes
    // from outside the program, such as symbols, is escaped in every table.
    let broker_state = &shared_state.broker;
    let positions = match &broker_state.positions {
        Some(positions) => render_table(
            &["Symbol", "Quantity"],
            positions
                .values()
                .map(|holding| {
                    vec![
                        escape(contract_name(&holding.contract)),
                        holding.quantity.to_string(),
                    ]
                })
                .collect(),
        ),
        None => "<p>Unknown until the initial snapshot completes.</p>".to_string(),
    };

    // List each streamed contract's quote, with the spread when both sides are known and when the
    // latest update arrived.
    let quotes = render_table(
        &["Symbol", "Bid", "Ask", "Spread", "Last", "Updated"],
        broker_state
            .quotes
            .values()
            .map(|quoted| {
                let quote = &quoted.quote;
                vec![
                    escape(contract_name(&quoted.contract)),
                    format_price(quote.bid),
                    format_price(quote.ask),
                    match (quote.bid, quote.ask) {
                        (Some(bid), Some(ask)) => format!("{:.2}", ask - bid),
                        _ => String::new(),
                    },
                    format_price(quote.last),
                    quoted.updated_at.map_or_else(
                        || "Never".to_string(),
                        |updated_at| format_past_timestamp(updated_at, now),
                    ),
                ]
            })
            .collect(),
    );

    // List the open orders, with permanent IDs and times from the persistent state.
    let orders = render_table(
        &[
            "Order ID",
            "Permanent ID",
            "Side",
            "Symbol",
            "Limit price",
            "Filled",
            "Remaining",
            "Created",
            "Last cancellation attempt",
            "Reference",
        ],
        broker_state
            .open_orders
            .iter()
            .map(|(order_id, order)| {
                let persistent_order = shared_state
                    .persistent
                    .open_orders
                    .iter()
                    .find(|persistent_order| persistent_order.order_ref == order.order_ref);
                vec![
                    order_id.to_string(),
                    persistent_order
                        .and_then(|persistent_order| persistent_order.perm_id)
                        .map_or_else(|| "Not assigned".to_string(), |perm_id| perm_id.to_string()),
                    order.side.to_string(),
                    escape(contract_name(&order.contract)),
                    format!("{:.2}", order.price),
                    order.filled_quantity.to_string(),
                    order.remaining_quantity.to_string(),
                    persistent_order.map_or_else(
                        || "Unknown".to_string(),
                        |persistent_order| format_past_timestamp(persistent_order.created_at, now),
                    ),
                    persistent_order
                        .and_then(|persistent_order| persistent_order.last_cancelled_at)
                        .map_or_else(
                            || "Never".to_string(),
                            |cancelled_at| format_past_timestamp(cancelled_at, now),
                        ),
                    escape(&order.order_ref),
                ]
            })
            .collect(),
    );

    format!(
        "    <h2>Account</h2>
    <dl>
      <dt>Equity with loan value</dt>
      <dd>{}</dd>
      <dt>Initial margin requirement</dt>
      <dd>{}</dd>
    </dl>
    <h2>Positions</h2>
    {positions}
    <h2>Quotes</h2>
    {quotes}
    <h2>Open orders</h2>
    {orders}
",
        format_amount(broker_state.equity_with_loan_value),
        format_amount(broker_state.init_margin_req),
    )
}

// Name a contract by its local symbol, which tells options apart, or by its symbol without one.
fn contract_name(contract: &Contract) -> &str {
    if contract.local_symbol.is_empty() {
        contract.symbol.as_str()
    } else {
        &contract.local_symbol
    }
}

// Format a quoted price, which is absent while there's no quote for it.
fn format_price(price: Option<f64>) -> String {
    price.map_or_else(|| "None".to_string(), |price| format!("{price:.2}"))
}

// Format an instant in the server's time zone, with how long ago it was.
fn format_past_timestamp(timestamp: Timestamp, now: &ZonedDateTime) -> String {
    format_past_time(&timestamp.to_zoned_datetime(now.time_zone().clone()), now)
}

// Format an account amount, which is absent until Interactive Brokers reports it.
fn format_amount(amount: Option<f64>) -> String {
    amount.map_or_else(
        || "Not reported yet".to_string(),
        |amount| format!("{amount:.2}"),
    )
}

// Build the HTML for the daily screens: when the last one succeeded, since when one has been in
// progress if one is, the last error if there's been one, and the movers the last success found and
// skipped, with each one's assessment. Everything the model wrote is escaped.
fn render_daily_screen(daily_screen: &DailyScreen, now: &ZonedDateTime) -> String {
    // Writing to a `String` can't fail, so the results of `write!` are ignored below.
    let mut html = "    <h2>Daily screen</h2>\n    <dl>\n".to_string();

    // Say when the last screen succeeded.
    let _ = write!(
        html,
        "      <dt>Last success</dt>\n      <dd>{}</dd>\n",
        daily_screen.last_success.as_ref().map_or_else(
            || "None yet".to_string(),
            |result| format_past_time(&result.at, now),
        ),
    );

    // Say since when a screen has been in progress, if one is.
    if let Some(started_at) = &daily_screen.in_progress_since {
        let _ = write!(
            html,
            "      <dt>In progress</dt>\n      <dd>Started {}</dd>\n",
            format_past_time(started_at, now),
        );
    }

    // Say what went wrong most recently, escaping the error's text.
    if let Some(failure) = &daily_screen.last_error {
        let _ = write!(
            html,
            "      <dt>Last error</dt>\n      <dd>{}: {}</dd>\n",
            format_past_time(&failure.at, now),
            escape(&failure.reason),
        );
    }
    html.push_str("    </dl>\n");

    // List the movers the last success found and skipped, then explain each one's assessment, if
    // there are any. Start by saying where the options' quotes came from, if they weren't live.
    if let Some(result) = &daily_screen.last_success {
        if let Some(explanation) = result.quote_source.explanation() {
            let _ = writeln!(html, "    <p>{}</p>", escape(&explanation));
        }
        let _ = write!(
            html,
            "    <h3>Gainers</h3>
    {}
    <h3>Losers</h3>
    {}
    <h3>Skipped</h3>
    {}
    <h3>Assessments</h3>
",
            render_assessed_movers(&result.gainers),
            render_assessed_movers(&result.losers),
            render_skipped_movers(&result.skipped),
        );
        if result.gainers.is_empty() && result.losers.is_empty() {
            html.push_str("    <p>None</p>\n");
        }
        for assessed in result.gainers.iter().chain(&result.losers) {
            html.push_str(&render_assessment(assessed));
        }
    }
    html
}

// Build a table of assessed movers, with their prices, change, the option that bets against the
// move, its spread, and the model's judgment.
fn render_assessed_movers(movers: &[AssessedMover]) -> String {
    render_table(
        &[
            "Symbol",
            "Last",
            "Prev. close",
            "Change",
            "Option",
            "Spread",
            "Verdict",
            "Confidence",
            "Two-day price target",
        ],
        movers
            .iter()
            .map(|assessed| {
                let price = |price: Option<f64>| {
                    price.map_or_else(|| "Unknown".to_string(), |price| format!("{price:.2}"))
                };
                vec![
                    escape(assessed.mover.contract.symbol.as_str()),
                    price(assessed.mover.quote.last),
                    price(assessed.mover.quote.close),
                    assessed
                        .mover
                        .change_percent()
                        .map_or_else(|| "Unknown".to_string(), |change| format!("{change:+.2}%")),
                    escape(&assessed.mover.option.name()),
                    format!("{:.1}%", assessed.mover.option.spread_percent()),
                    assessed.assessment.verdict.to_string(),
                    assessed.assessment.confidence.to_string(),
                    format!("{:.2}", assessed.assessment.price_target),
                ]
            })
            .collect(),
    )
}

// Build a table of the movers skipped, with why.
fn render_skipped_movers(skipped: &[SkippedMover]) -> String {
    render_table(
        &["Symbol", "Reason"],
        skipped
            .iter()
            .map(|skip| vec![escape(skip.symbol.as_str()), escape(&skip.reason)])
            .collect(),
    )
}

// Build the HTML for a table, or say there's nothing to list. The cells must already be safe to
// include in HTML.
fn render_table(headers: &[&str], rows: Vec<Vec<String>>) -> String {
    if rows.is_empty() {
        return "<p>None</p>".to_string();
    }

    // Writing to a `String` can't fail, so the results of `write!` are ignored below.
    let mut html = "<table>\n      <thead>\n        <tr>\n".to_string();
    for header in headers {
        let _ = writeln!(html, "          <th>{header}</th>");
    }
    html.push_str("        </tr>\n      </thead>\n      <tbody>\n");
    for row in rows {
        html.push_str("        <tr>\n");
        for cell in row {
            let _ = writeln!(html, "          <td>{cell}</td>");
        }
        html.push_str("        </tr>\n");
    }
    html.push_str("      </tbody>\n    </table>");
    html
}

// Build a collapsible explanation of one mover's assessment, one paragraph per block of text, with
// its sources. Only web addresses become links, so a source can't run a script.
fn render_assessment(assessed: &AssessedMover) -> String {
    // Writing to a `String` can't fail, so the results of `write!` are ignored below.
    let assessment = &assessed.assessment;
    let mut html = format!(
        "    <details>\n      <summary>{}: {}</summary>\n",
        escape(assessed.mover.contract.symbol.as_str()),
        assessment.verdict,
    );
    for paragraph in assessment
        .explanation
        .split("\n\n")
        .map(str::trim)
        .filter(|paragraph| !paragraph.is_empty())
    {
        let _ = writeln!(html, "      <p>{}</p>", escape(paragraph));
    }

    // List the sources, linking only to web addresses.
    if !assessment.sources.is_empty() {
        html.push_str("      <ul>\n");
        for source in &assessment.sources {
            let source = escape(source);
            if source.starts_with("https://") || source.starts_with("http://") {
                let _ = writeln!(html, "        <li><a href=\"{source}\">{source}</a></li>");
            } else {
                let _ = writeln!(html, "        <li>{source}</li>");
            }
        }
        html.push_str("      </ul>\n");
    }
    html.push_str("    </details>\n");
    html
}

// Build the HTML for a past time along with how long ago it was, to the second. The time is marked
// up with its UTC equivalent for the page's script to convert to the browser's time zone.
fn format_past_time(time: &ZonedDateTime, now: &ZonedDateTime) -> String {
    let elapsed = SignedDuration::from_secs(now.duration_since(time).as_secs());
    format!(
        "<time datetime=\"{}\">{}</time> ({elapsed:#} ago)",
        time.timestamp().strftime("%Y-%m-%dT%H:%M:%SZ"),
        time.strftime(TIMESTAMP_FORMAT),
    )
}

// Escape text for use in HTML.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

#[cfg(test)]
mod tests {
    use super::{
        ConnectionHistory, Failure, GatewayRestart, Status, escape, render, serve, serve_on,
        status_page,
    };
    use crate::{
        assessment::{Assessment, Confidence, Verdict},
        daily_screen::{AssessedMover, DailyScreen, ScreenResult},
        options::{QuoteSource, tests::quoted_put},
        persistent_state,
        run::{BrokerOrder, Holding, QuotedContract, SharedState, Side, initial_broker_state},
        screen::{Mover, SkippedMover},
    };
    use axum::extract::State;
    use ibapi::{contracts::Contract, market_data::realtime::Quote as MarketQuote};
    use jiff::ZonedDateTime;
    use std::{
        collections::BTreeMap,
        io::{self, Read, Write},
        net::{self, SocketAddr, TcpStream},
        sync::{Arc, Weak},
    };
    use tokio::{
        net::TcpListener,
        sync::{RwLock, watch},
        time::Duration,
    };

    // Parse a time with a fixed offset, which needs no time zone database.
    fn time(text: &str) -> ZonedDateTime {
        text.parse().unwrap()
    }

    // Build the HTML expected for a time, given its UTC equivalent and the text shown for it.
    fn time_element(utc: &str, text: &str) -> String {
        format!("<time datetime=\"{utc}\">{text}</time>")
    }

    // Build a connection's state with every detail present: a position and a one-sided quote for
    // a streamed contract, whose symbol needs escaping, and an open order whose text needs
    // escaping.
    fn example_state() -> SharedState {
        let mut contract = Contract::stock("P&Q").build();
        contract.contract_id = 102_i32;
        let order_ref = "stockholm:\"x\"&'y'".to_string();
        let mut shared_state = SharedState {
            persistent: persistent_state::initial(),
            broker: initial_broker_state(),
            dry_run: false,
        };
        shared_state
            .persistent
            .open_orders
            .push(persistent_state::OpenOrder {
                order_ref: order_ref.clone(),
                perm_id: Some(42_i64),
                created_at: "2026-12-12T15:20:00Z".parse().unwrap(),
                last_cancelled_at: None,
            });
        let broker_state = &mut shared_state.broker;
        broker_state.equity_with_loan_value = Some(1_234.5_f64);
        broker_state.init_margin_req = Some(67.891_f64);
        broker_state.positions = Some(BTreeMap::from([(
            102_i32,
            Holding {
                contract: contract.clone(),
                quantity: 12.0,
            },
        )]));
        let mut quote = MarketQuote::default();
        quote.bid = Some(99.5_f64);
        broker_state.quotes = BTreeMap::from([(
            102_i32,
            QuotedContract {
                contract,
                quote,
                updated_at: Some("2026-12-12T15:31:00Z".parse().unwrap()),
            },
        )]);
        broker_state.open_orders = BTreeMap::from([(
            7_i32,
            BrokerOrder {
                order_ref,
                contract: Contract::stock("A<B>").build(),
                price: 123.4,
                side: Side::Buy,
                filled_quantity: 1.0,
                remaining_quantity: 2.0,
            },
        )]);
        shared_state
    }

    // Describe a connection made at 10:00 with no history of disconnects or errors.
    fn connected_history() -> ConnectionHistory {
        ConnectionHistory {
            connected_at: Some(time("2026-12-12T10:00:00-05:00[-05:00]")),
            ..ConnectionHistory::default()
        }
    }

    // Render the page while connected with the given state, starting and rendering at `now`.
    fn render_with_state(shared_state: &SharedState, now: &ZonedDateTime) -> String {
        render(
            now,
            false,
            Some(shared_state),
            &connected_history(),
            &DailyScreen::default(),
            now,
        )
    }

    // Build an assessed mover whose symbol and model-written text need escaping, with one web
    // source and one source that isn't a web address.
    fn example_assessed_mover() -> AssessedMover {
        let mut quote = MarketQuote::default();
        quote.close = Some(100.0_f64);
        quote.last = Some(112.0_f64);
        AssessedMover {
            mover: Mover {
                contract: Contract::stock("A&B").build(),
                quote,
                option: quoted_put("A&B", 1.9_f64, 2.1_f64),
            },
            assessment: Assessment {
                verdict: Verdict::Overreacted,
                confidence: Confidence::Medium,
                explanation: "Earnings <beat>.\n\nGuidance was \"in line\".".to_string(),
                price_target: 105.5_f64,
                sources: vec![
                    "https://a.example/?q=1&r=2".to_string(),
                    "javascript:alert(1)".to_string(),
                ],
            },
        }
    }

    // Build the shared status for a server test, with channels for the state and history.
    fn example_status() -> (
        Arc<Status>,
        watch::Sender<Weak<RwLock<SharedState>>>,
        watch::Sender<ConnectionHistory>,
    ) {
        let (shared_state_sender, shared_state_receiver) = watch::channel(Weak::new());
        let (history, history_receiver) = watch::channel(ConnectionHistory::default());
        let (_daily_screen, daily_screen_receiver) = watch::channel(DailyScreen::default());
        let status = Arc::new(Status {
            started_at: time("2026-12-12T09:30:00-05:00[-05:00]"),
            dry_run: false,
            shared_state: shared_state_receiver,
            history: history_receiver,
            daily_screen: daily_screen_receiver,
        });
        (status, shared_state_sender, history)
    }

    // Send a bare HTTP request to the address and return the raw response, giving up on a response
    // that doesn't finish within a few seconds.
    fn try_request(address: SocketAddr, path: &str) -> io::Result<String> {
        let mut stream = TcpStream::connect(address)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )?;
        let mut response = String::new();
        stream.read_to_string(&mut response)?;
        Ok(response)
    }

    // Send a bare HTTP request to the address and return the raw response.
    fn request(address: SocketAddr, path: &str) -> String {
        try_request(address, path).unwrap()
    }

    #[tokio::test]
    async fn serve_status_page() {
        // Serve the page on an ephemeral port while connected.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (status, shared_state_sender, _history_sender) = example_status();
        let shared_state = Arc::new(RwLock::new(example_state()));
        shared_state_sender.send_replace(Arc::downgrade(&shared_state));
        tokio::spawn(serve_on(listener, status));

        // Confirm the root path serves the page with the source's details.
        let (root, missing) = tokio::task::spawn_blocking(move || {
            (request(address, "/"), request(address, "/missing"))
        })
        .await
        .unwrap();

        assert!(root.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(root.contains("content-type: text/html; charset=utf-8\r\n"));
        assert!(root.contains("2026-12-12 09:30:00 -05:00"));
        assert!(root.contains("<td>A&lt;B&gt;</td>"));
        assert!(missing.starts_with("HTTP/1.1 404 Not Found\r\n"));
    }

    #[tokio::test(start_paused = true)]
    async fn retry_until_address_is_free() {
        // Occupy a port so the first attempt to bind it fails. The paused clock skips ahead through
        // the delay between attempts whenever nothing else is happening.
        let blocker = net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = blocker.local_addr().unwrap();
        let (_shared_state_sender, shared_state_receiver) = watch::channel(Weak::new());
        let (_history_sender, history_receiver) = watch::channel(ConnectionHistory::default());
        let (_daily_screen_sender, daily_screen_receiver) = watch::channel(DailyScreen::default());
        tokio::spawn(serve(
            address.to_string(),
            time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            shared_state_receiver,
            history_receiver,
            daily_screen_receiver,
        ));
        tokio::time::sleep(Duration::from_secs(1)).await;

        // Free the port, then fetch the page until a later attempt to bind the port serves it. Once
        // freed, the port can briefly be taken by something else, such as another test's server or
        // a connection to itself, so only this server's page counts.
        drop(blocker);
        let response = tokio::time::timeout(Duration::from_mins(1), async {
            loop {
                let response = tokio::task::spawn_blocking(move || try_request(address, "/"))
                    .await
                    .unwrap();
                if let Ok(response) = response
                    && response.contains("<dd>Not connected yet</dd>")
                {
                    return response;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        })
        .await
        .unwrap();

        // Confirm the page is served.
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
    }

    #[tokio::test]
    async fn status_page_follows_state_lifetime() {
        // Confirm the page shows no connection before any state is registered.
        let (status, shared_state_sender, history_sender) = example_status();
        let page = async || status_page(State(status.clone())).await.0;
        assert!(page().await.contains("<dd>Not connected yet</dd>"));

        // Register a connection's state and confirm the page shows it.
        let shared_state = Arc::new(RwLock::new(example_state()));
        shared_state_sender.send_replace(Arc::downgrade(&shared_state));
        assert!(page().await.contains("<h2>Open orders</h2>"));

        // Drop the state, as when a connection ends, and confirm the page shows no connection, even
        // before the end of the connection is recorded.
        drop(shared_state);
        assert!(!page().await.contains("<h2>Open orders</h2>"));

        // Record an error, and confirm the page shows it.
        history_sender.send_modify(|history| {
            history.last_error = Some(Failure {
                at: time("2026-12-12T10:00:00-05:00[-05:00]"),
                reason: "Connection reset".to_string(),
            });
        });
        assert!(page().await.contains("Connection reset"));
    }

    #[test]
    fn render_connected() {
        // Render the page an hour and a bit after the process started.
        let html = render(
            &time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            Some(&example_state()),
            &connected_history(),
            &DailyScreen::default(),
            &time("2026-12-12T10:32:03-05:00[-05:00]"),
        );

        // Confirm the version, the mode, and the times with their ages.
        assert!(html.contains(concat!("<dd>", env!("CARGO_PKG_VERSION"), "</dd>")));
        assert!(html.contains("<dd>Live</dd>"));
        assert!(html.contains(&format!(
            "<dd>{} (1h 2m 3s ago)</dd>",
            time_element("2026-12-12T14:30:00Z", "2026-12-12 09:30:00 -05:00"),
        )));
        assert!(html.contains(&format!(
            "<dd>{} (32m 3s ago)</dd>",
            time_element("2026-12-12T15:00:00Z", "2026-12-12 10:00:00 -05:00"),
        )));

        // Confirm the account metrics, rounded to the cent.
        assert!(html.contains("<dd>1234.50</dd>"));
        assert!(html.contains("<dd>67.89</dd>"));

        // Confirm the position and the quote, whose update time is shown in the server's time zone.
        assert!(html.contains(concat!("<td>P&amp;Q</td>\n", "          <td>12</td>")));
        assert!(html.contains(&format!(
            concat!(
                "<td>P&amp;Q</td>\n",
                "          <td>99.50</td>\n",
                "          <td>None</td>\n",
                "          <td></td>\n",
                "          <td>None</td>\n",
                "          <td>{} (1m 3s ago)</td>",
            ),
            time_element("2026-12-12T15:31:00Z", "2026-12-12 10:31:00 -05:00"),
        )));

        // Confirm the escaped order row.
        assert!(html.contains("<td>7</td>"));
        assert!(html.contains("<td>42</td>"));
        assert!(html.contains("<td>buy</td>"));
        assert!(html.contains("<td>A&lt;B&gt;</td>"));
        assert!(html.contains("<td>123.40</td>"));
        assert!(html.contains(&format!(
            concat!("<td>{} (12m 3s ago)</td>\n", "          <td>Never</td>"),
            time_element("2026-12-12T15:20:00Z", "2026-12-12 10:20:00 -05:00"),
        )));
        assert!(html.contains("<td>stockholm:&quot;x&quot;&amp;&#39;y&#39;</td>"));
    }

    #[test]
    fn render_dry_run() {
        // Confirm the page says when orders and cancellations are only logged.
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(
            &now,
            true,
            None,
            &ConnectionHistory::default(),
            &DailyScreen::default(),
            &now,
        );

        assert!(html.contains("<dd>Dry run: orders and cancellations are only logged</dd>"));
    }

    #[test]
    fn render_disconnected() {
        // Render the page some time after a connection ended and a later attempt failed.
        let html = render(
            &time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            None,
            &ConnectionHistory {
                connected_at: Some(time("2026-12-12T09:45:00-05:00[-05:00]")),
                disconnected_at: Some(time("2026-12-12T10:00:00-05:00[-05:00]")),
                last_error: Some(Failure {
                    at: time("2026-12-12T10:05:00-05:00[-05:00]"),
                    reason: "Can't <connect>".to_string(),
                }),
                last_gateway_restart: None,
            },
            &DailyScreen::default(),
            &time("2026-12-12T10:06:30-05:00[-05:00]"),
        );

        // Confirm the page says when the connection ended and what went wrong, and shows no
        // connection details.
        assert!(html.contains(&format!(
            "<dd>Not connected since {} (6m 30s ago)</dd>",
            time_element("2026-12-12T15:00:00Z", "2026-12-12 10:00:00 -05:00"),
        )));
        assert!(html.contains(&format!(
            "<dd>{} (1m 30s ago): Can&#39;t &lt;connect&gt;</dd>",
            time_element("2026-12-12T15:05:00Z", "2026-12-12 10:05:00 -05:00"),
        )));
        assert!(!html.contains("<dt>Connected since</dt>"));
        assert!(!html.contains("<h2>Account</h2>"));
    }

    #[test]
    fn render_reconnected() {
        // Render the page for a connection made after an earlier one ended with an error.
        let mut history = connected_history();
        history.disconnected_at = Some(time("2026-12-12T09:58:00-05:00[-05:00]"));
        history.last_error = Some(Failure {
            at: time("2026-12-12T09:58:00-05:00[-05:00]"),
            reason: "Connection reset".to_string(),
        });
        let html = render(
            &time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            Some(&example_state()),
            &history,
            &DailyScreen::default(),
            &time("2026-12-12T10:00:00-05:00[-05:00]"),
        );

        // Confirm the page shows the connection, plus when the previous one ended and why.
        assert!(html.contains(&format!(
            concat!("<dt>Connected since</dt>\n", "      <dd>{} (0s ago)</dd>"),
            time_element("2026-12-12T15:00:00Z", "2026-12-12 10:00:00 -05:00"),
        )));
        assert!(html.contains(&format!(
            concat!(
                "<dt>Previous connection ended</dt>\n",
                "      <dd>{} (2m ago)</dd>",
            ),
            time_element("2026-12-12T14:58:00Z", "2026-12-12 09:58:00 -05:00"),
        )));
        assert!(html.contains(&format!(
            "<dd>{} (2m ago): Connection reset</dd>",
            time_element("2026-12-12T14:58:00Z", "2026-12-12 09:58:00 -05:00"),
        )));
        assert!(html.contains("<h2>Open orders</h2>"));
        assert!(!html.contains("Not connected"));
    }

    #[test]
    fn render_never_connected() {
        // Confirm the page says there hasn't been a connection yet, without an error to report.
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(
            &now,
            false,
            None,
            &ConnectionHistory::default(),
            &DailyScreen::default(),
            &now,
        );

        assert!(html.contains("<dd>Not connected yet</dd>"));
        assert!(!html.contains("Last error"));
        assert!(!html.contains("Previous connection ended"));
        assert!(!html.contains("Last gateway restart"));
    }

    #[test]
    fn render_gateway_restarts() {
        // Render the page after a successful restart, then after a failed one.
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let render_restart = |error: Option<&str>| {
            render(
                &time("2026-12-12T09:00:00-05:00[-05:00]"),
                false,
                None,
                &ConnectionHistory {
                    last_gateway_restart: Some(GatewayRestart {
                        at: time("2026-12-12T09:30:00-05:00[-05:00]"),
                        error: error.map(str::to_string),
                    }),
                    ..ConnectionHistory::default()
                },
                &DailyScreen::default(),
                &now,
            )
        };

        // Confirm the page says when each restart happened and how it went, escaping the error.
        let succeeded = render_restart(None);
        let failed = render_restart(Some("Unit <ib-gateway> not found"));
        assert!(succeeded.contains(&format!(
            concat!(
                "<dt>Last gateway restart</dt>\n",
                "      <dd>{} (30m ago): Succeeded</dd>",
            ),
            time_element("2026-12-12T14:30:00Z", "2026-12-12 09:30:00 -05:00"),
        )));
        assert!(failed.contains(&format!(
            concat!(
                "<dd>{} (30m ago): ",
                "Failed: Unit &lt;ib-gateway&gt; not found</dd>",
            ),
            time_element("2026-12-12T14:30:00Z", "2026-12-12 09:30:00 -05:00"),
        )));
    }

    #[test]
    fn render_spread() {
        // Confirm a two-sided quote shows its spread.
        let mut shared_state = example_state();
        shared_state
            .broker
            .quotes
            .get_mut(&102_i32)
            .unwrap()
            .quote
            .ask = Some(99.75_f64);
        let html = render_with_state(&shared_state, &time("2026-12-12T10:32:00-05:00[-05:00]"));

        assert!(html.contains(concat!("<td>99.75</td>\n", "          <td>0.25</td>")));
    }

    #[test]
    fn render_cancellation_attempt() {
        // Confirm an order's most recent cancellation attempt is shown.
        let mut shared_state = example_state();
        shared_state.persistent.open_orders[0].last_cancelled_at =
            Some("2026-12-12T15:30:00Z".parse().unwrap());
        let html = render_with_state(&shared_state, &time("2026-12-12T10:32:00-05:00[-05:00]"));

        assert!(html.contains(&format!(
            concat!("<td>{} (12m ago)</td>\n", "          <td>{} (2m ago)</td>"),
            time_element("2026-12-12T15:20:00Z", "2026-12-12 10:20:00 -05:00"),
            time_element("2026-12-12T15:30:00Z", "2026-12-12 10:30:00 -05:00"),
        )));
    }

    #[test]
    fn render_unassigned_perm_id() {
        // Confirm an order without a permanent ID says so.
        let mut shared_state = example_state();
        shared_state.persistent.open_orders[0].perm_id = None;
        let html = render_with_state(&shared_state, &time("2026-12-12T10:00:00-05:00[-05:00]"));

        assert!(html.contains("<td>Not assigned</td>"));
    }

    #[test]
    fn render_untracked_order() {
        // Confirm an order missing from the persistent state has no permanent ID or known times.
        let mut shared_state = example_state();
        shared_state.persistent.open_orders.clear();
        let html = render_with_state(&shared_state, &time("2026-12-12T10:00:00-05:00[-05:00]"));

        assert!(html.contains("<td>Not assigned</td>"));
        assert!(html.contains(concat!("<td>Unknown</td>\n", "          <td>Never</td>")));
    }

    #[test]
    fn render_rows_in_id_order() {
        // Add a position and an ask for a contract with a lower ID than the streamed contract, and
        // an order with a lower ID than the existing one.
        let mut shared_state = example_state();
        let broker_state = &mut shared_state.broker;
        let mut other_contract = Contract::stock("VGT").build();
        other_contract.contract_id = 101_i32;
        broker_state.positions.as_mut().unwrap().insert(
            101_i32,
            Holding {
                contract: other_contract.clone(),
                quantity: 5.0,
            },
        );
        let mut quote = MarketQuote::default();
        quote.ask = Some(10.1_f64);
        broker_state.quotes.insert(
            101_i32,
            QuotedContract {
                contract: other_contract.clone(),
                quote,
                updated_at: None,
            },
        );
        broker_state.open_orders.insert(
            3_i32,
            BrokerOrder {
                order_ref: "stockholm:3".to_string(),
                contract: other_contract,
                price: 10.0,
                side: Side::Sell,
                filled_quantity: 0.0,
                remaining_quantity: 1.0,
            },
        );
        let html = render_with_state(&shared_state, &time("2026-12-12T10:32:00-05:00[-05:00]"));

        // Confirm each table lists the lower ID first, and a quote never updated says so.
        let position = |text| html.find(text).unwrap();
        assert!(position("<td>VGT</td>\n          <td>5</td>") < position("<td>P&amp;Q</td>"));
        assert!(position("<td>VGT</td>\n          <td>None</td>") < position("<td>99.50</td>"));
        assert!(html.contains("<td>Never</td>"));
        assert!(position("<td>3</td>") < position("<td>7</td>"));
        assert!(html.contains("<td>sell</td>"));
    }

    #[test]
    fn render_empty_lists() {
        // Confirm empty positions, quotes, and orders are each shown as such.
        let mut shared_state = example_state();
        shared_state.broker.positions = Some(BTreeMap::new());
        shared_state.broker.quotes.clear();
        shared_state.broker.open_orders.clear();
        let html = render_with_state(&shared_state, &time("2026-12-12T10:00:00-05:00[-05:00]"));

        assert!(html.contains(&format!(
            "<dd>{} (0s ago)</dd>",
            time_element("2026-12-12T15:00:00Z", "2026-12-12 10:00:00 -05:00"),
        )));
        assert_eq!(html.matches("<p>None</p>").count(), 3_usize);
        assert!(!html.contains("<table>"));
    }

    #[test]
    fn render_before_reports() {
        // Confirm details Interactive Brokers hasn't reported yet are shown as such.
        let mut shared_state = example_state();
        shared_state.broker.equity_with_loan_value = None;
        shared_state.broker.init_margin_req = None;
        shared_state.broker.positions = None;
        let html = render_with_state(&shared_state, &time("2026-12-12T10:00:00-05:00[-05:00]"));

        assert_eq!(html.matches("<dd>Not reported yet</dd>").count(), 2_usize);
        assert!(html.contains("<p>Unknown until the initial snapshot completes.</p>"));
    }

    #[test]
    fn render_daily_screen_before_any_attempt() {
        // Confirm the section is shown even without a connection, and says there's no result yet.
        let now = time("2026-12-14T10:00:00-05:00[-05:00]");
        let html = render(
            &now,
            false,
            None,
            &ConnectionHistory::default(),
            &DailyScreen::default(),
            &now,
        );

        assert!(html.contains("<h2>Daily screen</h2>"));
        assert!(html.contains("<dt>Last success</dt>\n      <dd>None yet</dd>"));
        assert!(!html.contains("In progress"));
        assert!(!html.contains("Last error"));
        assert!(!html.contains("<h3>"));
    }

    #[test]
    fn render_daily_screen_success() {
        // Render the page some time after a successful screen with one gainer and no losers.
        let now = time("2026-12-14T11:00:00-05:00[-05:00]");
        let daily_screen = DailyScreen {
            last_success: Some(ScreenResult {
                at: time("2026-12-14T10:31:00-05:00[-05:00]"),
                gainers: vec![example_assessed_mover()],
                losers: vec![],
                skipped: vec![SkippedMover {
                    symbol: "C&D".into(),
                    reason: "a <wide> spread".to_string(),
                }],
                quote_source: QuoteSource::Live,
            }),
            last_error: None,
            in_progress_since: None,
        };
        let html = render(
            &now,
            false,
            None,
            &ConnectionHistory::default(),
            &daily_screen,
            &now,
        );

        // Confirm when the screen succeeded and the escaped row with the model's judgment.
        assert!(html.contains(&format!(
            "<dd>{} (29m ago)</dd>",
            time_element("2026-12-14T15:31:00Z", "2026-12-14 10:31:00 -05:00"),
        )));
        assert!(html.contains(concat!(
            "<td>A&amp;B</td>\n",
            "          <td>112.00</td>\n",
            "          <td>100.00</td>\n",
            "          <td>+12.00%</td>\n",
            "          <td>2026-12-18 $110 put</td>\n",
            "          <td>10.0%</td>\n",
            "          <td>overreacted</td>\n",
            "          <td>medium</td>\n",
            "          <td>105.50</td>",
        )));
        assert!(html.contains("<h3>Losers</h3>\n    <p>None</p>"));
        assert!(!html.contains("The market is closed"));

        // Confirm the skipped stock is listed with why, escaped.
        assert!(html.contains("<td>C&amp;D</td>\n          <td>a &lt;wide&gt; spread</td>"));

        // Confirm the explanation is escaped and split into paragraphs, and only the web source
        // is a link.
        assert!(html.contains("<summary>A&amp;B: overreacted</summary>"));
        assert!(html.contains(
            "<p>Earnings &lt;beat&gt;.</p>\n      <p>Guidance was &quot;in line&quot;.</p>",
        ));
        assert!(html.contains(concat!(
            "<li><a href=\"https://a.example/?q=1&amp;r=2\">",
            "https://a.example/?q=1&amp;r=2</a></li>",
        )));
        assert!(html.contains("<li>javascript:alert(1)</li>"));
        assert!(!html.contains("href=\"javascript"));
    }

    #[test]
    fn render_daily_screen_without_movers() {
        // Render the page after a successful screen that found and skipped nothing, run after the
        // market closed.
        let now = time("2026-12-14T21:00:00-05:00[-05:00]");
        let daily_screen = DailyScreen {
            last_success: Some(ScreenResult {
                at: time("2026-12-14T20:31:00-05:00[-05:00]"),
                gainers: vec![],
                losers: vec![],
                skipped: vec![],
                quote_source: QuoteSource::Average {
                    start: "2026-12-14T15:30:00Z".parse().unwrap(),
                    end: "2026-12-14T20:30:00Z".parse().unwrap(),
                },
            }),
            last_error: None,
            in_progress_since: None,
        };
        let html = render(
            &now,
            false,
            None,
            &ConnectionHistory::default(),
            &daily_screen,
            &now,
        );

        // Confirm every list is shown as empty.
        for heading in ["Gainers", "Losers", "Skipped", "Assessments"] {
            assert!(html.contains(&format!("<h3>{heading}</h3>\n    <p>None</p>\n")));
        }

        // Confirm the page says where the options' quotes came from, with the apostrophe escaped.
        assert!(html.contains(
            "<p>The market is closed, so each option&#39;s spread is from its average bid and ask \
             between 10:30 AM and 3:30 PM Eastern on 2026-12-14.</p>",
        ));
    }

    #[test]
    fn render_daily_screen_failure() {
        // Render the page during a retry, after a failed attempt that followed the previous day's
        // success.
        let now = time("2026-12-15T10:40:00-05:00[-05:00]");
        let daily_screen = DailyScreen {
            last_success: Some(ScreenResult {
                at: time("2026-12-14T10:31:00-05:00[-05:00]"),
                gainers: vec![example_assessed_mover()],
                losers: vec![],
                skipped: vec![],
                quote_source: QuoteSource::Live,
            }),
            last_error: Some(Failure {
                at: time("2026-12-15T10:35:00-05:00[-05:00]"),
                reason: "Assessments failed: A&B: 429 Too Many Requests".to_string(),
            }),
            in_progress_since: Some(time("2026-12-15T10:40:00-05:00[-05:00]")),
        };
        let html = render(
            &now,
            false,
            None,
            &ConnectionHistory::default(),
            &daily_screen,
            &now,
        );

        // Confirm the escaped error is shown, along with the previous day's movers.
        assert!(html.contains(&format!(
            concat!(
                "<dt>Last error</dt>\n",
                "      <dd>{} (5m ago): ",
                "Assessments failed: A&amp;B: 429 Too Many Requests</dd>",
            ),
            time_element("2026-12-15T15:35:00Z", "2026-12-15 10:35:00 -05:00"),
        )));
        assert!(html.contains(&format!(
            "<dd>{} (24h 9m ago)</dd>",
            time_element("2026-12-14T15:31:00Z", "2026-12-14 10:31:00 -05:00"),
        )));
        assert!(html.contains("<td>A&amp;B</td>"));

        // Confirm the retry in progress is shown, before the error.
        assert!(html.contains(&format!(
            concat!(
                "<dt>In progress</dt>\n",
                "      <dd>Started {} (0s ago)</dd>\n",
                "      <dt>Last error</dt>",
            ),
            time_element("2026-12-15T15:40:00Z", "2026-12-15 10:40:00 -05:00"),
        )));
    }

    #[test]
    fn escape_html() {
        // Confirm every character with special meaning in HTML is escaped.
        assert_eq!(
            escape("<a href=\"x\">'&'</a>"),
            "&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;",
        );
    }
}
