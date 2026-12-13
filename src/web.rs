use crate::TIMESTAMP_FORMAT;
use axum::{Router, extract::State, response::Html, routing::get};
use jiff::{SignedDuration, Timestamp, ZonedDateTime};
use log::{error, info};
use std::{fmt::Write, io, pin::Pin, sync::Arc};
use tokio::{net::TcpListener, time::Duration};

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

// This report describes the bot's connection to Interactive Brokers.
#[derive(Clone)]
pub struct ConnectionReport {
    // The current connection's details, or `None` while the bot isn't connected
    pub current: Option<ConnectionDetails>,

    // What happened to the bot's connections and attempts to make them
    pub history: ConnectionHistory,
}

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

// This error ended a connection or prevented one.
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

// These details describe the bot's current connection to Interactive Brokers.
#[derive(Clone)]
pub struct ConnectionDetails {
    // The most recently reported account equity including loan value, if any
    pub equity_with_loan_value: Option<f64>,

    // The most recently reported initial margin requirement, if any
    pub init_margin_req: Option<f64>,

    // The account's positions, sorted by contract ID, or `None` until the initial snapshot
    // completes
    pub positions: Option<Vec<Position>>,

    // The most recent valid bid and ask for each quoted contract, sorted by contract ID
    pub quotes: Vec<ContractQuotes>,

    // The bot's open orders, sorted by order ID
    pub open_orders: Vec<OpenOrder>,
}

// This position is the number of shares the account holds in one contract.
#[derive(Clone)]
pub struct Position {
    // The contract's symbol
    pub symbol: String,

    // The number of shares held
    pub shares: f64,
}

// These quotes are the most recent valid bid and ask for one contract.
#[derive(Clone)]
pub struct ContractQuotes {
    // The contract's symbol
    pub symbol: String,

    // The most recent valid bid, if any
    pub bid: Option<Quote>,

    // The most recent valid ask, if any
    pub ask: Option<Quote>,
}

// This price is one side of a quote, paired with its source timestamp.
#[derive(Clone)]
pub struct Quote {
    // The quoted price
    pub price: f64,

    // The source timestamp of the quote
    pub timestamp: Timestamp,
}

// These details describe one open order.
#[derive(Clone)]
pub struct OpenOrder {
    // The connection-specific order identifier
    pub order_id: i32,

    // The permanent order identifier, once assigned by Interactive Brokers
    pub perm_id: Option<i64>,

    // Whether the order buys or sells shares
    pub side: String,

    // The symbol of the traded contract
    pub symbol: String,

    // The order's limit price
    pub price: f64,

    // The number of shares filled so far
    pub filled_shares: f64,

    // The number of shares still awaiting execution
    pub remaining_shares: f64,

    // When Stockholm created or first observed the order, if it has a record of it
    pub created_at: Option<Timestamp>,

    // When Stockholm most recently tried to cancel the order, if it has
    pub last_cancelled_at: Option<Timestamp>,

    // The stable Stockholm-generated reference attached to the order
    pub order_ref: String,
}

// This information is shared by every status page request.
struct Status {
    // When the process started
    started_at: ZonedDateTime,

    // Whether orders and cancellations are only logged rather than sent
    dry_run: bool,

    // This reports on the connection as of a request.
    report: Box<dyn Fn() -> Pin<Box<dyn Future<Output = ConnectionReport> + Send>> + Send + Sync>,
}

// Gather what every request needs, boxing the report closure so nothing else has to be generic
// over it.
impl Status {
    fn new<F: Future<Output = ConnectionReport> + Send + 'static>(
        started_at: ZonedDateTime,
        dry_run: bool,
        report: impl Fn() -> F + Send + Sync + 'static,
    ) -> Self {
        Self {
            started_at,
            dry_run,
            report: Box::new(move || Box::pin(report())),
        }
    }
}

// Serve the status page, retrying instead of failing so trading is unaffected and the page comes up
// once the address can be bound, e.g., after a network interface appears at boot. Each request
// calls `report` for the latest on the connection.
pub async fn serve<F: Future<Output = ConnectionReport> + Send + 'static>(
    address: String,
    started_at: ZonedDateTime,
    dry_run: bool,
    report: impl Fn() -> F + Send + Sync + 'static,
) {
    let status = Arc::new(Status::new(started_at, dry_run, report));
    serve_with_retries(&address, status, BIND_RETRY_DELAY).await;
}

// Bind and serve in a loop, logging every failure so a missing status page is obvious in the logs.
async fn serve_with_retries(address: &str, status: Arc<Status>, retry_delay: Duration) {
    loop {
        match TcpListener::bind(address).await {
            Ok(listener) => {
                info!("Serving the status page at http://{address}.");
                if let Err(error) = serve_on(listener, status.clone()).await {
                    error!("The status page at {address} stopped. Details: {error}");
                }
            }
            Err(error) => error!(
                "Unable to serve the status page at {address}. Retrying in {} seconds. Details: \
                 {error}",
                retry_delay.as_secs(),
            ),
        }
        tokio::time::sleep(retry_delay).await;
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
    let report = (status.report)().await;
    Html(render(
        &status.started_at,
        status.dry_run,
        &report,
        &ZonedDateTime::now(),
    ))
}

// Build the HTML for the status page.
fn render(
    started_at: &ZonedDateTime,
    dry_run: bool,
    report: &ConnectionReport,
    now: &ZonedDateTime,
) -> String {
    let details = report.current.as_ref().map_or_else(String::new, |details| {
        render_connection_details(details, now)
    });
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
{details}  </body>
</html>
",
        env!("CARGO_PKG_VERSION"),
        if dry_run {
            "Dry run: orders and cancellations are only logged"
        } else {
            "Live"
        },
        format_past_time(started_at, now),
        render_summary(report, now),
    )
}

// Build the summary entries about the connection: whether there is one, when the last one ended,
// the last error, and the last gateway restart.
fn render_summary(report: &ConnectionReport, now: &ZonedDateTime) -> String {
    // Writing to a `String` can't fail, so the results of `write!` are ignored below.
    let mut html = String::new();

    // Say since when the bot has been connected, and when the previous connection ended, if there
    // was one. Without a connection, say since when it has not been connected.
    let history = &report.history;
    if report.current.is_some() {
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

// Build the HTML for the details of the current connection.
fn render_connection_details(details: &ConnectionDetails, now: &ZonedDateTime) -> String {
    // List the positions, which are unknown until the initial snapshot completes. Text that comes
    // from outside the program, such as symbols, is escaped in every table.
    let positions = match &details.positions {
        Some(positions) => render_table(
            &["Symbol", "Shares"],
            positions
                .iter()
                .map(|position| vec![escape(&position.symbol), position.shares.to_string()])
                .collect(),
        ),
        None => "<p>Unknown until the initial snapshot completes.</p>".to_string(),
    };

    // List each contract's quotes, with the time of each side and the spread when both are known.
    let quotes = render_table(
        &["Symbol", "Bid", "Bid time", "Ask", "Ask time", "Spread"],
        details
            .quotes
            .iter()
            .map(|quotes| {
                let mut row = vec![escape(&quotes.symbol)];
                row.extend(quote_cells(quotes.bid.as_ref(), now));
                row.extend(quote_cells(quotes.ask.as_ref(), now));
                row.push(match (&quotes.bid, &quotes.ask) {
                    (Some(bid), Some(ask)) => format!("{:.2}", ask.price - bid.price),
                    _ => String::new(),
                });
                row
            })
            .collect(),
    );

    // List the open orders.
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
        details
            .open_orders
            .iter()
            .map(|order| {
                vec![
                    order.order_id.to_string(),
                    order
                        .perm_id
                        .map_or_else(|| "Not assigned".to_string(), |perm_id| perm_id.to_string()),
                    order.side.clone(),
                    escape(&order.symbol),
                    format!("{:.2}", order.price),
                    order.filled_shares.to_string(),
                    order.remaining_shares.to_string(),
                    order.created_at.map_or_else(
                        || "Unknown".to_string(),
                        |created_at| format_past_timestamp(created_at, now),
                    ),
                    order.last_cancelled_at.map_or_else(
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
        format_amount(details.equity_with_loan_value),
        format_amount(details.init_margin_req),
    )
}

// Format an account amount, which is absent until Interactive Brokers reports it.
fn format_amount(amount: Option<f64>) -> String {
    amount.map_or_else(
        || "Not reported yet".to_string(),
        |amount| format!("{amount:.2}"),
    )
}

// Build the price and time cells for one side of a quote, which are blank without a quote.
fn quote_cells(quote: Option<&Quote>, now: &ZonedDateTime) -> [String; 2] {
    match quote {
        Some(quote) => [
            format!("{:.2}", quote.price),
            format_past_timestamp(quote.timestamp, now),
        ],
        None => ["None".to_string(), String::new()],
    }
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

// Format a past time along with how long ago it was, to the second.
fn format_past_time(time: &ZonedDateTime, now: &ZonedDateTime) -> String {
    let elapsed = SignedDuration::from_secs(now.duration_since(time).as_secs());
    format!("{} ({elapsed:#} ago)", time.strftime(TIMESTAMP_FORMAT))
}

// Format an instant in the page's time zone, with how long ago it was.
fn format_past_timestamp(timestamp: Timestamp, now: &ZonedDateTime) -> String {
    format_past_time(&timestamp.to_zoned_datetime(now.time_zone().clone()), now)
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
        ConnectionDetails, ConnectionHistory, ConnectionReport, ContractQuotes, Failure,
        GatewayRestart, OpenOrder, Position, Quote, Status, escape, render, serve_on,
        serve_with_retries,
    };
    use jiff::ZonedDateTime;
    use std::{
        future,
        io::{Read, Write},
        net::{self, SocketAddr, TcpStream},
        sync::Arc,
        thread,
    };
    use tokio::{net::TcpListener, time::Duration};

    // Parse a time with a fixed offset, which needs no time zone database.
    fn time(text: &str) -> ZonedDateTime {
        text.parse().unwrap()
    }

    // Build connection details with every field present, a one-sided quote, and an open order whose
    // text needs escaping.
    fn example_connection_details() -> ConnectionDetails {
        ConnectionDetails {
            equity_with_loan_value: Some(1234.5),
            init_margin_req: Some(67.891),
            positions: Some(vec![Position {
                symbol: "P&Q".to_string(),
                shares: 12.0,
            }]),
            quotes: vec![ContractQuotes {
                symbol: "P&Q".to_string(),
                bid: Some(Quote {
                    price: 99.5,
                    timestamp: "2026-12-12T15:31:00Z".parse().unwrap(),
                }),
                ask: None,
            }],
            open_orders: vec![OpenOrder {
                order_id: 7_i32,
                perm_id: Some(42_i64),
                side: "buy".to_string(),
                symbol: "A<B>".to_string(),
                price: 123.4,
                filled_shares: 1.0,
                remaining_shares: 2.0,
                created_at: Some("2026-12-12T15:20:00Z".parse().unwrap()),
                last_cancelled_at: None,
                order_ref: "stockholm:\"x\"&'y'".to_string(),
            }],
        }
    }

    // Report a connection made at 10:00 with no history of disconnects or errors.
    fn connected(details: ConnectionDetails) -> ConnectionReport {
        ConnectionReport {
            current: Some(details),
            history: ConnectionHistory {
                connected_at: Some(time("2026-12-12T10:00:00-05:00[-05:00]")),
                ..ConnectionHistory::default()
            },
        }
    }

    // Report that there hasn't been a connection or an error yet.
    fn never_connected() -> ConnectionReport {
        ConnectionReport {
            current: None,
            history: ConnectionHistory::default(),
        }
    }

    // Build the shared status for a server test, always giving the same report.
    fn example_status(report: ConnectionReport) -> Arc<Status> {
        Arc::new(Status::new(
            time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            move || future::ready(report.clone()),
        ))
    }

    // Send a bare HTTP request to the address and return the raw response.
    fn request(address: SocketAddr, path: &str) -> String {
        let mut stream = TcpStream::connect(address).unwrap();
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn render_connected() {
        // Render the page an hour and a bit after the process started.
        let html = render(
            &time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            &connected(example_connection_details()),
            &time("2026-12-12T10:32:03-05:00[-05:00]"),
        );

        // Confirm the version, the mode, and the times with their ages.
        assert!(html.contains(concat!("<dd>", env!("CARGO_PKG_VERSION"), "</dd>")));
        assert!(html.contains("<dd>Live</dd>"));
        assert!(html.contains("<dd>2026-12-12 09:30:00 -05:00 (1h 2m 3s ago)</dd>"));
        assert!(html.contains("<dd>2026-12-12 10:00:00 -05:00 (32m 3s ago)</dd>"));

        // Confirm the account metrics, rounded to the cent.
        assert!(html.contains("<dd>1234.50</dd>"));
        assert!(html.contains("<dd>67.89</dd>"));

        // Confirm the position and the quote, whose time is shown in the page's time zone.
        assert!(html.contains(concat!("<td>P&amp;Q</td>\n", "          <td>12</td>")));
        assert!(html.contains(concat!(
            "<td>P&amp;Q</td>\n",
            "          <td>99.50</td>\n",
            "          <td>2026-12-12 10:31:00 -05:00 (1m 3s ago)</td>\n",
            "          <td>None</td>\n",
            "          <td></td>\n",
            "          <td></td>",
        )));

        // Confirm the escaped order row.
        assert!(html.contains("<td>7</td>"));
        assert!(html.contains("<td>42</td>"));
        assert!(html.contains("<td>buy</td>"));
        assert!(html.contains("<td>A&lt;B&gt;</td>"));
        assert!(html.contains("<td>123.40</td>"));
        assert!(html.contains(concat!(
            "<td>2026-12-12 10:20:00 -05:00 (12m 3s ago)</td>\n",
            "          <td>Never</td>",
        )));
        assert!(html.contains("<td>stockholm:&quot;x&quot;&amp;&#39;y&#39;</td>"));
    }

    #[test]
    fn render_dry_run() {
        // Confirm the page says when orders and cancellations are only logged.
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, true, &never_connected(), &now);

        assert!(html.contains("<dd>Dry run: orders and cancellations are only logged</dd>"));
    }

    #[test]
    fn render_spread() {
        // Confirm a two-sided quote shows its spread.
        let mut details = example_connection_details();
        details.quotes[0].ask = Some(Quote {
            price: 99.75,
            timestamp: "2026-12-12T15:31:30Z".parse().unwrap(),
        });
        let now = time("2026-12-12T10:32:00-05:00[-05:00]");
        let html = render(&now, false, &connected(details), &now);

        assert!(html.contains(concat!(
            "<td>2026-12-12 10:31:30 -05:00 (30s ago)</td>\n",
            "          <td>0.25</td>",
        )));
    }

    #[test]
    fn render_order_times() {
        // Confirm an order's cancellation attempt is shown, and a missing creation time is unknown.
        let mut details = example_connection_details();
        details.open_orders[0].created_at = None;
        details.open_orders[0].last_cancelled_at = Some("2026-12-12T14:59:00Z".parse().unwrap());
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, false, &connected(details), &now);

        assert!(html.contains(concat!(
            "<td>Unknown</td>\n",
            "          <td>2026-12-12 09:59:00 -05:00 (1m ago)</td>",
        )));
    }

    #[test]
    fn render_unassigned_perm_id() {
        // Confirm an order without a permanent ID says so.
        let mut details = example_connection_details();
        details.open_orders[0].perm_id = None;
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, false, &connected(details), &now);

        assert!(html.contains("<td>Not assigned</td>"));
    }

    #[test]
    fn render_empty_lists() {
        // Confirm empty positions, quotes, and orders are each shown as such.
        let mut details = example_connection_details();
        details.positions = Some(Vec::new());
        details.quotes.clear();
        details.open_orders.clear();
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, false, &connected(details), &now);

        assert!(html.contains("<dd>2026-12-12 10:00:00 -05:00 (0s ago)</dd>"));
        assert_eq!(html.matches("<p>None</p>").count(), 3_usize);
        assert!(!html.contains("<table>"));
    }

    #[test]
    fn render_before_reports() {
        // Confirm details Interactive Brokers hasn't reported yet are shown as such.
        let mut details = example_connection_details();
        details.equity_with_loan_value = None;
        details.init_margin_req = None;
        details.positions = None;
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, false, &connected(details), &now);

        assert_eq!(html.matches("<dd>Not reported yet</dd>").count(), 2_usize);
        assert!(html.contains("<p>Unknown until the initial snapshot completes.</p>"));
    }

    #[test]
    fn render_disconnected() {
        // Render the page some time after a connection ended and a later attempt failed.
        let html = render(
            &time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            &ConnectionReport {
                current: None,
                history: ConnectionHistory {
                    connected_at: Some(time("2026-12-12T09:45:00-05:00[-05:00]")),
                    disconnected_at: Some(time("2026-12-12T10:00:00-05:00[-05:00]")),
                    last_error: Some(Failure {
                        at: time("2026-12-12T10:05:00-05:00[-05:00]"),
                        reason: "Can't <connect>".to_string(),
                    }),
                    last_gateway_restart: None,
                },
            },
            &time("2026-12-12T10:06:30-05:00[-05:00]"),
        );

        // Confirm the page says when the connection ended and what went wrong, and shows no
        // connection details.
        assert!(
            html.contains("<dd>Not connected since 2026-12-12 10:00:00 -05:00 (6m 30s ago)</dd>"),
        );
        assert!(html.contains(
            "<dd>2026-12-12 10:05:00 -05:00 (1m 30s ago): Can&#39;t &lt;connect&gt;</dd>",
        ));
        assert!(!html.contains("<dt>Connected since</dt>"));
        assert!(!html.contains("<h2>"));
    }

    #[test]
    fn render_reconnected() {
        // Render the page for a connection made after an earlier one ended with an error.
        let mut report = connected(example_connection_details());
        report.history.disconnected_at = Some(time("2026-12-12T09:58:00-05:00[-05:00]"));
        report.history.last_error = Some(Failure {
            at: time("2026-12-12T09:58:00-05:00[-05:00]"),
            reason: "Connection reset".to_string(),
        });
        let html = render(
            &time("2026-12-12T09:30:00-05:00[-05:00]"),
            false,
            &report,
            &time("2026-12-12T10:00:00-05:00[-05:00]"),
        );

        // Confirm the page shows the connection, plus when the previous one ended and why.
        assert!(html.contains(concat!(
            "<dt>Connected since</dt>\n",
            "      <dd>2026-12-12 10:00:00 -05:00 (0s ago)</dd>",
        )));
        assert!(html.contains(concat!(
            "<dt>Previous connection ended</dt>\n",
            "      <dd>2026-12-12 09:58:00 -05:00 (2m ago)</dd>",
        )));
        assert!(html.contains("<dd>2026-12-12 09:58:00 -05:00 (2m ago): Connection reset</dd>"));
        assert!(html.contains("<h2>Open orders</h2>"));
        assert!(!html.contains("Not connected"));
    }

    #[test]
    fn render_never_connected() {
        // Confirm the page says there hasn't been a connection yet, without an error to report.
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, false, &never_connected(), &now);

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
                &ConnectionReport {
                    current: None,
                    history: ConnectionHistory {
                        last_gateway_restart: Some(GatewayRestart {
                            at: time("2026-12-12T09:30:00-05:00[-05:00]"),
                            error: error.map(str::to_string),
                        }),
                        ..ConnectionHistory::default()
                    },
                },
                &now,
            )
        };

        // Confirm the page says when each restart happened and how it went, escaping the error.
        let succeeded = render_restart(None);
        let failed = render_restart(Some("Unit <ib-gateway> not found"));
        assert!(succeeded.contains(concat!(
            "<dt>Last gateway restart</dt>\n",
            "      <dd>2026-12-12 09:30:00 -05:00 (30m ago): Succeeded</dd>",
        )));
        assert!(failed.contains(concat!(
            "<dd>2026-12-12 09:30:00 -05:00 (30m ago): ",
            "Failed: Unit &lt;ib-gateway&gt; not found</dd>",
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

    #[tokio::test]
    async fn serve_status_page() {
        // Serve the page on an ephemeral port.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(serve_on(
            listener,
            example_status(connected(example_connection_details())),
        ));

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

    #[tokio::test]
    async fn retry_until_address_is_free() {
        // Occupy a port so the first attempts to bind it fail.
        let blocker = net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = blocker.local_addr().unwrap();
        tokio::spawn(async move {
            serve_with_retries(
                &address.to_string(),
                example_status(never_connected()),
                Duration::from_millis(10),
            )
            .await;
        });
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Free the port, then wait for a later attempt to bind it and serve the page.
        drop(blocker);
        let response = tokio::task::spawn_blocking(move || {
            for _ in 0_u32..500_u32 {
                if TcpStream::connect(address).is_ok() {
                    return request(address, "/");
                }
                thread::sleep(Duration::from_millis(10));
            }
            panic!("The status page never came up.");
        })
        .await
        .unwrap();

        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(response.contains("<dd>Not connected yet</dd>"));
    }
}
