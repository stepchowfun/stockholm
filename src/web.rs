use crate::TIMESTAMP_FORMAT;
use axum::{Router, extract::State, response::Html, routing::get};
use jiff::{SignedDuration, ZonedDateTime};
use log::{error, info};
use std::{fmt::Write, io, sync::Arc};
use tokio::{net::TcpListener, time::Duration};

// This delay separates attempts to bind the status page address.
const BIND_RETRY_DELAY: Duration = Duration::from_secs(5);

// These details describe the bot's current connection to Interactive Brokers.
#[derive(Clone)]
pub struct Connection {
    // When the run loop iteration that made this connection started.
    pub iteration_started_at: ZonedDateTime,

    // The bot's open orders, sorted by order ID.
    pub open_orders: Vec<OpenOrder>,
}

// These details describe one open order.
#[derive(Clone)]
pub struct OpenOrder {
    // The connection-specific order identifier.
    pub order_id: i32,

    // The permanent order identifier, once assigned by Interactive Brokers.
    pub perm_id: Option<i64>,

    // Whether the order buys or sells shares.
    pub side: String,

    // The symbol of the traded contract.
    pub symbol: String,

    // The order's limit price.
    pub price: f64,

    // The number of shares filled so far.
    pub filled_shares: f64,

    // The number of shares still awaiting execution.
    pub remaining_shares: f64,

    // The stable Stockholm-generated reference attached to the order.
    pub order_ref: String,
}

// This source reads the current connection's details on demand, or `None` when there's no
// connection.
pub trait ConnectionSource: Send + Sync + 'static {
    fn connection(&self) -> impl Future<Output = Option<Connection>> + Send;
}

// This information is shared by every status page request.
struct Status<S> {
    // When the process started.
    started_at: ZonedDateTime,

    // Where to read the current connection's details.
    source: S,
}

// Serve the status page, retrying instead of failing so trading is unaffected and the page comes up
// once the address can be bound, e.g., after a network interface appears at boot.
pub async fn serve<S: ConnectionSource>(address: String, started_at: ZonedDateTime, source: S) {
    let status = Arc::new(Status { started_at, source });
    serve_with_retries(&address, status, BIND_RETRY_DELAY).await;
}

// Bind and serve in a loop, logging every failure so a missing status page is obvious in the logs.
async fn serve_with_retries<S: ConnectionSource>(
    address: &str,
    status: Arc<Status<S>>,
    retry_delay: Duration,
) {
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
async fn serve_on<S: ConnectionSource>(
    listener: TcpListener,
    status: Arc<Status<S>>,
) -> io::Result<()> {
    let router = Router::new()
        .route("/", get(status_page::<S>))
        .with_state(status);
    axum::serve(listener, router).await
}

// Respond with the status page, reading the connection's details as of this request.
async fn status_page<S: ConnectionSource>(State(status): State<Arc<Status<S>>>) -> Html<String> {
    let connection = status.source.connection().await;
    Html(render(
        &status.started_at,
        connection.as_ref(),
        &ZonedDateTime::now(),
    ))
}

// Build the HTML for the status page.
fn render(
    started_at: &ZonedDateTime,
    connection: Option<&Connection>,
    now: &ZonedDateTime,
) -> String {
    let (iteration, orders) = match connection {
        Some(connection) => (
            format_past_time(&connection.iteration_started_at, now),
            render_orders(&connection.open_orders),
        ),
        None => (
            "Not connected".to_string(),
            "<p>Unknown while not connected.</p>".to_string(),
        ),
    };
    format!(
        "\
<!DOCTYPE html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\">
    <title>Stockholm</title>
  </head>
  <body>
    <h1>Stockholm</h1>
    <dl>
      <dt>Started</dt>
      <dd>{}</dd>
      <dt>Current run loop iteration started</dt>
      <dd>{iteration}</dd>
    </dl>
    <h2>Open orders</h2>
    {orders}
  </body>
</html>
",
        format_past_time(started_at, now),
    )
}

// Build the HTML for a list of open orders.
fn render_orders(orders: &[OpenOrder]) -> String {
    if orders.is_empty() {
        return "<p>None.</p>".to_string();
    }
    let rows = orders.iter().fold(String::new(), |mut rows, order| {
        // Writing to a `String` can't fail.
        let _ = write!(
            rows,
            "\
        <tr>
          <td>{}</td>
          <td>{}</td>
          <td>{}</td>
          <td>{}</td>
          <td>{:.2}</td>
          <td>{}</td>
          <td>{}</td>
          <td>{}</td>
        </tr>
",
            order.order_id,
            order
                .perm_id
                .map_or_else(|| "Not assigned".to_string(), |perm_id| perm_id.to_string()),
            order.side,
            escape(&order.symbol),
            order.price,
            order.filled_shares,
            order.remaining_shares,
            escape(&order.order_ref),
        );
        rows
    });
    format!(
        "\
<table>
      <thead>
        <tr>
          <th>Order ID</th>
          <th>Permanent ID</th>
          <th>Side</th>
          <th>Symbol</th>
          <th>Limit price</th>
          <th>Filled</th>
          <th>Remaining</th>
          <th>Reference</th>
        </tr>
      </thead>
      <tbody>
{rows}      </tbody>
    </table>",
    )
}

// Format a past time along with how long ago it was, to the second.
fn format_past_time(time: &ZonedDateTime, now: &ZonedDateTime) -> String {
    let elapsed = SignedDuration::from_secs(now.duration_since(time).as_secs());
    format!("{} ({elapsed:#} ago)", time.strftime(TIMESTAMP_FORMAT))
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
        Connection, ConnectionSource, OpenOrder, Status, escape, render, serve_on,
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

    // This source always reports the same connection details.
    struct FixedSource(Option<Connection>);

    // Report the fixed connection details.
    impl ConnectionSource for FixedSource {
        fn connection(&self) -> impl Future<Output = Option<Connection>> + Send {
            future::ready(self.0.clone())
        }
    }

    // Parse a time with a fixed offset, which needs no time zone database.
    fn time(text: &str) -> ZonedDateTime {
        text.parse().unwrap()
    }

    // Build a connection with one open order whose text needs escaping.
    fn example_connection() -> Connection {
        Connection {
            iteration_started_at: time("2026-12-12T10:00:00-05:00[-05:00]"),
            open_orders: vec![OpenOrder {
                order_id: 7_i32,
                perm_id: Some(42_i64),
                side: "buy".to_string(),
                symbol: "A<B>".to_string(),
                price: 123.4,
                filled_shares: 1.0,
                remaining_shares: 2.0,
                order_ref: "stockholm:\"x\"&'y'".to_string(),
            }],
        }
    }

    // Build the shared status for a server test.
    fn example_status(connection: Option<Connection>) -> Arc<Status<FixedSource>> {
        Arc::new(Status {
            started_at: time("2026-12-12T09:30:00-05:00[-05:00]"),
            source: FixedSource(connection),
        })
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
            Some(&example_connection()),
            &time("2026-12-12T10:32:03-05:00[-05:00]"),
        );

        // Confirm the times, their ages, and the escaped order row.
        assert!(html.contains("<dd>2026-12-12 09:30:00 -05:00 (1h 2m 3s ago)</dd>"));
        assert!(html.contains("<dd>2026-12-12 10:00:00 -05:00 (32m 3s ago)</dd>"));
        assert!(html.contains("<td>7</td>"));
        assert!(html.contains("<td>42</td>"));
        assert!(html.contains("<td>buy</td>"));
        assert!(html.contains("<td>A&lt;B&gt;</td>"));
        assert!(html.contains("<td>123.40</td>"));
        assert!(html.contains("<td>stockholm:&quot;x&quot;&amp;&#39;y&#39;</td>"));
    }

    #[test]
    fn render_unassigned_perm_id() {
        // Confirm an order without a permanent ID says so.
        let mut connection = example_connection();
        connection.open_orders[0].perm_id = None;
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, Some(&connection), &now);

        assert!(html.contains("<td>Not assigned</td>"));
    }

    #[test]
    fn render_without_orders() {
        // Confirm an empty order list is shown as such.
        let mut connection = example_connection();
        connection.open_orders.clear();
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, Some(&connection), &now);

        assert!(html.contains("<dd>2026-12-12 10:00:00 -05:00 (0s ago)</dd>"));
        assert!(html.contains("<p>None.</p>"));
        assert!(!html.contains("<table>"));
    }

    #[test]
    fn render_disconnected() {
        // Confirm the page says there's no connection instead of showing orders.
        let now = time("2026-12-12T10:00:00-05:00[-05:00]");
        let html = render(&now, None, &now);

        assert!(html.contains("<dd>Not connected</dd>"));
        assert!(html.contains("<p>Unknown while not connected.</p>"));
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
            example_status(Some(example_connection())),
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
                example_status(None),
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
        assert!(response.contains("<dd>Not connected</dd>"));
    }
}
