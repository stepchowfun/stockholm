use crate::TIMESTAMP_FORMAT;
use axum::{Router, extract::State, response::Html, routing::get};
use jiff::ZonedDateTime;
use log::{error, info};
use std::{io, sync::Arc};
use tokio::{net::TcpListener, time::Duration};

// This delay separates attempts to bind the status page address.
const BIND_RETRY_DELAY: Duration = Duration::from_secs(5);

// This information about the running process is shown on the status page.
pub struct Status {
    // When the process started.
    pub started_at: ZonedDateTime,
}

// Serve the status page, retrying instead of failing so trading is unaffected and the page comes up
// once the address can be bound, e.g., after a network interface appears at boot.
pub async fn serve(address: String, status: Status) {
    serve_with_retries(&address, Arc::new(status), BIND_RETRY_DELAY).await;
}

// Bind and serve in a loop, logging only the first failure of each run of failed attempts.
async fn serve_with_retries(address: &str, status: Arc<Status>, retry_delay: Duration) {
    let mut failing = false;
    loop {
        match TcpListener::bind(address).await {
            Ok(listener) => {
                info!("Serving the status page at http://{address}.");
                failing = false;
                if let Err(error) = serve_on(listener, status.clone()).await {
                    error!("The status page at {address} stopped. Details: {error}");
                }
            }
            Err(error) => {
                if !failing {
                    error!(
                        "Unable to serve the status page at {address}. Retrying every {} seconds. \
                         Details: {error}",
                        retry_delay.as_secs(),
                    );
                    failing = true;
                }
            }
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

// Respond with the status page.
async fn status_page(State(status): State<Arc<Status>>) -> Html<String> {
    Html(render(&status))
}

// Build the HTML for the status page.
fn render(status: &Status) -> String {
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
    </dl>
  </body>
</html>
",
        status.started_at.strftime(TIMESTAMP_FORMAT),
    )
}

#[cfg(test)]
mod tests {
    use super::{Status, render, serve_on, serve_with_retries};
    use std::{
        io::{Read, Write},
        net::{self, SocketAddr, TcpStream},
        sync::Arc,
        thread,
    };
    use tokio::{net::TcpListener, time::Duration};

    // Build a status with a fixed start time.
    fn example_status() -> Status {
        Status {
            started_at: "2026-12-12T09:30:00-05:00[-05:00]".parse().unwrap(),
        }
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
    fn render_start_time() {
        // Confirm the page shows the start time in the log timestamp format.
        let html = render(&example_status());

        assert!(html.contains("<dd>2026-12-12 09:30:00 -05:00</dd>"));
    }

    #[tokio::test]
    async fn serve_status_page() {
        // Serve the page on an ephemeral port.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(serve_on(listener, Arc::new(example_status())));

        // Confirm the root path serves the page and other paths are not found.
        let (root, missing) = tokio::task::spawn_blocking(move || {
            (request(address, "/"), request(address, "/missing"))
        })
        .await
        .unwrap();

        assert!(root.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(root.contains("content-type: text/html; charset=utf-8\r\n"));
        assert!(root.contains("2026-12-12 09:30:00 -05:00"));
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
                Arc::new(example_status()),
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
    }
}
