use crate::TIMESTAMP_FORMAT;
use axum::{Router, extract::State, response::Html, routing::get};
use jiff::ZonedDateTime;
use log::{error, info};
use std::{io, sync::Arc};
use tokio::net::TcpListener;

// This information about the running process is shown on the status page.
pub struct Status {
    // When the process started.
    pub started_at: ZonedDateTime,
}

// Serve the status page, logging failures rather than returning them so trading is unaffected.
pub async fn serve(address: String, status: Status) {
    if let Err(error) = bind_and_serve(&address, status).await {
        error!("Unable to serve the status page at {address}. Details: {error}");
    }
}

// Bind to the address and serve the status page on it.
async fn bind_and_serve(address: &str, status: Status) -> io::Result<()> {
    let listener = TcpListener::bind(address).await?;
    info!(
        "Serving the status page at http://{}.",
        listener.local_addr()?,
    );
    serve_on(listener, status).await
}

// Serve the status page on a bound listener.
async fn serve_on(listener: TcpListener, status: Status) -> io::Result<()> {
    let router = Router::new()
        .route("/", get(status_page))
        .with_state(Arc::new(status));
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
    use super::{Status, render, serve_on};
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
    };
    use tokio::net::TcpListener;

    // Build a status with a fixed start time.
    fn example_status() -> Status {
        Status {
            started_at: "2026-12-12T09:30:00-05:00[America/New_York]"
                .parse()
                .unwrap(),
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
        tokio::spawn(serve_on(listener, example_status()));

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
}
