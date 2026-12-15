use crate::{gateway_watchdog, web};
use clap::Args as ClapArgs;
use ibapi::Client;
use jiff::ZonedDateTime;
use log::error;
use std::{error::Error, sync::Arc};
use tokio::{
    sync::watch,
    time::{self, Duration, Instant},
};

// These constants pace connection attempts and restarts of IB Gateway.
pub const CONNECT_TIMEOUT: Duration = Duration::from_mins(1);
const RETRY_DELAY: Duration = Duration::from_secs(10);
const DEFAULT_GATEWAY_RESTART_AFTER_MINUTES: u64 = 30;

// These arguments configure how the bot recovers when it can't connect to IB Gateway. They're
// flattened into the run arguments, so they don't get an argument group of their own, which would
// clash with that struct's group, also named `Args`.
#[derive(ClapArgs)]
#[group(skip)]
pub struct Args {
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

// Supply the same defaults when the run subcommand is omitted.
impl Default for Args {
    fn default() -> Self {
        Self {
            gateway_restart_command: None,
            gateway_restart_after: DEFAULT_GATEWAY_RESTART_AFTER_MINUTES,
        }
    }
}

// Connect to the configured TWS or IB Gateway instance and run `session` on each connection, and
// try again after a delay whenever the connection fails or the session ends. Record what happens in
// `history` for the status page. The client is shared so the session can hand it to background
// tasks.
pub async fn run(
    address: &str,
    client_id: i32,
    args: &Args,
    history: watch::Sender<web::ConnectionHistory>,
    mut session: impl AsyncFnMut(&Arc<Client>) -> Result<(), Box<dyn Error>>,
) -> ! {
    // Say since when the bot hasn't been connected to the gateway, or `None` while it is, and
    // restart the gateway if configured to when that goes on for too long.
    let (disconnected_since, disconnected_since_receiver) = watch::channel(Some(Instant::now()));
    if let Some(command) = &args.gateway_restart_command {
        tokio::spawn(gateway_watchdog::run(
            command.clone(),
            args.gateway_restart_after,
            disconnected_since_receiver,
            history.clone(),
        ));
    }

    // Restart the session after a delay whenever it ends.
    loop {
        // Connect for this attempt, and run the session until the connection ends, recording when
        // the connection was made and when it ended for the status page and the gateway watchdog.
        let error = match time::timeout(CONNECT_TIMEOUT, Client::connect(address, client_id)).await
        {
            Ok(Ok(client)) => {
                disconnected_since.send_replace(None);
                history.send_modify(|history| {
                    history.connected_at = Some(ZonedDateTime::now());
                });
                let result = session(&Arc::new(client)).await;
                disconnected_since.send_replace(Some(Instant::now()));
                history.send_modify(|history| {
                    history.disconnected_at = Some(ZonedDateTime::now());
                });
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
            history.send_modify(|history| {
                history.last_error = Some(web::Failure {
                    at: ZonedDateTime::now(),
                    reason,
                });
            });
        }

        time::sleep(RETRY_DELAY).await;
    }
}

// Say whether an error means the connection to IB Gateway is gone, so every other request on it
// fails too, rather than that one request failed.
pub fn is_lost(error: &ibapi::Error) -> bool {
    error.is_connection_lost()
        || matches!(
            error,
            ibapi::Error::ConnectionFailed | ibapi::Error::Shutdown,
        )
}

#[cfg(test)]
mod tests {
    use super::{Args, is_lost};
    use clap::Parser;

    // This parser exposes the connection arguments for focused tests.
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn default_gateway_restart_flags() {
        // Confirm the gateway isn't restarted unless asked, and the interval's default.
        let cli = TestCli::try_parse_from(["run"]).unwrap();

        assert!(cli.args.gateway_restart_command.is_none());
        assert_eq!(cli.args.gateway_restart_after, 30);
    }

    #[test]
    fn tell_lost_connections_from_failed_requests() {
        // Confirm the errors seen while the connection drops, and after the client gives up on it,
        // count as lost, but not one request timing out.
        assert!(is_lost(&ibapi::Error::ConnectionReset));
        assert!(is_lost(&ibapi::Error::Reconnecting));
        assert!(is_lost(&ibapi::Error::ConnectionFailed));
        assert!(!is_lost(&ibapi::Error::Timeout));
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
}
