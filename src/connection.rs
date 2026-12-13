use crate::{count::count, gateway_watchdog, web};
use clap::Args as ClapArgs;
use ibapi::Client;
use jiff::ZonedDateTime;
use log::{error, info, warn};
use std::error::Error;
use tokio::{
    sync::watch,
    time::{self, Duration, Instant},
};

// These constants pace connection attempts and restarts of IB Gateway.
const RETRY_DELAY: Duration = Duration::from_secs(10);
const CONNECT_TIMEOUT: Duration = Duration::from_mins(1);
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

// This is what the status page can see of the bot's past connections to Interactive Brokers.
#[derive(Clone, Default)]
pub struct History {
    // When the most recent connection ended, if any has
    pub disconnected_at: Option<ZonedDateTime>,

    // The most recent error that ended a connection or prevented one, if any
    pub last_error: Option<web::Failure>,

    // The most recent attempt to restart IB Gateway, if any
    pub last_gateway_restart: Option<web::GatewayRestart>,
}

// Connect to the configured TWS or IB Gateway instance and run `session` on each connection, and
// try again after a delay whenever the connection fails or the session ends. The session gets the
// time its attempt started. Record what happens in `history` for the status page.
pub async fn run(
    address: &str,
    client_id: i32,
    args: &Args,
    history: watch::Sender<History>,
    mut session: impl AsyncFnMut(&Client, ZonedDateTime) -> Result<(), Box<dyn Error>>,
) -> ! {
    // Say since when the bot hasn't been connected to the gateway, or `None` while it is, and
    // restart the gateway if configured to when that goes on for too long.
    let (disconnected_since, disconnected_since_receiver) = watch::channel(Some(Instant::now()));
    if let Some(command) = &args.gateway_restart_command {
        tokio::spawn(watch_gateway(
            command.clone(),
            args.gateway_restart_after,
            disconnected_since_receiver,
            history.clone(),
        ));
    }

    // Restart the session after a delay whenever it ends.
    loop {
        // Connect for this attempt, and run the session until the connection ends, recording when
        // it did for the status page and the gateway watchdog.
        let iteration_started_at = ZonedDateTime::now();
        let error = match time::timeout(CONNECT_TIMEOUT, Client::connect(address, client_id)).await
        {
            Ok(Ok(client)) => {
                disconnected_since.send_replace(None);
                let result = session(&client, iteration_started_at).await;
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

// Restart IB Gateway with the given command whenever the bot goes `restart_after_minutes` without a
// connection to it, logging each attempt and showing the latest on the status page.
async fn watch_gateway(
    command: String,
    restart_after_minutes: u64,
    disconnected_since: watch::Receiver<Option<Instant>>,
    history: watch::Sender<History>,
) {
    let (command, history) = (&command, &history);
    gateway_watchdog::run(
        Duration::from_mins(restart_after_minutes),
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
            history.send_modify(|history| {
                history.last_gateway_restart = Some(web::GatewayRestart {
                    at: ZonedDateTime::now(),
                    error: result.err(),
                });
            });
        },
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::Args;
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
