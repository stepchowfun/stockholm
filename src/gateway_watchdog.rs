use crate::{count::count, web};
use jiff::ZonedDateTime;
use log::{error, info, warn};
use std::{future, process::Stdio, time::Duration};
use tokio::{
    process::Command,
    sync::watch,
    time::{self, Instant},
};

// A restart command that hasn't finished after this long is stopped and counted as a failure.
const COMMAND_TIMEOUT: Duration = Duration::from_mins(5);

// Restart IB Gateway with `command` whenever the bot goes `restart_after_minutes` without a
// connection to it, logging each attempt and showing the latest on the status page. The channel
// says since when the bot hasn't been connected, or holds `None` while it's connected.
pub async fn run(
    command: String,
    restart_after_minutes: u64,
    disconnected_since: watch::Receiver<Option<Instant>>,
    history: watch::Sender<web::ConnectionHistory>,
) {
    schedule(
        Duration::from_mins(restart_after_minutes),
        disconnected_since,
        || restart(&command, restart_after_minutes, &history),
    )
    .await;
}

// Call `restart` whenever the bot has gone `restart_after` without a connection to IB Gateway,
// counting from when it was last connected or from the last restart, whichever is later. The
// channel says since when the bot hasn't been connected, or holds `None` while it's connected.
async fn schedule<F: Future<Output = ()>>(
    restart_after: Duration,
    mut disconnected_since: watch::Receiver<Option<Instant>>,
    mut restart: impl FnMut() -> F,
) {
    // Remember the last restart so the next one waits a full interval after it.
    let mut last_restart = None::<Instant>;

    loop {
        // Work out when to restart, if the bot isn't connected.
        let deadline = (*disconnected_since.borrow_and_update()).map(|since| {
            last_restart.map_or(since, |restarted| restarted.max(since)) + restart_after
        });

        // Restart at the deadline unless the connection changes first. The channel closes only
        // when the bot shuts down.
        tokio::select! {
            () = async {
                match deadline {
                    Some(deadline) => time::sleep_until(deadline).await,
                    None => future::pending().await,
                }
            } => {
                restart().await;
                last_restart = Some(Instant::now());
            }
            changed = disconnected_since.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
    }
}

// Restart IB Gateway with `command` after `restart_after_minutes` without a connection, logging how
// it went and showing the attempt on the status page.
async fn restart(
    command: &str,
    restart_after_minutes: u64,
    history: &watch::Sender<web::ConnectionHistory>,
) {
    // Run the command, and log how it went.
    warn!(
        "Not connected to Interactive Brokers Gateway for at least {}. Restarting it with \
        `{command}`.",
        count(
            usize::try_from(restart_after_minutes).unwrap_or(usize::MAX),
            "minute",
        ),
    );
    let result = run_restart_command(command).await;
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
}

// Run a shell command that restarts IB Gateway, explaining what went wrong if it fails.
async fn run_restart_command(command: &str) -> Result<(), String> {
    // Run the command without input, and stop it if it hangs.
    let output = time::timeout(
        COMMAND_TIMEOUT,
        Command::new("sh")
            .args(["-c", command])
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| format!("Timed out after {} minutes", COMMAND_TIMEOUT.as_secs() / 60))?
    .map_err(|error| format!("Unable to run the command: {error}"))?;

    // Report the exit status and whatever the command said on standard error if it failed.
    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stderr = stderr.trim();
        Err(if stderr.is_empty() {
            output.status.to_string()
        } else {
            format!("{}: {stderr}", output.status)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::schedule;
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };
    use tokio::{
        sync::watch,
        task,
        time::{self, Instant},
    };

    // This is how long the bot must go without a connection in these tests.
    const RESTART_AFTER: Duration = Duration::from_mins(30);

    // Let the watchdog run until it's waiting again.
    async fn settle() {
        for _ in 0_i32..10_i32 {
            task::yield_now().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn restarts_after_interval_without_connection() {
        // Start disconnected, counting restarts.
        let (_sender, receiver) = watch::channel(Some(Instant::now()));
        let restarts = AtomicUsize::new(0);
        let watchdog = schedule(RESTART_AFTER, receiver, || async {
            restarts.fetch_add(1, Ordering::SeqCst);
        });

        // Run the watchdog alongside the test's timeline.
        tokio::select! {
            () = watchdog => panic!("The watchdog stopped."),
            () = async {
                // Confirm nothing happens just before the interval is up.
                time::sleep(RESTART_AFTER.saturating_sub(Duration::from_secs(1))).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 0);

                // Confirm the restart happens once the interval is up.
                time::sleep(Duration::from_secs(2)).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 1);

                // Confirm the next restart waits a full interval after the first.
                time::sleep(RESTART_AFTER.saturating_sub(Duration::from_secs(2))).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 1);
                time::sleep(Duration::from_secs(2)).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 2);
            } => {}
        }
    }

    #[tokio::test(start_paused = true)]
    async fn connection_postpones_restart() {
        // Start disconnected, counting restarts.
        let (sender, receiver) = watch::channel(Some(Instant::now()));
        let restarts = AtomicUsize::new(0);
        let watchdog = schedule(RESTART_AFTER, receiver, || async {
            restarts.fetch_add(1, Ordering::SeqCst);
        });

        // Run the watchdog alongside the test's timeline.
        tokio::select! {
            () = watchdog => panic!("The watchdog stopped."),
            () = async {
                // Connect shortly before the interval is up, and stay connected well past it.
                time::sleep(RESTART_AFTER.saturating_sub(Duration::from_mins(1))).await;
                sender.send_replace(None);
                time::sleep(RESTART_AFTER * 2).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 0);

                // Disconnect, and confirm the restart waits a full interval from then.
                sender.send_replace(Some(Instant::now()));
                time::sleep(RESTART_AFTER.saturating_sub(Duration::from_secs(1))).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 0);
                time::sleep(Duration::from_secs(2)).await;
                settle().await;
                assert_eq!(restarts.load(Ordering::SeqCst), 1);
            } => {}
        }
    }

    #[tokio::test]
    async fn stops_when_channel_closes() {
        // Confirm the watchdog returns once the bot drops its side of the channel.
        let (sender, receiver) = watch::channel(None);
        drop(sender);
        schedule(RESTART_AFTER, receiver, || async {}).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn restart_command_outcomes() {
        // Confirm success, a failure with an error message, and a failure without one.
        assert_eq!(super::run_restart_command("true").await, Ok(()));
        assert_eq!(
            super::run_restart_command("echo 'Unit not found.' >&2; exit 5").await,
            Err("exit status: 5: Unit not found.".to_string()),
        );
        assert_eq!(
            super::run_restart_command("exit 1").await,
            Err("exit status: 1".to_string()),
        );
    }
}
