# Stockholm

[![Build status](https://github.com/stepchowfun/stockholm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/stepchowfun/stockholm/actions?query=branch%3Amain)

*Stockholm* is a laboratory for algorithmic trading.

## Usage

Once Stockholm is [installed](#installation-instructions), you can run it from the command line as follows:

```sh
stockholm
```

Here are the supported command-line options:

```
Usage: stockholm [OPTIONS] [COMMAND]

Commands:
  run     Run the trading bot (default)
  screen  Screen US common stocks for the biggest movers since the previous close
  help    Print this message or the help of the given subcommand(s)

Options:
  -v, --version                      Print version
      --ib-address <IB_ADDRESS>      Address of the running TWS or IB Gateway API [default: 127.0.0.1:4001]
      --ib-client-id <IB_CLIENT_ID>  Client ID to use for the API connection [default: 100]
  -h, --help                         Print help
```

Use the `run` subcommand to start the trading bot, which tracks the account's orders and positions, streams quotes for every position and open order, and trades options on the picks of its daily screen:

```sh
stockholm run
```

While it runs, the bot serves a status page at `127.0.0.1:8000` by default. To view the page of a bot on a remote server, forward the port over SSH and open `http://localhost:8000`:

```sh
ssh -L 8000:localhost:8000 user@server
```

The bot also screens the market and assesses each mover, as `stockholm screen --assess` does, once when it starts and each weekday between 10:30 AM and noon Eastern, retrying every 5 minutes until a screen succeeds. The status page shows the latest results, whether a screen is in progress, and any errors. So the bot needs an API key in the `OPENAI_API_KEY` environment variable.

After a screen that finishes in that window, the bot buys the options that bet against the moves the model judged overreactions with medium or high confidence. Each pick gets 20% of the account's equity with medium confidence and 40% with high confidence, all scaled down together if they add up to more than 40%. The bot buys as many contracts as each pick's share affords and skips a pick if one contract costs more. It only buys if the account has no option positions and no open orders of its own, so it never buys twice in a day. At 1:30 PM Eastern, it cancels the buys still open and starts selling every option position in the account, so don't hold options of your own in an account the bot trades. Each order is a limit order at the midpoint of the option's bid and ask, which the bot moves every 5 minutes as the midpoint changes, and it lasts until the market closes that day. A position that doesn't sell by then is sold the next afternoon. Use `--dry-run` to log the orders instead of sending them.

Use the `screen` subcommand to list the biggest movers since the last market close.

```sh
stockholm screen
```

The screener skips stocks whose options have a wide bid-ask spread, so run it while the options market is open. Use `--max-option-spread` to set the widest spread to accept, as a percentage of the option's price.

The `--assess` flag tells the screener to have an OpenAI model research the news behind each move on the web and judge whether the market overreacted, so that the move is more likely to partly reverse than to continue by 1:30 PM Eastern, when the bot sells. Along with each mover's prices, the model gets the company's name and industry and the 5-minute bars of the stock's trading so far that day, along with SPY's prices and bars, to show how the broader market is moving. This feature needs an API key in the `OPENAI_API_KEY` environment variable.

```sh
OPENAI_API_KEY=... stockholm screen --assess
```

You'll also need to start an Interactive Brokers Gateway that Stockholm can talk to. You can run that in a Docker container via the provided `run_ib_gateway.sh` script:

```sh
./run_ib_gateway.sh
```

The script expects the Interactive Brokers username to be in a file called `/etc/ib-gateway/ib-username`, and it looks for the password in `/etc/ib-gateway/ib-password`. The gateway's container runs as user 1000, so that user needs to be able to read the password file. To keep the file private, give it to that user, e.g., with `sudo chown 1000:1000 /etc/ib-gateway/ib-password && sudo chmod 400 /etc/ib-gateway/ib-password`.

You probably want to run Stockholm and IB Gateway as daemons, e.g., with [launchd](https://www.launchd.info/) or [systemd](https://www.freedesktop.org/wiki/Software/systemd/). See the [Configuring your operating system to run Stockholm as a daemon](#configuring-your-operating-system-to-run-stockholm-as-a-daemon) section below for instructions.

For debugging, you can connect to the VNC server at `vnc://127.0.0.1:5900` using the default password `vnc_password`. In macOS, you can do this from Finder with Cmd+k.

Stockholm assumes a *US Equity and Options Add-On Streaming Bundle (NP)* market data subscription.

## Installation instructions

### Installation on macOS or Linux

If you're running macOS or Linux, you can install Stockholm with this command:

```sh
curl https://raw.githubusercontent.com/stepchowfun/stockholm/main/install.sh -LSfs | sh
```

The same command can be used again to update to the latest version.

If you prefer not to use this installation method, you can download the binary from the [latest release](https://github.com/stepchowfun/stockholm/releases/latest), make it executable (e.g., with `chmod`), and place it in some directory in your [`PATH`](https://en.wikipedia.org/wiki/PATH_\(variable\)) (e.g., `/usr/local/bin`).

### Installation on Windows

If you're running Windows, download the binary from the [latest release](https://github.com/stepchowfun/stockholm/releases/latest) and rename it to `stockholm` (or `stockholm.exe` if you have file extensions visible). Create a directory called `Stockholm` in your `%PROGRAMFILES%` directory (e.g., `C:\Program Files\Stockholm`), and place the renamed binary in there. Then, in the "Advanced" tab of the "System Properties" section of Control Panel, click on "Environment Variables..." and add the full path to the new `Stockholm` directory to the `PATH` variable under "System variables". Note that the `Program Files` directory might have a different name if Windows is configured for a language other than English.

To update an existing installation, simply replace the existing binary.

### Installation with Cargo

If you have [Cargo](https://doc.rust-lang.org/cargo/), you can install Stockholm as follows:

```sh
cargo install stockholm
```

You can run that command with `--force` to update an existing installation.

### Configuring your operating system to run Stockholm as a daemon

Stockholm depends on IB Gateway, so the repository provides sample service definitions for running both programs as daemons. Adjust the paths, arguments, and other settings in these files as needed before installing them. The Stockholm service definitions pass `--gateway-restart-command` with a command that restarts the gateway's service, which works because both services run as root.

We've found that IB Gateway requires a system with 2 GiB of memory. On a 1 GiB machine without swap, we observed that the kernel would occasionally kill the gateway. Stockholm itself requires a much smaller amount of memory (< 20 MiB).

#### Creating launchd services on macOS

On macOS, [launchd](https://www.launchd.info/) can be used to run Stockholm and IB Gateway as daemons. Copy [`local.stockholm.plist`](service_configs/local.stockholm.plist) and [`local.ib-gateway.plist`](service_configs/local.ib-gateway.plist) from the `service_configs` directory to `/Library/LaunchDaemons/`, copy [`run_ib_gateway.sh`](run_ib_gateway.sh) to `/usr/local/bin/`, and make sure all three files are owned by root.

Run the following commands to start the services:

```sh
sudo launchctl load /Library/LaunchDaemons/local.ib-gateway.plist
sudo launchctl load /Library/LaunchDaemons/local.stockholm.plist
```

You can view the logs with `tail -F /var/log/ib-gateway.log /var/log/stockholm.log`.

launchd can't read an environment file, so to give Stockholm the `OPENAI_API_KEY` that assessments need, add it to the `EnvironmentVariables` of the installed `local.stockholm.plist`, and make that file readable only by root.

#### Creating systemd services on Linux

On most Linux distributions, [systemd](https://www.freedesktop.org/wiki/Software/systemd/) can be used to run Stockholm and IB Gateway as daemons. Copy [`stockholm.service`](service_configs/stockholm.service) and [`ib-gateway.service`](service_configs/ib-gateway.service) from the `service_configs` directory to `/etc/systemd/system/`, copy [`run_ib_gateway.sh`](run_ib_gateway.sh) to `/usr/local/bin/`, and make sure all three files are owned by root.

The Stockholm service reads environment variables, such as the `OPENAI_API_KEY` that assessments need, from `/etc/stockholm/environment`, and it won't start without that file. Create it so that only root can read it:

```sh
sudo install -d -m 700 /etc/stockholm
sudo sh -c 'umask 077; printf "OPENAI_API_KEY=%s\n" "sk-..." > /etc/stockholm/environment'
```

Run `sudo systemctl enable ib-gateway stockholm --now` to enable and start the services. You can view the logs with `sudo journalctl --follow --unit ib-gateway --unit stockholm`.
