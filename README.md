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
  backtest  Backtest a trading strategy
  run       Run the trading bot (default)
  infer     Run inference with a trained neural network
  screen    Screen US common stocks for the biggest movers since the previous close
  train     Train a neural network on historical stock data
  help      Print this message or the help of the given subcommand(s)

Options:
  -v, --version                Print version
      --address <ADDRESS>      Address of the running TWS or IB Gateway API [default: 127.0.0.1:4001]
      --client-id <CLIENT_ID>  Client ID to use for the API connection [default: 100]
  -h, --help                   Print help
```

The `backtest`, `train`, and `infer` subcommands read [Massive](https://massive.com/) minute aggregates for US stocks. Each file covers one trading day for every ticker, and the subcommands select one ticker with `--symbol` (AAPL by default). Files can be plain `.csv` or gzip-compressed `.csv.gz`. Download them with the `download_data.rb` script, which uses the [AWS CLI](https://aws.amazon.com/cli/) with your Massive S3 credentials and skips weekends, market holidays, and days already downloaded:

```sh
./download_data.rb 2026-11-02 2026-12-04
```

The files go in `historical_data`, which Git ignores apart from the small example days in `historical_data/examples`. CI runs every data subcommand on those examples. They contain only AAPL and MSFT and were created with the `--tickers` option:

```sh
./download_data.rb --tickers AAPL,MSFT --output-directory historical_data/examples 2026-11-30 2026-12-04
```

You can evaluate the buy-and-hold, market-maker, market-maker grid-search, and neural-net strategies with the `backtest` subcommand. Run `stockholm backtest --help` for the available strategy parameters.

```sh
stockholm backtest --strategy buy-and-hold --data-paths historical_data/2026-12-*.csv.gz
stockholm backtest --strategy market-maker --data-paths historical_data/2026-12-*.csv.gz
stockholm backtest --strategy market-maker-grid --data-paths historical_data/2026-11-*.csv.gz
stockholm backtest --strategy neural-net --data-paths historical_data/2026-12-*.csv.gz
```

Use the `train` subcommand to train a forecasting model from separate training and validation datasets, then use `infer` to load the saved model and generate a prediction. Run either subcommand with `--help` for its data and configuration options.

```sh
stockholm train --training-paths historical_data/2026-11-*.csv.gz --validation-paths historical_data/2026-12-*.csv.gz
stockholm infer --input-path historical_data/2026-12-04.csv.gz
```

Use the `run` subcommand to trade a symbol with the live strategy:

```sh
stockholm run --symbol AAPL
```

Add `--dry-run` to log the orders and cancellations the bot would send without sending them. A dry run doesn't write the state file either, so it can run next to a live instance that uses a different `--client-id`.

While it runs, the bot serves a status page showing when it started and, while connected, when its current connection attempt started, the account metrics it tracks, positions, latest quotes, and open orders, along with when the last connection ended and the most recent connection error, as of when the page is loaded. It listens on `127.0.0.1:8000` by default, so it's only reachable from the same machine. Use `--web-address` to pick another address, e.g., for a dry run next to a live instance. If the address can't be bound, e.g., because its network interface isn't up yet, Stockholm keeps trading and retries every 5 seconds. To view the page of a bot on a remote server, forward the port over SSH and open `http://localhost:8000`:

```sh
ssh -L 8000:localhost:8000 user@server
```

IB Gateway can get stuck logged out, e.g., after too many two-factor authentication prompts go unanswered. To recover from that, pass `--gateway-restart-command` with a shell command that restarts the gateway, such as `systemctl restart ib-gateway`. Stockholm runs it with `sh -c` whenever it hasn't been connected to the gateway for `--gateway-restart-after` minutes (30 by default), counting from when it was last connected or from the last restart, whichever is later. The status page shows the last restart and whether the command succeeded.

```sh
stockholm run --symbol AAPL --dry-run
```

Use the `screen` subcommand to list the US common stocks on major exchanges, excluding ETFs, ADRs, and other funds and securities, that rose and fell the most since the previous close, using Interactive Brokers' market scanner. By default it lists five of each, among stocks priced at $10 or more with an average daily volume of at least 1,000,000 shares, so they're liquid, and with a 13-week implied volatility rank below 40, so their options aren't expensive for them. Stocks without listed options have no rank, so they never qualify. It also requires an average daily option volume of at least 10,000 contracts, so the options are liquid. Use `--count`, `--min-price`, `--min-average-volume`, `--max-iv-rank`, and `--min-average-option-volume` to change those. For each stock, it shows the last price, the previous close, the change, and today's volume, or the last recorded ones while the market is closed. If the trading bot is connected to the same gateway, give the screener a different `--client-id`.

```sh
stockholm --client-id 101 screen --count 10 --min-price 20
```

Add `--assess` to have an OpenAI model research the news behind each move on the web and judge whether the market overreacted, with an explanation and the sources it relied on. The assessments run at once after the lists are printed and take several minutes (about 8 with the default model and reasoning effort). They need an API key in the `OPENAI_API_KEY` environment variable. Use `--assessment-model` and `--assessment-reasoning-effort` to choose the model and how much it reasons. By default it uses `gpt-6.3-astra`, OpenAI's most capable model, at its highest reasoning effort, `max`.

```sh
OPENAI_API_KEY=... stockholm --client-id 101 screen --assess
```

You'll also need to start an Interactive Brokers Gateway that Stockholm can talk to. You can run that in a Docker container via the provided `run_ib_gateway.sh` script:

```sh
./run_ib_gateway.sh
```

The script expects the Interactive Brokers username to be in a file called `/etc/ib-gateway/ib-username`, and it looks for the password in `/etc/ib-gateway/ib-password`. The gateway's container runs as user 1000, so it needs to be able to read the password file. To keep the file private, give it to that user, e.g., with `sudo chown 1000:1000 /etc/ib-gateway/ib-password && sudo chmod 400 /etc/ib-gateway/ib-password`.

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

To run a screen with assessments by hand on the server, load the same file:

```sh
sudo sh -c 'set -a; . /etc/stockholm/environment; exec stockholm --client-id 101 screen --assess'
```
