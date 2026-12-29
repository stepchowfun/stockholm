# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.5] - 2026-12-29

### Added

- The screen has a new `--min-option-price` option, which skips stocks whose call or put costs less than that. It's $3 by default, for the bot too, because fees and price increments take a bigger share of cheaper options. The bot may find only one stock to trade, or none, on days when the biggest movers all have cheap options.

## [0.5.4] - 2026-12-28

### Changed

- The bot trades both a call and a put on each stock its daily screen picks, instead of only the option that bets against the stock's move. Both need tight enough spreads. In replays of recent option quotes, this made the daily results steadier without clearly changing the average.
- The screen lists one gainer and one loser by default, instead of two of each, so the bot still trades four options with the same budget for each. It looks at as many candidates as before.

## [0.5.3] - 2026-12-28

### Added

- The bot estimates what each option it picks is worth, from the option's average price over the last 5 minutes and how far the stock has moved from its own average. The status page shows the estimate.

### Changed

- The bot buys an option only when it looks cheap. It bids halfway between the bid and the ask once the option is worth at least 1% more than that, and it cancels the bid when the option is worth less. Before, it always bid as much as the highest bid.
- The bot sells what it holds halfway between the bid and the ask, or for what the option is worth if that's more. It updates that price whenever it would change by at least 2%. Before, it asked for 3% more than it paid for 20 minutes and then sold at the ask, updated at most every 5 minutes. In replays of recent option quotes, the new rules for buying and selling lost about 70% less per day than the old ones, but they still lost money.
- The bot ignores its own order when it works out prices, so it doesn't chase itself, and it uses prices finer than nickels and dimes for options that are quoted in them.
- After an order for one option changes, the bot no longer waits to trade the others.

### Removed

- The bot no longer asks IBKR for the day's purchases when it connects, since what it paid no longer affects what it does.

## [0.5.2] - 2026-12-24

### Fixed

- The bot's budget no longer shrinks while it holds options. It's now based on the account's net liquidation value, which includes the value of those options, rather than on its equity with loan value, which doesn't. The status page shows the net liquidation value too.

## [0.5.1] - 2026-12-24

### Changed

- The bot sells what it bought for 3% more than it paid, rather than 5%, before it falls back to the ask 20 minutes later. In recent option quotes, 5% was rarely reached in that time.

## [0.5.0] - 2026-12-24

### Added

- The bot acts like a market maker in the options its daily screen picks. Until it's time to sell, it keeps an order at the bid to buy each one, and once a buy fills, it sells for 5% more than it paid. If that hasn't filled 20 minutes after the purchase, it sells at the ask instead, and then it buys again. The picks share 40% of the account's equity equally, and gainers and losers are treated alike. IBKR doesn't allow open orders on both sides of the same option, so the bot cancels the rest of a buy as soon as part of it fills.
- The bot learns today's purchases from IBKR when it connects, so it knows when it bought what it holds even after a restart.

### Changed

- The screen lists two gainers and two losers by default, rather than five of each, in one list. The status page also shows them in one table.
- The bot places orders as soon as it can, rather than at its next check, up to 5 minutes later. It still changes an order's price at most every 5 minutes. After an order is refused, it waits 5 minutes before it tries that option again.
- Sells are at the ask rather than the midpoint, except for recent purchases. Buys are at the bid.
- Options left from an earlier day are sold from when the market opens, rather than only before it closes.
- A dry run tracks the orders it would have placed, so it logs each one once. They never fill.

### Removed

- The bot no longer has an OpenAI model assess each move, so it doesn't need the `OPENAI_API_KEY` environment variable. The `--assess`, `--assessment-model`, and `--assessment-reasoning-effort` options of the `screen` subcommand are gone.
- The sample systemd service no longer reads `/etc/stockholm/environment`. If nothing else uses that file, it can be deleted, since it holds an API key.

## [0.4.10] - 2026-12-24

### Changed

- The bot starts selling 30 minutes before the market closes, which is usually 3:30 PM Eastern, rather than at 1:30 PM. The daily screen looks up that day's hours from IBKR, so the bot also sells in time on days when the market closes early. If no screen has succeeded that day since the bot started, it assumes the market closes at 4:00 PM.
- The status page shows when the bot starts selling on the day of the last successful screen.
- The model judges each move until the bot starts selling that day, rather than until 1:30 PM.
- The daily screen, and the `screen` subcommand with `--assess`, fail with an explanation on days without a regular session, such as holidays.

## [0.4.9] - 2026-12-22

### Changed

- The bot no longer runs the daily screen when it starts. It only runs it on weekdays from 10:30 AM to noon Eastern.

## [0.4.8] - 2026-12-21

### Changed

- The screen now takes a second snapshot of an option if the first has no bid or no ask, since IBKR can end a snapshot before they arrive.
- The log now says which expirations the screen drops for each stock and why. At the debug level, it also shows what IBKR sent for an option without a bid or an ask.

## [0.4.7] - 2026-12-21

### Changed

- The model that assesses each mover is now told what each confidence level means, to check when each source was published and take the current price from the bars, to keep what its sources report apart from what it infers, that its own knowledge of a company may be out of date, and to treat web pages as information rather than instructions.

## [0.4.6] - 2026-12-21

### Added

- The macOS and Linux installer now installs the manual page.

## [0.4.5] - 2026-12-19

### Added

- The log now records the OpenAI response ID of each assessment at the debug level, which OpenAI's API accepts to show the request and the response later. With `LOG_LEVEL=trace`, it also records the full request.

## [0.4.4] - 2026-12-19

### Added

- The model that assesses each mover now gets the company's name and its industry, category, and subcategory, as IBKR lists them, so its research doesn't confuse the stock with another use of the same ticker. The screen looks these up with one more IBKR request per mover.

## [0.4.3] - 2026-12-19

### Added

- The model that assesses each mover now gets the 5-minute bars of the stock's trading so far that day, along with SPY's prices and bars for the broader market. The screen fetches these from IBKR, one request per mover and one for SPY.

## [0.4.2] - 2026-12-18

### Changed

- The model judges whether a move will partly reverse by 1:30 PM Eastern, when the bot sells, rather than over the next two trading days, and its price target is for 1:30 PM. The screen's output and the status page now call it the price target rather than the two-day price target.

## [0.4.1] - 2026-12-17

### Fixed

- When an option's spread is too narrow to round the midpoint to a price inside it, a buy waits at the bid and a sell at the ask instead of crossing the spread. This happened on options that trade in pennies, whose spreads are often a single nickel.

## [0.4.0] - 2026-12-17

### Added

- The bot trades options on the picks of its daily screen. After a screen that finishes between 10:30 AM and noon Eastern, it buys the options that bet against the moves the model judged overreactions with medium or high confidence, unless the account already has option positions or open orders of the bot's. Each pick gets 20% of the account's equity with medium confidence and 40% with high confidence, all scaled down together to fit in 40%, and a pick whose option costs more than its share is skipped. At 1:30 PM Eastern, the bot cancels the buys still open and starts selling every option position in the account. Orders are limit orders at the midpoint of the option's bid and ask, moved every 5 minutes as the midpoint changes, and they last until the market closes that day.

### Removed

- Orders no longer expire. The bot used to cancel buys after 5 seconds and sells after 2 minutes; it now keeps its orders at the midpoint instead.
- The bot no longer keeps a state file, since it learns about its open orders from Interactive Brokers on each connection. A file left by an earlier version, such as `~/.local/share/stockholm/state.yml` on Linux, can be deleted.
- Orders no longer include the EARLY session, since options only trade during regular hours, so the bot no longer requires IB Gateway to support it.
- Remove the unused code for looking up contract IDs and computing buying power.
- The status page and the log no longer show the initial margin requirement, which nothing uses.

## [0.3.10] - 2026-12-16

### Changed

- Rename `--address` to `--ib-address` and `--client-id` to `--ib-client-id`, which makes it clear that they're for the connection to Interactive Brokers rather than, e.g., the status page. The old names no longer work.

## [0.3.9] - 2026-12-16

### Changed

- The status page shows times in the browser's time zone and locale, rather than in the server's time zone. Hovering over a time shows it in the server's time zone, as it appears in the logs. Without JavaScript, the page shows times as it did before.

## [0.3.8] - 2026-12-15

### Changed

- Assessments judge whether a move will partly reverse over the next two trading days, the longest the options strategy will hold a position, rather than only by the end of the session. They also consider events scheduled in that time. The closing price target is now a two-day price target: the price the model expects at the close two trading days later.

## [0.3.7] - 2026-12-15

### Changed

- The screener finds more stocks whose options have tight spreads. By default, it now allows an implied volatility rank of up to 80, rather than 40, and requires an average daily option volume of at least 50,000 contracts, rather than 10,000. The daily screen uses the same defaults.

## [0.3.6] - 2026-12-15

### Changed

- Reorganize each source file so constants come first, then types, then functions, with callers before the functions they call. Code kept for the options strategy but not used yet is now together at the end of its file. Nothing behaves differently.

## [0.3.5] - 2026-12-15

### Fixed

- A screen fails if Interactive Brokers doesn't answer a request about a stock, such as when a request times out or the connection is lost, so the bot retries the daily screen. Previously, the stock was skipped. If the connection was lost, so was every stock not yet checked, and the daily screen usually counted as a success with few or no stocks, so it wasn't run again that day. Stocks are still skipped when Interactive Brokers rejects a request about them.

## [0.3.4] - 2026-12-15

### Changed

- Reorganize what the bot keeps in memory for each connection. One type owns everything, including the background tasks, and holds the data shared with them and the status page: the record saved to disk and what Interactive Brokers reports. Each background task is held by a handle that cancels it when dropped. Behavior, the state file, and the command-line interface are unchanged.

## [0.3.3] - 2026-12-15

### Fixed

- The status page says "None" under "Assessments" when the last daily screen found no movers, like the other lists, instead of leaving the section blank.

## [0.3.2] - 2026-12-15

### Added

- The screener checks the bid-ask spread of the option that bets against each move, which is a put on a gainer or a call on a loser, 4 to 11 days from expiring and at about the stock's price. If several expirations qualify, it uses the one with the tightest spread. It skips stocks whose spread is over 10% of the midpoint, or that have no such option with a bid and an ask, and moves on to the next biggest movers, considering up to 3 times as many stocks as it was asked to list. Use `--max-option-spread` to change the maximum.
- The `screen` subcommand and the status page show each mover's option and its spread, and list the stocks skipped with why. Every spread checked is logged.

## [0.3.1] - 2026-12-14

### Changed

- Assessments give the model its role as instructions and the task, including the stock to assess, as input, instead of putting everything in the instructions.
- Assessments have the model list its sources and explain itself before it gives its closing price target, verdict, and confidence. Explanations may now contain Markdown, which is shown as is.

## [0.3.0] - 2026-12-13

### Changed

- The daily screen starts as soon as it's due, such as at 10:30 AM Eastern, instead of at the bot's next check, up to 5 minutes later. A failed screen is retried 5 minutes after it fails.
- The bot streams quotes for every contract the account holds instead of tick-by-tick quotes for one symbol, starting and stopping subscriptions as positions open and close. Quotes no longer expire after 30 seconds without an update.
- The status page shows each quote's bid, ask, spread, last price, and when it last updated, and names contracts by their local symbol, which tells options apart. Its positions table has a Quantity column instead of Shares, since options are counted in contracts.

### Removed

- The bot no longer runs the market-making strategy, so it no longer places or cancels orders or liquidates its position each afternoon. It still tracks the account's orders and positions and runs the daily screen. The `--symbol`, `--buying-power-buffer`, and `--initial-margin-requirement` options of the `run` subcommand are gone.
- Remove the `backtest`, `train`, and `infer` subcommands, along with the `download_data.rb` script and the example data.

## [0.2.78] - 2026-12-13

### Added

- The bot screens the market and assesses every mover once when it starts and each weekday between 10:30 AM and noon Eastern, retrying every 5 minutes until a screen succeeds with every assessment. The status page shows the latest results, whether a screen is in progress, and the last error, if there's been one.

### Changed

- The `run` subcommand now needs an OpenAI API key in the `OPENAI_API_KEY` environment variable.
- An assessment now times out after 15 minutes instead of 30.

## [0.2.77] - 2026-12-13

### Added

- Assessments now include the model's confidence in its verdict (low, medium, or high) and its target for the stock's closing price at the end of the regular session.

### Changed

- Assessments ask the model for a comprehensive explanation instead of one paragraph, covering the catalyst, how the move compares with the news, the stock's usual volatility, and its peers, and what the closing price target is based on.

## [0.2.76] - 2026-12-13

### Changed

- Assessments now reason at `high` effort by default instead of `max`, since ten assessments at once at `max` exceeded OpenAI's rate limit.
- Assessments no longer tell the model how many shares traded today, since that depends on the time of day the screen runs.

## [0.2.75] - 2026-12-13

### Added

- Add `--assess` to the `screen` subcommand, which has an OpenAI model research the news behind each move on the web and judge whether the market overreacted, with an explanation and its sources. It needs the `OPENAI_API_KEY` environment variable. Use `--assessment-model` and `--assessment-reasoning-effort` to choose the model and how much it reasons, `gpt-6.3-astra` at `max` by default.

### Changed

- `run_ib_gateway.sh` reads the Interactive Brokers credentials from `/etc/ib-gateway` instead of `$HOME`.
- The sample systemd service for Stockholm reads environment variables, such as `OPENAI_API_KEY`, from `/etc/stockholm/environment`, and won't start without that file.

## [0.2.74] - 2026-12-13

### Added

- Add `--max-iv-rank` to the `screen` subcommand, which limits the screen to stocks whose 13-week implied volatility rank, from 0 to 100, is below the given value (40 by default). Stocks without listed options have no rank, so they no longer qualify.
- Add `--min-average-option-volume` to the `screen` subcommand, which limits the screen to stocks whose options trade at least the given number of contracts a day on average (10,000 by default).

## [0.2.73] - 2026-12-13

### Added

- Add the `screen` subcommand, which lists the US common stocks on major exchanges (excluding ETFs, ADRs, and other funds and securities) that rose and fell the most since the previous close (five of each by default), among those priced at $10 or more with an average daily volume of at least 1,000,000 shares. Use `--count`, `--min-price`, and `--min-average-volume` to change those. It uses Interactive Brokers' market scanner, then snapshots each stock's market data to show its last price, previous close, change, and today's volume. While the market is closed, it shows the last recorded quotes. The same screen is available to the trading bot as a function.

## [0.2.72] - 2026-12-13

### Changed

- Move the code that restarts IB Gateway, including logging each attempt and showing it on the status page, out of the connection module and into the gateway watchdog module, which now owns the whole job. The connection history shown on the status page is renamed to make clear what it records. The status page now reads the trading state directly instead of a copy made for it. Behavior and the command-line interface are unchanged.

## [0.2.71] - 2026-12-13

### Changed

- The status page now says since when the bot has been connected to IB Gateway, timed from when the connection was made rather than from when the attempt to connect began. The connection loop records this alongside when the connection ended, and the status page reads both from the same connection history.

## [0.2.70] - 2026-12-13

### Changed

- Reorganize the code without changing what it does. Buy and sell orders are placed by one function, the market session and liquidation window live in one module shared by every subcommand, the command-line value checks are shared across subcommands, and the model and its input preparation are separate from the training loop. Some error messages for invalid command-line values are worded slightly differently.

## [0.2.69] - 2026-12-13

### Changed

- Move the code that keeps the connection to IB Gateway alive, including the reconnect loop, the gateway watchdog, and the connection history shown on the status page, into its own module, separate from the trading logic. Behavior and the command-line interface are unchanged.

## [0.2.68] - 2026-12-13

### Added

- Add `--gateway-restart-command` and `--gateway-restart-after` to the `run` subcommand. When the bot hasn't been connected to IB Gateway for that many minutes (30 by default), it runs the command to restart the gateway, e.g., after the gateway got stuck logged out because two-factor authentication prompts went unanswered. Each later restart waits another full interval. The status page shows the last restart and whether it succeeded, and the sample service definitions now pass a command that restarts the gateway's service.

### Changed

- Give up on a connection attempt to IB Gateway after one minute.

## [0.2.67] - 2026-12-13

### Changed

- Use one date and time library throughout instead of two. Market hours, order lifetimes, quote ages, and saved order times now use the same library as the logs and the status page, and the New York time zone is compiled into the program. Saved state keeps the same format.

## [0.2.66] - 2026-12-13

### Added

- Show the version and whether the bot is in dry-run mode on the status page, along with the spread of each two-sided quote and, for each open order, when it was created and when the bot last tried to cancel it.

### Changed

- Remove the contract ID column from the status page's positions and quotes tables, and drop the trailing period from the "None" shown for empty tables.

## [0.2.65] - 2026-12-12

### Added

- Show what the bot knows about its current connection on the status page: when the current run loop iteration started, the account's equity with loan value and initial margin requirement, its positions and the latest quotes with their symbols, and the bot's open orders, including their permanent IDs. The page also shows when the last connection ended and the most recent error that ended or prevented a connection. Each time on the page also says how long ago it was. The page has a small built-in stylesheet that follows the browser's light or dark preference. The page reads the bot's live state when it's loaded.

## [0.2.64] - 2026-12-12

### Changed

- Keep trying to bind the status page's address every 5 seconds instead of giving up after the first failure, so the page comes up once the address is available, e.g., when a network interface appears after Stockholm starts.

## [0.2.63] - 2026-12-12

### Added

- Serve a status page showing when the bot started. The `run` subcommand serves it at `http://127.0.0.1:8000` by default, and `--web-address` changes the address.

## [0.2.62] - 2026-12-10

### Fixed

- Skip order IDs at or below the bot's surviving open orders after connecting, so a restarted gateway no longer causes `Duplicate order id` rejections.

## [0.2.61] - 2026-12-07

### Changed

- Load market data files in parallel in the `backtest`, `train`, and `infer` subcommands.

## [0.2.60] - 2026-12-07

### Changed

- Change the default `--seed` of the `train` subcommand from 42 to 0.

## [0.2.59] - 2026-12-06

### Changed

- Fill minutes without trades with the previous close when building model inputs, instead of splitting each day's prices into separate series at those minutes.
- Treat quotes as stale after 30 seconds instead of 5 minutes, and receive quote updates that change only a size so a steady price doesn't look stale.

## [0.2.58] - 2026-12-06

### Added

- Add `download_data.rb`, which downloads daily files of minute aggregates from Massive.
- Add a `--symbol` option to the `backtest`, `train`, and `infer` subcommands.

### Changed

- Read market data from Massive's minute aggregates, which cover every ticker and can be gzip-compressed, instead of per-ticker CSVs of one-second bars. Models trained on one-second bars need to be retrained.
- Change the default `--symbol` from SOXL to AAPL.

### Removed

- Remove the bundled one-second SOXL data, keeping a few small example days of AAPL and MSFT data from Massive instead.
- Remove `plot_inference.rb`.

## [0.2.57] - 2026-12-06

### Removed

- Remove the `historical` subcommand.

## [0.2.56] - 2026-12-05

### Added

- Add a `--dry-run` flag to the `run` subcommand that logs the orders and cancellations the bot would send without sending them or writing the state file.

## [0.2.55] - 2026-12-05

### Changed

- Track positions and quotes by Interactive Brokers contract ID, in preparation for trading more than one instrument.

## [0.2.54] - 2026-12-04

### Changed

- Load the saved state and look up the traded instrument on each connection to Interactive Brokers, so no connection-specific details carry over from an earlier connection.

### Fixed

- Stop tracking orders that Interactive Brokers rejects or reports it doesn't have, and log why, instead of reserving buying power and shares for them and retrying their cancellation indefinitely.

## [0.2.53] - 2026-12-04

### Changed

- Update dependencies, including the Interactive Brokers API client.
- Leave the `volume`, `wap`, and `count` columns of historical CSVs empty when Interactive Brokers reports no value for them.
- Make orders eligible for the new EARLY session in place of the OVERNIGHT session, which Interactive Brokers retires on December 6, 2026.
- Log notices that Interactive Brokers sends about orders, positions, the account, and quotes.

### Fixed

- Reconnect and rebuild order, position, and account state when updates from Interactive Brokers are lost, instead of continuing with stale state or pruning orders that are still open.

## [0.2.52] - 2026-11-30

### Changed

- Update dependencies and development tooling.

### Fixed

- Sync the state file and model checkpoint files to disk before they replace the previous versions, and sync the directories involved, so a power loss or operating system crash can't leave them empty or partial or lose a saved open order.

## [0.2.51] - 2026-11-28

### Added

- Backtest the neural-net strategy with a saved model.
- Plot opening prices alongside the difference between upper- and lower-barrier probabilities with `plot_inference.rb`.

### Changed

- Train the forecasting model to predict which price barrier is reached first or whether neither is reached, and export timestamped probabilities for all three outcomes.
- Stream live tick-by-tick bid and ask quotes through SMART.
- Move the bundled historical CSVs to `historical_data` and rename the Interactive Brokers Gateway script to `run_ib_gateway.sh`.

### Fixed

- Match live positions, sell reservations, and liquidation orders by Interactive Brokers contract ID so different instruments with the same ticker stay separate.
- Export daily and longer historical bars with Unix timestamps in seconds.

## [0.2.50] - 2026-08-18

### Changed
- Lead each open-order status entry with its side.

## [0.2.49] - 2026-08-18

### Changed
- Include open-order details in the live control-loop status log.

## [0.2.48] - 2026-08-17

### Changed
- Tune live market-making to a 1% buy discount, 0.5% sell markup, 5-second buy lifetime, and 120-second sell lifetime.

## [0.2.47] - 2026-08-11

### Changed
- Include individual daily returns in market-maker backtest reports.

## [0.2.46] - 2026-08-11

### Changed
- Increase the default buying-power buffer from 10% to 20%.

## [0.2.45] - 2026-08-11

### Changed
- Tune live market-making to a 0.7% buy discount, 0.9% sell markup, 5-second buy lifetime, and 30-second sell lifetime.

## [0.2.44] - 2026-08-11

### Changed
- Tune live market-making to a 2% buy discount, 0.75% sell markup, 30-second buy lifetime, and 45-second sell lifetime.

## [0.2.43] - 2026-08-11

### Changed
- Extend live liquidation through 8:05 p.m. Eastern time and use a one-minute liquidation sell-order lifetime.

## [0.2.42] - 2026-08-09

### Changed
- Exclude unreliable 4:00–4:15 a.m. Eastern trade reports from every backtest strategy.
- Tune live market-making to a 10% buy discount, 3% sell markup, 86,400-second buy lifetime, and 14,400-second sell lifetime.

## [0.2.41] - 2026-08-09

### Changed
- Track live bid and ask timestamps and clear prices older than five minutes.

## [0.2.40] - 2026-08-09

### Changed
- Stream live tick-by-tick quotes from both the SMART and OVERNIGHT exchanges.

## [0.2.39] - 2026-08-09

### Changed
- Report whether the live control loop is in liquidation mode in its periodic status log.
- End the live liquidation window at 8 p.m. Eastern time so ordinary trading resumes with the overnight session.

## [0.2.38] - 2026-08-09

### Changed
- Coordinate persistent and connection-local live state through a shared asynchronous lock.

### Fixed
- Remove terminal orders from persistent state using their permanent Interactive Brokers identifier when connection-local details are unavailable.

## [0.2.37] - 2026-08-09

### Added
- Liquidate live positions from 3:45 p.m. through 9:30 a.m. Eastern time by canceling managed buy orders immediately, expiring managed sell orders every ten seconds, and offering unreserved shares at the ask.

## [0.2.36] - 2026-08-09

### Changed
- Parallelize market-maker grid searches across CPU cores.
- Tune live market-maker orders to a 3% buy discount, 1% sell markup, 30-second buy lifetime, and 300-second sell lifetime.

## [0.2.35] - 2026-08-09

### Changed
- Replace generic market-data and real-time-bar subscriptions with one tick-by-tick bid/ask stream.

## [0.2.34] - 2026-08-09

### Added
- Cancel expired live buy and sell orders, persist cancellation attempts, and retry unconfirmed cancellations every ten seconds.

## [0.2.33] - 2026-08-08

### Added
- Run the live market-maker strategy with discounted buy orders, marked-up sell orders, position tracking, and resource reservations.

## [0.2.32] - 2026-08-08

### Changed
- Reserve margin for the remaining value of open buy orders when calculating live buying power, and default the equity buffer to 10%.
- Use elapsed timestamps for backtest order expiration and liquidation windows.
- Simplify live-run state initialization, helper organization, and step logging.

## [0.2.31] - 2026-08-08

### Added
- Calculate live buying power from equity with loan value and initial margin, with configurable margin and reserve percentages.

### Changed
- Request the initial position snapshot once per connection instead of once per control-loop step.

## [0.2.30] - 2026-08-08

### Changed
- Key volatile open-order details by connection-specific order ID and apply status updates directly to managed orders.
- Reserve informational logging for step snapshots and submitted orders during live runs.

## [0.2.29] - 2026-08-08

### Changed
- Keep connection-specific order IDs and execution details in volatile state keyed by stable order references.
- Persist only stable order references, permanent IDs, and creation timestamps for managed orders.
- Clarify market-maker limit-order field names and live-run comments.

## [0.2.28] - 2026-08-08

### Changed
- Clear cached bid and ask prices when Interactive Brokers reports an unusable price.
- Format operational output with timestamps and log levels configurable through `LOG_LEVEL`.

## [0.2.27] - 2026-08-08

### Changed
- Reconcile persisted orders exactly with the open orders returned by Interactive Brokers.
- Describe Stockholm as a laboratory for algorithmic trading.

## [0.2.26] - 2026-08-08

### Added
- Track and print the funds available for opening new positions during live runs.

### Changed
- Match order status updates to managed orders exclusively by stable permanent IDs.

## [0.2.25] - 2026-08-07

### Added
- Log full, partial, and liquidation executions for individual market-maker backtests with source filenames and Unix timestamps.

## [0.2.24] - 2026-08-07

### Changed
- Reconcile open orders once per Interactive Brokers connection and rely on streaming updates thereafter.

## [0.2.23] - 2026-08-07

### Fixed
- Prefer stable permanent IDs when matching order status updates to persisted orders.

## [0.2.22] - 2026-08-07

### Added
- Persist and reconcile the open orders managed by Stockholm.

### Changed
- Load persisted run state once before reconnecting to Interactive Brokers.
- Organize concurrent live-run functions consistently.

## [0.2.21] - 2026-08-07

### Added
- Stream and log order updates during live runs.
- Provide reusable limit buy and sell helpers with extended and overnight session support.

### Changed
- Tag Stockholm orders with UUID references and list only Stockholm open orders.

## [0.2.20] - 2026-08-07

### Added
- Track and print the latest positive bid and ask prices during live runs.

### Changed
- Request open orders and positions concurrently.
- Separate completed grid-search progress from the winning configurations.

## [0.2.19] - 2026-08-07

### Changed
- Print human-readable market-maker reports with daily returns and complete configurations.

## [0.2.18] - 2026-08-07

### Added
- Calculate the market-maker Sharpe ratio from daily returns.
- Report separate market-maker grid winners for total return and Sharpe ratio.

### Changed
- Simulate market-maker backtests one day at a time and print the effective configuration.

## [0.2.17] - 2026-08-06

### Added
- Persist extensible run state in the platform-specific local data directory.
- Configure the share of account value available to market-maker buy orders and search it in grid backtests.

### Changed
- Report final account values from buy-and-hold and market-maker backtests.

## [0.2.16] - 2026-08-06

### Changed
- Simulate partial market-maker fills with a configurable per-bar share limit.

## [0.2.15] - 2026-08-06

### Added
- Backtest a configurable limit-order market-making strategy.
- Search a configurable grid of market-maker parameters for the most profitable combination with progress reporting.

### Changed
- Liquidate market-maker inventory during the final fifteen minutes of each trading day.

## [0.2.14] - 2026-08-06

### Added
- Backtest a buy-and-hold strategy over filename-ordered historical CSV files.
- Bundle example market data with training and validation splits.
- Run a single trained-model inference from a CSV price window with the `infer` subcommand.

## [0.2.13] - 2026-08-05

### Changed
- Report per-epoch training and validation RMSE in basis points.
- Validate short training inputs alongside the requested model window dimensions.

## [0.2.12] - 2026-08-04

### Changed
- Read opening prices for training and validation from separate groups of independent historical CSV files.
- Configure the training batch size, epoch count, learning rate, and random seed.

## [0.2.11] - 2026-08-04

### Added
- Train a Burn neural network on historical stock prices with configurable input and output window sizes.

## [0.2.10] - 2026-08-03

### Added
- Select the historical bar size with the `historical` subcommand's `--interval` option.

## [0.2.9] - 2026-08-03

### Added
- Select the live market data symbol with the run subcommand's `--symbol` option.

## [0.2.8] - 2026-08-03

### Added
- Stream real-time five-second bars from the SMART and OVERNIGHT venues alongside live market data in the run command.

## [0.2.7] - 2026-08-02

### Fixed
- Pad short historical data requests to Interactive Brokers' minimum supported duration.

## [0.2.6] - 2026-08-02

### Added
- Fetch historical one-second bars as CSV for an explicit datetime range.
- List current positions alongside open orders.

### Changed
- Prefix order and market data output to identify its source.
- Organize the run and historical commands into separate modules.

## [0.2.5] - 2026-07-31

### Added
- List open orders once per second while concurrently streaming real-time SOXL market data.

### Changed
- Reuse each Interactive Brokers connection until an order request or market data stream fails.

## [0.2.4] - 2026-07-29

### Fixed
- Propagate market data stream failures so the top-level loop reconnects.

## [0.2.3] - 2026-07-29

### Changed
- Stream real-time SOXL market data instead of periodically requesting AAPL snapshots.

## [0.2.2] - 2026-07-27

### Changed
- Propagate snapshot failures so the top-level loop reconnects after every attempt.

### Fixed
- Stop the IB Gateway container when its wrapper exits or starts a replacement instance.

## [0.2.1] - 2026-07-27

### Fixed
- Retry top-level application failures after a ten-second delay.

## [0.2.0] - 2026-07-27

### Changed
- Log an AAPL market data snapshot every minute and continue after individual snapshot failures.

## [0.1.0] - 2026-07-26

### Added
- Print the latest available delayed AAPL trade price from Interactive Brokers Gateway.
- Support custom Gateway addresses and API client IDs.

## [0.0.0] - 2026-07-25

### Added
- Initial project scaffold.
