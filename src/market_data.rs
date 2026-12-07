use csv::{ByteRecord, Position};
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use std::{
    error::Error,
    fmt::Display,
    fs::File,
    io::Read,
    path::Path,
    str::{self, FromStr},
};
use time::{OffsetDateTime, Time};
use time_tz::{OffsetDateTimeExt, timezones::db::america::NEW_YORK};

// Each Massive minute aggregate covers this many seconds.
pub const BAR_SECONDS: i64 = 60;

// Massive reports the start of each aggregate in nanoseconds.
const NANOSECONDS_PER_SECOND: i64 = 1_000_000_000;

// These Eastern times bound the unreliable early-morning trade-reporting window.
const UNRELIABLE_DATA_START_TIME: Time = match Time::from_hms(4, 0, 0) {
    Ok(time) => time,
    Err(_) => panic!("The unreliable data start time must be valid."),
};
const UNRELIABLE_DATA_END_TIME: Time = match Time::from_hms(4, 15, 0) {
    Ok(time) => time,
    Err(_) => panic!("The unreliable data end time must be valid."),
};

// This minute aggregate describes the trading in one ticker during one minute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    // The start of the minute as a Unix timestamp in seconds.
    pub timestamp: i64,

    // The first, highest, lowest, and last trade prices during the minute.
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,

    // The number of shares traded during the minute, which can be fractional.
    pub volume: f64,
}

// Load one ticker's reliable bars from each Massive minute-aggregates file in parallel, returning
// them in the order of the paths.
pub fn load_bars<P: AsRef<Path> + Sync>(
    paths: &[P],
    symbol: &str,
) -> Result<Vec<Vec<Bar>>, Box<dyn Error>> {
    Ok(paths
        .par_iter()
        .map(|path| load_file(path.as_ref(), symbol))
        .collect::<Result<Vec<_>, _>>()?)
}

// Load one ticker's reliable bars from one file, decompressing it when its name ends in `.gz`.
// Errors are strings so they can cross threads.
fn load_file(path: &Path, symbol: &str) -> Result<Vec<Bar>, String> {
    // Choose the decoder from the file name so plain and compressed downloads both work.
    let file =
        File::open(path).map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let reader: Box<dyn Read> = if path.extension().is_some_and(|extension| extension == "gz") {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };

    // Treat a file without the ticker as an error, since every caller needs its prices.
    let bars = parse_bars(reader, symbol)
        .map_err(|error| format!("failed to parse {}: {error}", path.display()))?;
    if bars.is_empty() {
        return Err(format!(
            "{} contains no reliable bars for {symbol}",
            path.display(),
        ));
    }

    Ok(bars)
}

// Parse one ticker's reliable bars from Massive minute-aggregates CSV data in chronological order.
fn parse_bars(reader: impl Read, symbol: &str) -> Result<Vec<Bar>, Box<dyn Error>> {
    // Locate the required columns by name so their order remains explicit.
    let mut reader = csv::Reader::from_reader(reader);
    let headers = reader.headers()?.clone();
    let column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| format!("the CSV file must contain a {name} column"))
    };
    let ticker_index = column("ticker")?;
    let timestamp_index = column("window_start")?;
    let open_index = column("open")?;
    let high_index = column("high")?;
    let low_index = column("low")?;
    let close_index = column("close")?;
    let volume_index = column("volume")?;

    // Compare raw tickers first so rows for other tickers are skipped without being decoded.
    let mut bars = Vec::new();
    let mut record = ByteRecord::new();
    while reader.read_byte_record(&mut record)? {
        if record.get(ticker_index) != Some(symbol.as_bytes()) {
            continue;
        }
        let line = record.position().map_or(0, Position::line);

        // Discard unreliable early trade reports before validating their prices.
        let window_start: i64 = parse_field(&record, timestamp_index, "window_start", line)?;
        let timestamp = window_start.div_euclid(NANOSECONDS_PER_SECOND);
        if is_unreliable_early_data(OffsetDateTime::from_unix_timestamp(timestamp)?) {
            continue;
        }

        // Require finite positive prices for every remaining bar.
        let price = |index, name| {
            let price: f64 = parse_field(&record, index, name, line)?;
            if !price.is_finite() || price <= 0.0_f64 {
                return Err(format!(
                    "{name} price on line {line} must be finite and positive",
                ));
            }
            Ok(price)
        };
        bars.push(Bar {
            timestamp,
            open: price(open_index, "open")?,
            high: price(high_index, "high")?,
            low: price(low_index, "low")?,
            close: price(close_index, "close")?,
            volume: parse_field(&record, volume_index, "volume", line)?,
        });
    }

    // Order bars by time rather than trusting the file's row order.
    bars.sort_by_key(|bar| bar.timestamp);
    Ok(bars)
}

// Parse one field of a record, naming its column and line in any error.
fn parse_field<T: FromStr>(
    record: &ByteRecord,
    index: usize,
    name: &str,
    line: u64,
) -> Result<T, String>
where
    T::Err: Display,
{
    let value = record
        .get(index)
        .ok_or_else(|| format!("missing {name} on line {line}"))?;
    str::from_utf8(value)
        .map_err(|error| format!("invalid {name} on line {line}: {error}"))?
        .parse()
        .map_err(|error| format!("invalid {name} on line {line}: {error}"))
}

// Identify trade reports that cannot be treated as contemporaneous fill opportunities.
fn is_unreliable_early_data(timestamp: OffsetDateTime) -> bool {
    let eastern_time = timestamp.to_timezone(NEW_YORK).time();

    eastern_time >= UNRELIABLE_DATA_START_TIME && eastern_time < UNRELIABLE_DATA_END_TIME
}

#[cfg(test)]
mod tests {
    use super::{Bar, is_unreliable_early_data, load_bars, parse_bars};
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;
    use tempfile::Builder;
    use time::OffsetDateTime;

    // This header matches Massive's minute-aggregates files.
    const HEADER: &str = "ticker,volume,open,close,high,low,window_start,transactions\n";

    #[test]
    fn parse_one_ticker_in_chronological_order() {
        // Keep only AAPL rows, convert nanoseconds to seconds, and sort the shuffled rows.
        let contents = format!(
            "{HEADER}{}{}{}",
            "AAPL,10,101,102,103,100,1796397060000000000,2\n",
            "MSFT,10,9,9,9,9,1796397000000000000,1\n",
            "AAPL,10,100,101,102,99,1796397000000000000,1\n",
        );

        assert_eq!(
            parse_bars(contents.as_bytes(), "AAPL").unwrap(),
            vec![
                Bar {
                    timestamp: 1_796_397_000,
                    open: 100.0,
                    high: 102.0,
                    low: 99.0,
                    close: 101.0,
                    volume: 10.0,
                },
                Bar {
                    timestamp: 1_796_397_060,
                    open: 101.0,
                    high: 103.0,
                    low: 100.0,
                    close: 102.0,
                    volume: 10.0,
                },
            ],
        );
    }

    #[test]
    fn exclude_early_data_across_eastern_time_offsets() {
        // Apply the same inclusive start and exclusive end in daylight and standard time.
        for start in [1_784_016_000_i64, 1_767_949_200_i64] {
            assert!(!is_unreliable_early_data(
                OffsetDateTime::from_unix_timestamp(start - 1).unwrap(),
            ));
            assert!(is_unreliable_early_data(
                OffsetDateTime::from_unix_timestamp(start).unwrap(),
            ));
            assert!(is_unreliable_early_data(
                OffsetDateTime::from_unix_timestamp(start + 899).unwrap(),
            ));
            assert!(!is_unreliable_early_data(
                OffsetDateTime::from_unix_timestamp(start + 900).unwrap(),
            ));
        }
    }

    #[test]
    fn discard_unreliable_rows_before_parsing_prices() {
        // Ignore malformed prices in the excluded window and retain the 4:15 a.m. boundary.
        let contents = format!(
            "{HEADER}{}{}",
            "AAPL,1,invalid,invalid,invalid,invalid,1784016000000000000,1\n",
            "AAPL,1,100,100,101,99,1784016900000000000,1\n",
        );

        let bars = parse_bars(contents.as_bytes(), "AAPL").unwrap();
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].timestamp, 1_784_016_900);
    }

    #[test]
    fn reject_invalid_prices_and_missing_columns() {
        // Report nonpositive prices and files that lack a required column.
        let nonpositive = format!("{HEADER}AAPL,1,0,100,100,100,1796397000000000000,1\n");
        let missing_column = "ticker,open,close,high,low\nAAPL,1,1,1,1\n";

        assert!(parse_bars(nonpositive.as_bytes(), "AAPL").is_err());
        assert!(parse_bars(missing_column.as_bytes(), "AAPL").is_err());
    }

    #[test]
    fn load_compressed_files_in_order_and_require_the_ticker() {
        // Write gzip-compressed files the way Massive distributes them, one minute apart.
        let files = [1_796_397_000_000_000_000_i64, 1_796_397_060_000_000_000_i64].map(|start| {
            let mut file = Builder::new().suffix(".csv.gz").tempfile().unwrap();
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            writeln!(encoder, "{HEADER}AAPL,1,100,100,101,99,{start},1").unwrap();
            file.write_all(&encoder.finish().unwrap()).unwrap();
            file
        });
        let paths = [files[1].path(), files[0].path()];

        // Decompress every file, keep the order of the paths, and reject a missing ticker.
        let timestamps = load_bars(&paths, "AAPL")
            .unwrap()
            .iter()
            .map(|bars| bars.iter().map(|bar| bar.timestamp).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(timestamps, vec![vec![1_796_397_060], vec![1_796_397_000]]);
        assert!(load_bars(&paths, "MSFT").is_err());
    }
}
