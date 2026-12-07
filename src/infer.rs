use crate::{
    DEFAULT_SYMBOL,
    market_data::load_bars,
    train::{BATCH_SIZE, HORIZONS, INPUTS, ModelConfig, OUTPUTS, log_returns, price_series},
};
use burn::prelude::*;
use clap::Args as ClapArgs;
use std::{array, error::Error, fs, path::PathBuf, slice};

// These predicted log returns cover each horizon in `HORIZONS`, in order.
pub type PredictedReturns = [f32; OUTPUTS];

// This predictor retains one loaded model for repeated inference calls.
pub struct Predictor {
    model: crate::train::Model,
    config: ModelConfig,
    device: Device,
}

impl Predictor {
    // Load and validate one saved model and its normalization configuration.
    pub fn load(model_directory: &std::path::Path) -> Result<Self, Box<dyn Error>> {
        let config = ModelConfig::load(model_directory.join("model.json"))?;
        let valid_deviation = |deviation: f32| deviation.is_finite() && deviation > f32::EPSILON;
        if !config.return_mean.is_finite()
            || !valid_deviation(config.return_deviation)
            || !config.target_deviations.into_iter().all(valid_deviation)
        {
            return Err("model configuration contains invalid normalization values".into());
        }

        // Restore model parameters once so callers can evaluate many rolling windows cheaply.
        let device = Device::flex();
        let model = config
            .init(&device)
            .try_load_file(model_directory.join("model.bpk"))?;
        Ok(Self {
            model,
            config,
            device,
        })
    }

    // Predict the returns after every complete window of a price series. Element `i` covers the
    // window ending at `prices[i + INPUTS]`.
    pub fn predict_series(&self, prices: &[f32]) -> Result<Vec<PredictedReturns>, Box<dyn Error>> {
        let window_count = prices.len().saturating_sub(INPUTS);
        let mut predictions = Vec::with_capacity(window_count);
        for batch_start in (0..window_count).step_by(BATCH_SIZE) {
            // Normalize returns exactly as they were normalized during training.
            let batch_end = (batch_start + BATCH_SIZE).min(window_count);
            let mut normalized = Vec::with_capacity((batch_end - batch_start) * INPUTS);
            for index in batch_start..batch_end {
                normalized.extend(
                    log_returns(&prices[index..=index + INPUTS])
                        .into_iter()
                        .map(|value| {
                            (value - self.config.return_mean) / self.config.return_deviation
                        }),
                );
            }

            // Convert the normalized outputs back into log returns.
            let inputs = Tensor::<1>::from_floats(normalized.as_slice(), &self.device)
                .reshape([batch_end - batch_start, INPUTS]);
            let outputs = self.model.forward(inputs).into_data().try_to_vec::<f32>()?;
            predictions.extend(outputs.as_chunks::<OUTPUTS>().0.iter().map(|normalized| {
                array::from_fn(|index| normalized[index] * self.config.target_deviations[index])
            }));
        }

        Ok(predictions)
    }
}

// These arguments configure inference over a historical price series.
#[derive(ClapArgs)]
pub struct Args {
    /// Directory containing the trained model and its configuration.
    #[arg(long, default_value = "model")]
    model_directory: PathBuf,

    /// Massive minute-aggregate file whose latest day contains an input window.
    #[arg(long, default_value = "historical_data/examples/2026-12-04.csv.gz")]
    input_path: PathBuf,

    /// Ticker whose prices are evaluated.
    #[arg(long, default_value = DEFAULT_SYMBOL)]
    symbol: String,

    /// CSV file where timestamped predicted log returns will be saved.
    #[arg(long, default_value = "inference/inference-output.csv")]
    output_path: PathBuf,
}

// Load a trained model and save a prediction for every complete input window.
pub fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    // Load the architecture and normalization values saved by the train subcommand.
    let predictor = Predictor::load(&args.model_directory)?;

    // Take the latest day's regular-session series with each price attached to its timestamp.
    let bars = load_bars(slice::from_ref(&args.input_path), &args.symbol)?
        .pop()
        .ok_or("the input file must produce bars")?;
    let series = price_series(&bars)?;
    let series = series
        .last()
        .ok_or("the file contains no regular-session price data for the ticker")?;
    let prices = series.iter().map(|price| price.price).collect::<Vec<_>>();
    if prices.len() <= INPUTS {
        return Err(format!("inference requires at least {} prices", INPUTS + 1).into());
    }
    let predictions = predictor.predict_series(&prices)?;

    // Prepare the output destination, with one column per horizon.
    if let Some(parent) = args.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut writer = csv::Writer::from_path(&args.output_path)?;
    writer.write_record(
        ["timestamp".to_string()]
            .into_iter()
            .chain(HORIZONS.map(|horizon| format!("log_return_{horizon}m"))),
    )?;

    // Pair each prediction with the timestamp ending its input window.
    for (price, returns) in series[INPUTS..].iter().zip(&predictions) {
        writer.write_record(
            [price.timestamp.to_string()]
                .into_iter()
                .chain(returns.map(|value| value.to_string())),
        )?;
    }
    writer.flush()?;

    // Report the generated artifact without mixing it into the CSV itself.
    println!("Saved predictions to {}.", args.output_path.display());

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{Cli, Subcommand};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn parse_infer_subcommand() {
        // Confirm inference supplies conventional model, input, and output paths by default.
        let cli = Cli::try_parse_from(["stockholm", "infer"]).unwrap();

        let Some(Subcommand::Infer(args)) = cli.command else {
            panic!("expected infer subcommand");
        };
        assert_eq!(args.model_directory, PathBuf::from("model"));
        assert_eq!(
            args.input_path,
            PathBuf::from("historical_data/examples/2026-12-04.csv.gz"),
        );
        assert_eq!(args.symbol, "AAPL");
        assert_eq!(
            args.output_path,
            PathBuf::from("inference/inference-output.csv"),
        );
    }
}
