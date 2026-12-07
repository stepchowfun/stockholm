use crate::{
    DEFAULT_SYMBOL,
    market_data::load_bars,
    train::{BATCH_SIZE, INPUTS, ModelConfig, OUTCOME_COUNT, log_returns, price_series},
};
use burn::{prelude::*, tensor::activation::softmax};
use clap::Args as ClapArgs;
use std::{error::Error, fs, path::PathBuf, slice};

// This distribution names the three probabilities emitted by the trained model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutcomeProbabilities {
    pub lower: f32,
    pub upper: f32,
    pub neither: f32,
}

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
        if !config.return_mean.is_finite()
            || !config.return_deviation.is_finite()
            || config.return_deviation <= f32::EPSILON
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

    // Predict one outcome distribution from exactly one complete price window.
    pub fn predict(&self, prices: &[f32]) -> Result<OutcomeProbabilities, Box<dyn Error>> {
        if prices.len() != INPUTS + 1 {
            return Err(format!("inference requires exactly {} prices", INPUTS + 1).into());
        }

        // Normalize returns exactly as they were normalized during training.
        let normalized = log_returns(prices)
            .into_iter()
            .map(|value| (value - self.config.return_mean) / self.config.return_deviation)
            .collect::<Vec<_>>();
        let inputs =
            Tensor::<1>::from_floats(normalized.as_slice(), &self.device).reshape([1, INPUTS]);
        let values = softmax(self.model.forward(inputs), 1_usize)
            .into_data()
            .try_to_vec::<f32>()?;
        let [lower, upper, neither] = values.as_slice() else {
            return Err("the model returned an unexpected number of outcomes".into());
        };

        Ok(OutcomeProbabilities {
            lower: *lower,
            upper: *upper,
            neither: *neither,
        })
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

    /// CSV file where timestamped prediction probabilities will be saved.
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

    // Prepare the output destination before evaluating every overlapping window.
    let device = &predictor.device;
    if let Some(parent) = args.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut writer = csv::Writer::from_path(&args.output_path)?;
    writer.write_record([
        "timestamp",
        "lower_probability",
        "upper_probability",
        "neither_probability",
    ])?;

    // Normalize and evaluate overlapping windows in bounded batches.
    let window_count = prices.len() - INPUTS;
    for batch_start in (0..window_count).step_by(BATCH_SIZE) {
        let batch_end = (batch_start + BATCH_SIZE).min(window_count);
        let mut normalized = Vec::with_capacity((batch_end - batch_start) * INPUTS);
        for index in batch_start..batch_end {
            normalized.extend(
                log_returns(&prices[index..=index + INPUTS])
                    .into_iter()
                    .map(|value| {
                        (value - predictor.config.return_mean) / predictor.config.return_deviation
                    }),
            );
        }

        // Pair each outcome distribution with the timestamp ending its input window.
        let inputs = Tensor::<1>::from_floats(normalized.as_slice(), device)
            .reshape([batch_end - batch_start, INPUTS]);
        let probabilities = softmax(predictor.model.forward(inputs), 1_usize)
            .into_data()
            .try_to_vec::<f32>()?;
        for (offset, outcomes) in probabilities
            .as_chunks::<OUTCOME_COUNT>()
            .0
            .iter()
            .enumerate()
        {
            let timestamp = series[batch_start + offset + INPUTS].timestamp;
            writer.write_record([
                timestamp.to_string(),
                outcomes[0].to_string(),
                outcomes[1].to_string(),
                outcomes[2].to_string(),
            ])?;
        }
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
