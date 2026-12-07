use crate::{
    DEFAULT_SYMBOL,
    market_data::{BAR_SECONDS, Bar, load_bars},
};
use burn::{
    data::{
        dataloader::{DataLoader, DataLoaderBuilder, batcher::Batcher},
        dataset::InMemDataset,
    },
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
        loss::{HuberLossConfig, Reduction},
    },
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use clap::Args as ClapArgs;
use jiff::ZonedDateTime;
use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::{Builder as TempFileBuilder, NamedTempFile};
use time::{Date, OffsetDateTime, Time};
use time_tz::{OffsetDateTimeExt, timezones::db::america::NEW_YORK};

// Fix the number of minutes whose returns and volumes the model reads.
pub const INPUTS: usize = 10;

// Describe each window with its one-minute returns, the logarithm of one plus each minute's volume,
// how far through the session it ends, and the logarithm of recent volatility.
pub const FEATURES: usize = 2 * INPUTS + 2;

// Measure recent volatility over up to this many minutes before the window ends, keeping the
// logarithm of a volatility of zero finite.
const VOLATILITY_MINUTES: usize = 60;
const VOLATILITY_FLOOR: f32 = 1e-6_f32;

// Count the minutes in a regular session, for scaling the time of day.
const SESSION_MINUTES: u16 = 390;

// Predict the log return over each of these numbers of minutes, listed in ascending order.
pub const HORIZONS: [usize; 3] = [1, 5, 10];
pub const OUTPUTS: usize = HORIZONS.len();
const MAXIMUM_HORIZON: usize = HORIZONS[OUTPUTS - 1];

// Bound memory use while keeping optimizer updates frequent.
pub const BATCH_SIZE: usize = 256;

// Size both hidden layers of the network.
const HIDDEN_UNITS: usize = 64;

// Penalize normalized errors beyond this many standard deviations linearly, so rare jumps don't
// dominate training.
const HUBER_DELTA: f32 = 1.0_f32;

// These Eastern times bound the regular market session used by the model.
const MARKET_OPEN_TIME: Time = match Time::from_hms(9, 30, 0) {
    Ok(time) => time,
    Err(_) => panic!("The market open time must be valid."),
};
const MARKET_CLOSE_TIME: Time = match Time::from_hms(16, 0, 0) {
    Ok(time) => time,
    Err(_) => panic!("The market close time must be valid."),
};

// These arguments configure a time-series training run.
#[derive(ClapArgs)]
pub struct Args {
    /// Massive minute-aggregate files (`.csv` or `.csv.gz`) used to train the model.
    #[arg(long, required = true, num_args = 1..)]
    training_paths: Vec<PathBuf>,

    /// Massive minute-aggregate files (`.csv` or `.csv.gz`) used only to validate the model.
    #[arg(long, required = true, num_args = 1..)]
    validation_paths: Vec<PathBuf>,

    /// Ticker whose prices train and validate the model.
    #[arg(long, default_value = DEFAULT_SYMBOL)]
    symbol: String,

    /// Number of complete passes through the training dataset.
    #[arg(long, default_value_t = 5, value_parser = parse_positive_usize)]
    epochs: usize,

    /// Step size used by the Adam optimizer.
    #[arg(long, default_value_t = 1e-3_f64, value_parser = parse_positive_f64)]
    learning_rate: f64,

    /// Probability of dropping each hidden activation during training.
    #[arg(long, default_value_t = 0.1_f64, value_parser = parse_dropout)]
    dropout: f64,

    /// Seed used for model initialization and training-data shuffling.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// Directory where the trained model and its configuration will be saved.
    #[arg(long, default_value = "model")]
    model_directory: PathBuf,
}

// This item stores one window's features and the returns over every horizon after it.
#[derive(Clone, Debug)]
struct SeriesItem {
    inputs: [f32; FEATURES],
    targets: [f32; OUTPUTS],
}

// This batch stores the tensors consumed and predicted by the model.
#[derive(Clone, Debug)]
struct SeriesBatch {
    inputs: Tensor<2>,
    targets: Tensor<2>,
}

// This batcher converts in-memory windows to device tensors.
#[derive(Clone, Debug)]
struct SeriesBatcher;

impl Batcher<SeriesItem, SeriesBatch> for SeriesBatcher {
    // Stack the windows' inputs and targets into two-dimensional batches.
    fn batch(&self, items: Vec<SeriesItem>, device: &Device) -> SeriesBatch {
        let inputs = items
            .iter()
            .flat_map(|item| item.inputs)
            .collect::<Vec<_>>();
        let targets = items
            .iter()
            .flat_map(|item| item.targets)
            .collect::<Vec<_>>();

        SeriesBatch {
            inputs: Tensor::<1>::from_floats(inputs.as_slice(), device)
                .reshape([items.len(), FEATURES]),
            targets: Tensor::<1>::from_floats(targets.as_slice(), device)
                .reshape([items.len(), OUTPUTS]),
        }
    }
}

// This model predicts the normalized log return over every horizon.
#[derive(Module, Debug)]
pub struct Model {
    first_linear: Linear,
    second_linear: Linear,
    output_linear: Linear,
    dropout: Dropout,
    activation: Relu,
}

// This configuration records the model, training, and preprocessing settings.
#[derive(Config, Debug)]
pub struct ModelConfig {
    epochs: usize,
    learning_rate: f64,
    dropout: f64,
    seed: u64,
    pub feature_means: [f32; FEATURES],
    pub feature_deviations: [f32; FEATURES],
    pub target_deviations: [f32; OUTPUTS],
}

impl ModelConfig {
    // Initialize every model layer on the selected device.
    pub fn init(&self, device: &Device) -> Model {
        Model {
            first_linear: LinearConfig::new(FEATURES, HIDDEN_UNITS).init(device),
            second_linear: LinearConfig::new(HIDDEN_UNITS, HIDDEN_UNITS).init(device),
            output_linear: LinearConfig::new(HIDDEN_UNITS, OUTPUTS).init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            activation: Relu::new(),
        }
    }
}

impl Model {
    // Pass the normalized features through two hidden layers to one output per horizon.
    pub fn forward(&self, inputs: Tensor<2>) -> Tensor<2> {
        let values = self.first_linear.forward(inputs);
        let values = self.dropout.forward(self.activation.forward(values));
        let values = self.second_linear.forward(values);
        let values = self.dropout.forward(self.activation.forward(values));
        self.output_linear.forward(values)
    }
}

// This structure contains prepared datasets and their normalization parameters.
struct PreparedData {
    training: Vec<SeriesItem>,
    validation: Vec<SeriesItem>,
    feature_means: [f32; FEATURES],
    feature_deviations: [f32; FEATURES],
    target_deviations: [f32; OUTPUTS],
}

// This minute of a day's model series pairs its price with the shares traded during it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Minute {
    pub timestamp: i64,
    pub price: f32,
    pub volume: f32,
}

// Read the price history and train a forecasting model.
pub fn run(args: &Args) -> Result<(), Box<dyn Error>> {
    // Load the two file groups independently so validation data never enters training.
    let training_series = load_series(&args.training_paths, &args.symbol)?;
    let validation_series = load_series(&args.validation_paths, &args.symbol)?;
    let data = prepare_data(&training_series, &validation_series)?;

    // Use Burn's CPU backend for consistent training and inference calculations.
    let device = Device::flex();
    train(&device, args, &data)?;

    Ok(())
}

// Load the model's minutes as one independent series per day.
fn load_series(paths: &[PathBuf], symbol: &str) -> Result<Vec<Vec<Minute>>, Box<dyn Error>> {
    load_bars(paths, symbol)?
        .iter()
        .try_fold(Vec::new(), |mut series, bars| {
            // Append every day produced by this file.
            series.extend(price_series(bars)?);

            Ok(series)
        })
}

// Train the model, evaluate it chronologically, and save its artifacts.
fn train(device: &Device, args: &Args, data: &PreparedData) -> Result<(), Box<dyn Error>> {
    // Collect every reproducibility setting into the model's saved configuration.
    let mut config = ModelConfig::new(
        args.epochs,
        args.learning_rate,
        args.dropout,
        args.seed,
        data.feature_means,
        data.feature_deviations,
        data.target_deviations,
    );

    // Seed Burn and construct the fixed architecture on a device that records gradients.
    device.seed(config.seed);
    let training_device = device.clone().autodiff();
    let mut model = config.init(&training_device);
    let mut optimizer = AdamConfig::new().init();

    // Scan all windows while shuffling only the training order each epoch.
    let training_loader = DataLoaderBuilder::new(SeriesBatcher)
        .batch_size(BATCH_SIZE)
        .shuffle(config.seed)
        .num_workers(1)
        .set_device(training_device)
        .build(InMemDataset::new(data.training.clone()));
    let training_evaluation_loader = DataLoaderBuilder::new(SeriesBatcher)
        .batch_size(BATCH_SIZE)
        .num_workers(1)
        .set_device(device.clone())
        .build(InMemDataset::new(data.training.clone()));
    let validation_loader = DataLoaderBuilder::new(SeriesBatcher)
        .batch_size(BATCH_SIZE)
        .num_workers(1)
        .set_device(device.clone())
        .build(InMemDataset::new(data.validation.clone()));

    // Report the dataset sizes and the scale of the returns being predicted.
    println!(
        "Training on {} windows and validating on {} windows…",
        data.training.len(),
        data.validation.len(),
    );
    println!(
        "Standard deviations of training returns: {}",
        HORIZONS
            .iter()
            .zip(data.target_deviations)
            .map(|(horizon, deviation)| format!("{horizon}m {:.4}%", deviation * 100.0_f32))
            .collect::<Vec<_>>()
            .join(", "),
    );

    // Establish a linear least-squares baseline the network must beat to justify its capacity.
    let baseline = LinearBaseline::fit(&data.training)?;
    let mut baseline_metrics = RegressionMetrics::default();
    for item in &data.validation {
        baseline_metrics.add(&baseline.predict(&item.inputs), &item.targets);
    }
    println!("Linear baseline: validation {}", baseline_metrics.summary());

    // Report the initialized model's quality before optimizer steps.
    let initial_model = model.valid();
    let initial_training = evaluate(&initial_model, &training_evaluation_loader)?;
    let initial_validation = evaluate(&initial_model, &validation_loader)?;
    report_metrics("Initial", &initial_training, &initial_validation);

    // Retain the requested duration while the saved configuration tracks completed work.
    let requested_epochs = config.epochs;
    for epoch in 1..=requested_epochs {
        train_epoch(
            &mut model,
            &mut optimizer,
            &training_loader,
            config.learning_rate,
        )?;

        // Evaluate the fully updated model on both splits for comparable epoch metrics.
        let valid_model = model.valid();
        let training = evaluate(&valid_model, &training_evaluation_loader)?;
        let validation = evaluate(&valid_model, &validation_loader)?;
        let label = format!("Epoch {epoch:>2}/{requested_epochs}");
        report_metrics(&label, &training, &validation);

        // Persist the latest completed epoch so interrupted runs retain usable parameters.
        config.epochs = epoch;
        println!(
            "Saving model after epoch {epoch} to {}…",
            args.model_directory.display(),
        );
        save_checkpoint(model.clone(), &config, &args.model_directory)?;
        let now = ZonedDateTime::now();
        let saved_at = now.timestamp().display_with_offset(now.offset());
        println!(
            "Saved model after epoch {epoch} to {} at {saved_at}.",
            args.model_directory.display(),
        );
    }

    Ok(())
}

// Stage a complete checkpoint before atomically replacing its final files.
fn save_checkpoint(
    model: Model,
    config: &ModelConfig,
    directory: &Path,
) -> Result<(), Box<dyn Error>> {
    // List the model directory followed by its ancestors, where an empty path refers to the
    // working directory.
    #[cfg(unix)]
    let directories: Vec<&Path> = directory
        .ancestors()
        .map(|directory| {
            if directory.as_os_str().is_empty() {
                Path::new(".")
            } else {
                directory
            }
        })
        .collect();

    // Count the directories that don't exist yet. Creating each one adds an entry to the directory
    // above it.
    #[cfg(unix)]
    let missing = directories
        .iter()
        .take_while(|directory| !directory.exists())
        .count();

    // Keep temporary and final files on the same filesystem so persistence stays atomic.
    fs::create_dir_all(directory)?;
    let parent = directory
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staged_config = TempFileBuilder::new()
        .suffix(".json")
        .tempfile_in(parent)?
        .into_temp_path();
    let staged_model = TempFileBuilder::new()
        .suffix(".bpk")
        .tempfile_in(parent)?
        .into_temp_path();

    // Finish serializing both temporary files before exposing either one to inference.
    config.save(&staged_config)?;
    model.save_file(&staged_model)?;

    // Replace the model last so an interruption during serialization preserves the prior model.
    persist_file(&staged_config, &directory.join("model.json"))?;
    persist_file(&staged_model, &directory.join("model.bpk"))?;

    // Sync each directory that gained an entry when the model directory or its ancestors were
    // created, so they survive a power loss. `persist_file` already synced the model directory.
    // Windows can't open a directory with `File::open`, so this only happens on Unix.
    #[cfg(unix)]
    for directory in directories.iter().skip(1).take(missing) {
        fs::File::open(directory)?.sync_all()?;
    }

    Ok(())
}

// Copy one staged artifact into a temporary file and atomically persist it at its destination.
fn persist_file(source: &Path, destination: &Path) -> Result<(), Box<dyn Error>> {
    // Follow the state-file persistence pattern while accommodating Burn-managed file names.
    let parent = destination
        .parent()
        .ok_or("the checkpoint destination must have a parent directory")?;
    let mut source = fs::File::open(source)?;
    let mut temp_file = NamedTempFile::new_in(parent)?;
    io::copy(&mut source, &mut temp_file)?;
    temp_file.as_file().sync_all()?;
    temp_file.persist(destination)?;

    // Sync the destination's directory, which the rename changed, so the rename survives a power
    // loss before the next file is replaced. Windows can't open a directory with `File::open`, so
    // this only happens on Unix.
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;

    Ok(())
}

// Optimize the model over one complete shuffled pass through the training data.
fn train_epoch(
    model: &mut Model,
    optimizer: &mut ModuleOptimizer,
    loader: &Arc<dyn DataLoader<SeriesBatch>>,
    learning_rate: f64,
) -> Result<(), Box<dyn Error>> {
    // Apply one gradient update for every shuffled batch.
    for batch in loader.iter() {
        let batch = batch?;
        let predictions = model.forward(batch.inputs);
        let loss = HuberLossConfig::new(HUBER_DELTA).init().forward(
            predictions,
            batch.targets,
            Reduction::Mean,
        );

        // Associate gradients with model parameters before applying Adam.
        let gradients = GradientsParams::from_grads(loss.backward(), model);
        *model = optimizer.step(learning_rate, model.clone(), gradients);
    }

    Ok(())
}

// Window every day's minutes, then normalize features and targets using only the training data.
fn prepare_data(
    training_minutes: &[Vec<Minute>],
    validation_minutes: &[Vec<Minute>],
) -> Result<PreparedData, Box<dyn Error>> {
    // Window each day separately so no example spans two days.
    let window_days = |days: &[Vec<Minute>]| {
        days.iter()
            .map(|minutes| windows(minutes))
            .collect::<Result<Vec<_>, _>>()
            .map(|days| days.into_iter().flatten().collect::<Vec<_>>())
    };
    let mut training = window_days(training_minutes)?;
    let mut validation = window_days(validation_minutes)?;
    for (kind, items) in [("training", &training), ("validation", &validation)] {
        if items.is_empty() {
            return Err(format!(
                "the {kind} data contains no day with {} consecutive regular-session minutes",
                INPUTS + MAXIMUM_HORIZON + 1,
            )
            .into());
        }
    }

    // Fit each feature's normalization to the training windows. A constant feature carries no
    // information, so it's only centered.
    let count = usize_to_f32(training.len());
    let mut feature_means = [0.0_f32; FEATURES];
    let mut feature_deviations = [0.0_f32; FEATURES];
    for index in 0..FEATURES {
        let mean = training.iter().map(|item| item.inputs[index]).sum::<f32>() / count;
        let deviation = (training
            .iter()
            .map(|item| (item.inputs[index] - mean).powi(2))
            .sum::<f32>()
            / count)
            .sqrt();
        if !mean.is_finite() || !deviation.is_finite() {
            return Err("training features must be finite".into());
        }
        feature_means[index] = mean;
        feature_deviations[index] = if deviation > f32::EPSILON {
            deviation
        } else {
            1.0_f32
        };
    }

    // Scale each horizon's targets by their root mean square, keeping zero as "no change".
    let mut target_deviations = [0.0_f32; OUTPUTS];
    for (index, target_deviation) in target_deviations.iter_mut().enumerate() {
        *target_deviation = (training
            .iter()
            .map(|item| item.targets[index].powi(2))
            .sum::<f32>()
            / count)
            .sqrt();
        if !target_deviation.is_finite() || *target_deviation <= f32::EPSILON {
            return Err("training targets must have nonzero finite variance".into());
        }
    }

    // Apply the training normalization to both datasets.
    for item in training.iter_mut().chain(&mut validation) {
        item.inputs = normalize(item.inputs, &feature_means, &feature_deviations);
        for (target, target_deviation) in item.targets.iter_mut().zip(target_deviations) {
            *target /= target_deviation;
        }
    }

    Ok(PreparedData {
        training,
        validation,
        feature_means,
        feature_deviations,
        target_deviations,
    })
}

// Pair each window's features with the log return over every horizon after it.
fn windows(minutes: &[Minute]) -> Result<Vec<SeriesItem>, Box<dyn Error>> {
    (INPUTS..minutes.len().saturating_sub(MAXIMUM_HORIZON))
        .map(|end| {
            let price = minutes[end].price;
            Ok(SeriesItem {
                inputs: features(minutes, end)?,
                targets: HORIZONS.map(|horizon| (minutes[end + horizon].price / price).ln()),
            })
        })
        .collect()
}

// Describe the window of a day's minutes that ends at `end`, using only what was known when that
// minute began: the returns and volumes of the `INPUTS` minutes before it, how far through the
// session it is, and the volatility of the returns before it.
pub fn features(minutes: &[Minute], end: usize) -> Result<[f32; FEATURES], Box<dyn Error>> {
    let mut features = [0.0_f32; FEATURES];
    let prices = minutes
        .get(end - INPUTS..=end)
        .ok_or("a window must end at least INPUTS minutes into the day")?
        .iter()
        .map(|minute| minute.price)
        .collect::<Vec<_>>();

    // Record each minute's return and volume.
    features[..INPUTS].copy_from_slice(&log_returns(&prices));
    for (feature, minute) in features[INPUTS..2 * INPUTS]
        .iter_mut()
        .zip(&minutes[end - INPUTS..end])
    {
        *feature = minute.volume.ln_1p();
    }

    // Record the share of the session that has elapsed.
    let eastern_time = OffsetDateTime::from_unix_timestamp(minutes[end].timestamp)?
        .to_timezone(NEW_YORK)
        .time();
    let elapsed = u16::try_from((eastern_time - MARKET_OPEN_TIME).whole_minutes())?;
    features[2 * INPUTS] = f32::from(elapsed) / f32::from(SESSION_MINUTES);

    // Record the logarithm of the root mean square of the returns before the window ends.
    let recent_prices = minutes[end.saturating_sub(VOLATILITY_MINUTES)..=end]
        .iter()
        .map(|minute| minute.price)
        .collect::<Vec<_>>();
    let recent_returns = log_returns(&recent_prices);
    let volatility = (recent_returns
        .iter()
        .map(|value| value.powi(2))
        .sum::<f32>()
        / usize_to_f32(recent_returns.len()))
    .sqrt();
    features[2 * INPUTS + 1] = (volatility + VOLATILITY_FLOOR).ln();

    Ok(features)
}

// Center and scale features with the normalization fitted to the training data.
pub fn normalize(
    features: [f32; FEATURES],
    means: &[f32; FEATURES],
    deviations: &[f32; FEATURES],
) -> [f32; FEATURES] {
    let mut normalized = features;
    for ((value, mean), deviation) in normalized.iter_mut().zip(means).zip(deviations) {
        *value = (*value - mean) / deviation;
    }
    normalized
}

// These sums measure regression quality for one horizon in normalized units.
#[derive(Clone, Copy, Default)]
struct HorizonSums {
    count: usize,
    loss: f64,
    squared_error: f64,
    prediction: f64,
    target: f64,
    squared_prediction: f64,
    squared_target: f64,
    product: f64,
    matching_directions: usize,
    directional_count: usize,
}

impl HorizonSums {
    // Accumulate one prediction and its realized target.
    fn add(&mut self, prediction: f64, target: f64) {
        let error = (prediction - target).abs();
        let delta = f64::from(HUBER_DELTA);
        self.count += 1;
        self.loss += if error <= delta {
            0.5_f64 * error.powi(2)
        } else {
            delta * (error - 0.5_f64 * delta)
        };
        self.squared_error += error.powi(2);
        self.prediction += prediction;
        self.target += target;
        self.squared_prediction += prediction.powi(2);
        self.squared_target += target.powi(2);
        self.product += prediction * target;

        // Score direction only when the price moved and the model committed to a direction.
        if target != 0.0_f64 && prediction != 0.0_f64 {
            self.directional_count += 1;
            self.matching_directions += usize::from((prediction > 0.0_f64) == (target > 0.0_f64));
        }
    }

    // Compare squared error with always predicting no change, so positive values beat that guess.
    fn r_squared(&self) -> f64 {
        1.0_f64 - self.squared_error / self.squared_target
    }

    // Calculate the Pearson correlation between predictions and targets.
    fn correlation(&self) -> f64 {
        let count = usize_to_f64(self.count);
        let covariance = self.product - self.prediction * self.target / count;
        let prediction_variance = self.squared_prediction - self.prediction.powi(2) / count;
        let target_variance = self.squared_target - self.target.powi(2) / count;
        covariance / (prediction_variance * target_variance).sqrt()
    }

    // Calculate the share of moves whose direction the model predicted correctly.
    fn direction_accuracy(&self) -> f64 {
        usize_to_f64(self.matching_directions) / usize_to_f64(self.directional_count)
    }
}

// These metrics summarize predictions for every horizon.
#[derive(Default)]
struct RegressionMetrics {
    horizons: [HorizonSums; OUTPUTS],
}

impl RegressionMetrics {
    // Accumulate one window's predictions and targets.
    fn add(&mut self, predictions: &[f64; OUTPUTS], targets: &[f32; OUTPUTS]) {
        for ((sums, prediction), target) in self.horizons.iter_mut().zip(predictions).zip(targets) {
            sums.add(*prediction, f64::from(*target));
        }
    }

    // Average the Huber loss over every horizon, matching the training objective.
    fn loss(&self) -> f64 {
        self.horizons
            .iter()
            .map(|sums| sums.loss / usize_to_f64(sums.count))
            .sum::<f64>()
            / usize_to_f64(OUTPUTS)
    }

    // Describe the loss and every horizon's quality on one line.
    fn summary(&self) -> String {
        let horizons = HORIZONS
            .iter()
            .zip(&self.horizons)
            .map(|(horizon, sums)| {
                format!(
                    "{horizon}m R² {:.3}%, correlation {:.4}, direction {:.2}%",
                    sums.r_squared() * 100.0_f64,
                    sums.correlation(),
                    sums.direction_accuracy() * 100.0_f64,
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        format!("loss {:.5}; {horizons}", self.loss())
    }
}

// This least-squares model maps the features and an intercept to every horizon's target.
struct LinearBaseline {
    coefficients: [[f64; FEATURES + 1]; OUTPUTS],
}

impl LinearBaseline {
    // Solve the normal equations for every horizon at once.
    fn fit(items: &[SeriesItem]) -> Result<Self, Box<dyn Error>> {
        // Accumulate the Gram matrix of the regressors with every horizon's targets appended.
        let mut system = [[0.0_f64; FEATURES + 1 + OUTPUTS]; FEATURES + 1];
        for item in items {
            let regressors = Self::regressors(&item.inputs);
            for (row, left) in system.iter_mut().zip(regressors) {
                for (cell, right) in row.iter_mut().zip(regressors) {
                    *cell += left * right;
                }
                for (cell, target) in row[FEATURES + 1..].iter_mut().zip(item.targets) {
                    *cell += left * f64::from(target);
                }
            }
        }

        // Eliminate with partial pivoting, then substitute back for each horizon's coefficients.
        for pivot in 0..=FEATURES {
            let best = (pivot..=FEATURES)
                .max_by(|&left, &right| {
                    system[left][pivot]
                        .abs()
                        .total_cmp(&system[right][pivot].abs())
                })
                .unwrap_or(pivot);
            system.swap(pivot, best);
            if system[pivot][pivot].abs() <= f64::EPSILON {
                return Err("the training inputs are too degenerate for a linear baseline".into());
            }
            for row in pivot + 1..=FEATURES {
                let factor = system[row][pivot] / system[pivot][pivot];
                for column in pivot..FEATURES + 1 + OUTPUTS {
                    system[row][column] -= factor * system[pivot][column];
                }
            }
        }
        let mut coefficients = [[0.0_f64; FEATURES + 1]; OUTPUTS];
        for (output, output_coefficients) in coefficients.iter_mut().enumerate() {
            for row in (0..=FEATURES).rev() {
                let known = (row + 1..=FEATURES)
                    .map(|column| system[row][column] * output_coefficients[column])
                    .sum::<f64>();
                output_coefficients[row] =
                    (system[row][FEATURES + 1 + output] - known) / system[row][row];
            }
        }

        Ok(Self { coefficients })
    }

    // Predict every horizon's normalized target from one window's normalized features.
    fn predict(&self, inputs: &[f32; FEATURES]) -> [f64; OUTPUTS] {
        let regressors = Self::regressors(inputs);
        self.coefficients.map(|coefficients| {
            coefficients
                .iter()
                .zip(regressors)
                .map(|(coefficient, feature)| coefficient * feature)
                .sum()
        })
    }

    // Append a constant regressor so the fit includes an intercept.
    fn regressors(inputs: &[f32; FEATURES]) -> [f64; FEATURES + 1] {
        let mut regressors = [1.0_f64; FEATURES + 1];
        for (regressor, input) in regressors.iter_mut().zip(inputs) {
            *regressor = f64::from(*input);
        }
        regressors
    }
}

// Report comparable training and validation metrics at one point in optimization.
fn report_metrics(label: &str, training: &RegressionMetrics, validation: &RegressionMetrics) {
    println!(
        "{label}: train loss {:.5}; validation {}",
        training.loss(),
        validation.summary(),
    );
}

// Measure every horizon's prediction quality without autodiff.
fn evaluate(
    model: &Model,
    loader: &Arc<dyn DataLoader<SeriesBatch>>,
) -> Result<RegressionMetrics, Box<dyn Error>> {
    let mut metrics = RegressionMetrics::default();
    for batch in loader.iter() {
        let batch = batch?;
        let predictions = model
            .forward(batch.inputs)
            .into_data()
            .try_to_vec::<f32>()?;
        let targets = batch.targets.into_data().try_to_vec::<f32>()?;
        for (predictions, targets) in predictions
            .as_chunks::<OUTPUTS>()
            .0
            .iter()
            .zip(targets.as_chunks::<OUTPUTS>().0)
        {
            metrics.add(&predictions.map(f64::from), targets);
        }
    }

    Ok(metrics)
}

// Convert raw prices into successive logarithmic returns.
pub fn log_returns(prices: &[f32]) -> Vec<f32> {
    prices
        .windows(2)
        .map(|pair| (pair[1] / pair[0]).ln())
        .collect()
}

// Convert collection sizes for floating-point averages where minor rounding is acceptable.
#[expect(clippy::cast_precision_loss)]
fn usize_to_f32(value: usize) -> f32 {
    value as f32
}

// Convert counts for double-precision averages where minor rounding is acceptable.
#[expect(clippy::cast_precision_loss)]
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

// Turn regular-session opening prices and volumes into one series per day, retaining their
// timestamps. Minutes without trades carry the previous bar's close forward, since that was still
// the last trade price, with no volume.
pub fn price_series(bars: &[Bar]) -> Result<Vec<Vec<Minute>>, Box<dyn Error>> {
    let mut series = Vec::<Vec<Minute>>::new();
    let mut previous = None::<(Date, &Bar)>;
    for bar in bars {
        // Feed the model only regular-session prices.
        let eastern_time =
            OffsetDateTime::from_unix_timestamp(bar.timestamp)?.to_timezone(NEW_YORK);
        if eastern_time.time() < MARKET_OPEN_TIME || eastern_time.time() >= MARKET_CLOSE_TIME {
            continue;
        }

        // Start a new series each day, and fill the minutes since the previous bar otherwise.
        let date = eastern_time.date();
        match previous {
            Some((previous_date, previous_bar)) if previous_date == date => {
                let current = series
                    .last_mut()
                    .ok_or("the price series must contain a current day")?;
                let mut timestamp = previous_bar.timestamp + BAR_SECONDS;
                while timestamp < bar.timestamp {
                    current.push(Minute {
                        timestamp,
                        price: narrow(previous_bar.close),
                        volume: 0.0_f32,
                    });
                    timestamp += BAR_SECONDS;
                }
            }
            _ => series.push(Vec::new()),
        }

        // Record the bar's own opening price.
        series
            .last_mut()
            .ok_or("the price series must contain a current day")?
            .push(Minute {
                timestamp: bar.timestamp,
                price: narrow(bar.open),
                volume: narrow(bar.volume),
            });
        previous = Some((date, bar));
    }

    Ok(series)
}

// Narrow a price or volume to the precision the model uses, where the rounding doesn't matter.
#[expect(clippy::cast_possible_truncation)]
fn narrow(value: f64) -> f32 {
    value as f32
}

// Parse a strictly positive model dimension from the command line.
fn parse_positive_usize(value: &str) -> Result<usize, String> {
    // Reject zero explicitly because empty tensor dimensions are not meaningful here.
    let parsed = value.parse::<usize>().map_err(|error| error.to_string())?;
    if parsed == 0 {
        return Err("value must be greater than zero".to_string());
    }

    Ok(parsed)
}

// Parse a finite positive floating-point parameter from the command line.
fn parse_positive_f64(value: &str) -> Result<f64, String> {
    // Reject values that would make optimizer updates invalid or ineffective.
    let parsed = value.parse::<f64>().map_err(|error| error.to_string())?;
    if !parsed.is_finite() || parsed <= 0.0_f64 {
        return Err("value must be finite and greater than zero".to_string());
    }

    Ok(parsed)
}

// Parse a finite dropout probability that leaves some activations enabled.
fn parse_dropout(value: &str) -> Result<f64, String> {
    // Permit disabled dropout while preventing Burn's scaling from dividing by zero.
    let parsed = value.parse::<f64>().map_err(|error| error.to_string())?;
    if !parsed.is_finite() || !(0.0_f64..1.0_f64).contains(&parsed) {
        return Err("value must be finite, nonnegative, and less than one".to_string());
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::{
        FEATURES, HORIZONS, HorizonSums, INPUTS, LinearBaseline, MAXIMUM_HORIZON, Minute,
        SeriesItem, VOLATILITY_FLOOR, features, parse_dropout, prepare_data, price_series, windows,
    };
    use crate::{Cli, Subcommand, market_data::Bar};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn parse_train_subcommand() {
        // Confirm the training mode supplies useful defaults for optional settings.
        let cli = Cli::try_parse_from([
            "stockholm",
            "train",
            "--training-paths",
            "monday.csv",
            "tuesday.csv",
            "--validation-paths",
            "wednesday.csv",
        ])
        .unwrap();

        let Some(Subcommand::Train(args)) = cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(
            args.training_paths,
            vec![PathBuf::from("monday.csv"), PathBuf::from("tuesday.csv")],
        );
        assert_eq!(args.validation_paths, vec![PathBuf::from("wednesday.csv")]);
        assert_eq!(args.symbol, "AAPL");
        assert_eq!(args.epochs, 5);
        assert!((args.learning_rate - 1e-3_f64).abs() < f64::EPSILON);
        assert!((args.dropout - 0.1_f64).abs() < f64::EPSILON);
        assert_eq!(args.seed, 0);
        assert_eq!(args.model_directory, PathBuf::from("model"));
    }

    #[test]
    fn validate_dropout_probability() {
        // Accept disabled and partial dropout while rejecting invalid scaling probabilities.
        assert!(parse_dropout("0").unwrap().abs() < f64::EPSILON);
        assert!((parse_dropout("0.5").unwrap() - 0.5_f64).abs() < f64::EPSILON);
        for value in ["-0.1", "1", "NaN", "infinity"] {
            assert!(parse_dropout(value).is_err());
        }
    }

    #[test]
    fn keep_regular_session_prices_across_eastern_time_offsets() {
        // Keep 9:30 a.m. through 3:59 p.m. Eastern in both daylight and standard time.
        for start in [1_784_016_000_i64, 1_767_949_200_i64] {
            let open = start + 19_800;
            let bars = [
                bar(open - 60, 98.0),
                bar(open, 99.0),
                bar(open + 60, 100.0),
                bar(start + 43_200, 101.0),
            ];

            let series = price_series(&bars).unwrap();
            assert_eq!(
                series,
                vec![vec![
                    Minute {
                        timestamp: open,
                        price: 99.0,
                        volume: 100.0,
                    },
                    Minute {
                        timestamp: open + 60,
                        price: 100.0,
                        volume: 100.0,
                    },
                ]],
            );
        }
    }

    #[test]
    fn fill_missing_minutes_within_each_day() {
        // Carry the previous close through minutes without trades, but never across days.
        let open = 1_784_035_800_i64;
        let next_open = open + 86_400;
        let bars = [
            Bar {
                close: 100.5,
                ..bar(open, 100.0)
            },
            bar(open + 180, 102.0),
            bar(next_open + 120, 103.0),
            bar(next_open + 180, 104.0),
        ];
        let series = price_series(&bars).unwrap();
        let prices = series
            .iter()
            .map(|day| day.iter().map(|price| price.price).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        assert_eq!(
            prices,
            vec![vec![100.0, 100.5, 100.5, 102.0], vec![103.0, 104.0]],
        );
        assert_eq!(
            series[0]
                .iter()
                .map(|price| price.timestamp)
                .collect::<Vec<_>>(),
            vec![open, open + 60, open + 120, open + 180],
        );
        assert_eq!(
            series[0]
                .iter()
                .map(|minute| minute.volume)
                .collect::<Vec<_>>(),
            vec![100.0, 0.0, 0.0, 100.0],
        );
    }

    #[test]
    fn create_separate_training_and_validation_windows() {
        // Confirm raw price series contribute only to their selected dataset.
        let prices = (1_u16..=101).map(f32::from).collect::<Vec<_>>();
        let minutes = day_minutes(&prices);
        let series = std::slice::from_ref(&minutes);
        let data = prepare_data(series, series).unwrap();
        let expected = prices.len() - INPUTS - MAXIMUM_HORIZON;

        assert_eq!(data.training.len(), expected);
        assert_eq!(data.validation.len(), expected);
    }

    #[test]
    fn compute_returns_over_each_horizon() {
        // Grow prices by a constant log return so every horizon's return is a known multiple.
        let step = 0.001_f32;
        let prices = (0_u16..=30)
            .map(|index| 100.0_f32 * (step * f32::from(index)).exp())
            .collect::<Vec<_>>();
        let items = windows(&day_minutes(&prices)).unwrap();

        assert_eq!(items.len(), prices.len() - INPUTS - MAXIMUM_HORIZON);
        for item in items {
            assert!(
                item.inputs[..INPUTS]
                    .iter()
                    .all(|input| (input - step).abs() < 1e-5_f32),
            );
            for (target, horizon) in item.targets.iter().zip(HORIZONS) {
                let expected = step * f32::from(u16::try_from(horizon).unwrap());
                assert!((target - expected).abs() < 1e-5_f32);
            }
        }
    }

    #[test]
    fn describe_windows_with_context() {
        // Grow prices by a constant log return and volumes by 10 shares a minute from the open.
        let step = 0.001_f32;
        let prices = (0_u16..=30)
            .map(|index| 100.0_f32 * (step * f32::from(index)).exp())
            .collect::<Vec<_>>();
        let minutes = day_minutes(&prices);
        let features = features(&minutes, 15).unwrap();

        // Expect the earlier minutes' volumes, the elapsed share of the session, and the
        // logarithm of the constant recent volatility.
        for (feature, minute) in features[INPUTS..2 * INPUTS].iter().zip(&minutes[5..15]) {
            assert!((feature - minute.volume.ln_1p()).abs() < 1e-6_f32);
        }
        assert!((features[2 * INPUTS] - 15.0_f32 / 390.0_f32).abs() < 1e-6_f32);
        assert!((features[2 * INPUTS + 1] - (step + VOLATILITY_FLOOR).ln()).abs() < 1e-3_f32);
    }

    #[test]
    fn keep_series_windows_separate() {
        // Confirm combining series does not add windows across their boundary.
        let prices = day_minutes(&(1_u16..=101).map(f32::from).collect::<Vec<_>>());
        let series = [prices.clone(), prices];
        let data = prepare_data(&series, &series).unwrap();
        let expected = 2 * (101 - INPUTS - MAXIMUM_HORIZON);

        assert_eq!(data.training.len(), expected);
        assert_eq!(data.validation.len(), expected);
    }

    #[test]
    fn fit_linear_baseline_exactly() {
        // Recover targets that are exact linear functions of the inputs.
        let target = |inputs: &[f32; FEATURES]| {
            [
                2.0_f32 * inputs[0] + 1.0_f32,
                -inputs[9],
                0.5_f32 * inputs[3],
            ]
        };
        let items = (0_u16..200)
            .map(|index| {
                let inputs = std::array::from_fn(|feature| {
                    let frequency =
                        0.37_f32 + 0.11_f32 * f32::from(u16::try_from(feature).unwrap());
                    (f32::from(index) * frequency).sin()
                });
                SeriesItem {
                    targets: target(&inputs),
                    inputs,
                }
            })
            .collect::<Vec<_>>();
        let baseline = LinearBaseline::fit(&items).unwrap();

        for item in &items {
            for (prediction, target) in baseline.predict(&item.inputs).iter().zip(item.targets) {
                assert!((prediction - f64::from(target)).abs() < 1e-4_f64);
            }
        }
    }

    #[test]
    fn score_predictions_against_no_change() {
        // Perfect predictions score fully, and predicting no change scores zero.
        let targets = [0.5_f64, -1.0_f64, 2.0_f64, -0.25_f64];
        let mut perfect = HorizonSums::default();
        let mut unchanged = HorizonSums::default();
        for target in targets {
            perfect.add(target, target);
            unchanged.add(0.0_f64, target);
        }

        assert!((perfect.r_squared() - 1.0_f64).abs() < 1e-12_f64);
        assert!((perfect.correlation() - 1.0_f64).abs() < 1e-12_f64);
        assert!((perfect.direction_accuracy() - 1.0_f64).abs() < 1e-12_f64);
        assert!(unchanged.r_squared().abs() < 1e-12_f64);
    }

    // Build a bar whose prices all equal its opening price.
    fn bar(timestamp: i64, open: f64) -> Bar {
        Bar {
            timestamp,
            open,
            high: open,
            low: open,
            close: open,
            volume: 100.0,
        }
    }

    // Build a day of minutes from 9:30 a.m. Eastern with the given prices and growing volumes.
    fn day_minutes(prices: &[f32]) -> Vec<Minute> {
        prices
            .iter()
            .enumerate()
            .map(|(index, &price)| {
                let index = u16::try_from(index).unwrap();
                Minute {
                    timestamp: 1_784_035_800 + 60 * i64::from(index),
                    price,
                    volume: 10.0 * f32::from(index),
                }
            })
            .collect()
    }
}
