use crate::{market_hours::eastern_time, screener::Mover};
use async_openai::{
    Client,
    config::OpenAIConfig,
    types::responses::{
        CreateResponseArgs, ReasoningArgs, ReasoningEffort, ResponseFormatJsonSchema,
        ResponseTextParam, Tool, WebSearchTool,
    },
};
use clap::{Args as ClapArgs, ValueEnum};
use jiff::Timestamp;
use serde::Deserialize;
use std::{env, error::Error, fmt};
use tokio::time::{self, Duration};

// The OpenAI API key is read from this environment variable.
const OPENAI_API_KEY_ENV_VAR: &str = "OPENAI_API_KEY";

// This model, OpenAI's most capable, researches each move by default. At its highest reasoning
// effort, ten assessments at once used more tokens than the rate limit allows, so it reasons at
// high effort by default.
const DEFAULT_MODEL: &str = "gpt-6.3-astra";
const DEFAULT_REASONING_EFFORT: Effort = Effort::High;

// This bounds the wait for one assessment, which includes the model's web research. At high
// reasoning effort, ten assessments at once took under a minute, but at the highest, two took about
// 8 minutes.
const ASSESSMENT_TIMEOUT: Duration = Duration::from_mins(30);

// This names and describes the structured output for the model.
const SCHEMA_NAME: &str = "overreaction_assessment";
const SCHEMA_DESCRIPTION: &str = "Whether the market overreacted to the news behind a move";

// This JSON schema gives the shape of the model's answer, which strict structured outputs enforce.
const SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "verdict": {
      "type": "string",
      "enum": ["overreacted", "did_not_overreact"],
      "description": "Whether the market overreacted to the news behind the move"
    },
    "explanation": {
      "type": "string",
      "description": "One plain-text paragraph, without Markdown or links, saying why"
    },
    "sources": {
      "type": "array",
      "items": { "type": "string" },
      "description": "URLs of the sources relied on"
    }
  },
  "required": ["verdict", "explanation", "sources"],
  "additionalProperties": false
}"#;

// These instructions tell the model what to research and how to judge the move.
const INSTRUCTIONS: &str = "\
You are a research analyst for a trader who places directional options bets on US stocks that \
moved sharply since the previous close. You'll be given one such stock and its prices.

Use web search to find the news or events that drove the move, such as earnings, guidance, \
company announcements, filings, analyst actions, or sector and macroeconomic news. Then judge \
whether the market overreacted: whether the move is larger than the news justifies, so that a \
partial reversal is more likely than a continuation. Weigh the size of the move against the \
substance of the news, how much of the news was already expected, the stock's usual \
volatility, and how its peers moved.

If you can't find a clear catalyst, say so, and judge whether a move of that size without clear \
news is likely to last.

Give your verdict, an explanation, and the URLs of the sources you relied on. Write the \
explanation as one paragraph of a few sentences of plain text that names the specific facts you \
relied on, without Markdown, citations, or links, since the sources are listed separately.";

// These arguments configure the model that assesses the movers. They're flattened into the screen
// arguments, so they don't get an argument group of their own, which would clash with that
// struct's group, also named `Args`.
#[derive(ClapArgs, Clone, Debug, PartialEq)]
#[group(skip)]
pub struct Args {
    /// `OpenAI` model that researches each mover and assesses its move.
    #[arg(long = "assessment-model", default_value = DEFAULT_MODEL)]
    pub model: String,

    /// How much the model reasons before giving its assessment.
    #[arg(
        long = "assessment-reasoning-effort",
        value_enum,
        default_value_t = DEFAULT_REASONING_EFFORT
    )]
    pub reasoning_effort: Effort,
}

// Supply the command-line defaults to callers that don't parse arguments, such as the trading bot.
impl Default for Args {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL.to_owned(),
            reasoning_effort: DEFAULT_REASONING_EFFORT,
        }
    }
}

// These levels say how much the model reasons before answering.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

// Translate a reasoning level into the API's terms.
impl From<Effort> for ReasoningEffort {
    fn from(effort: Effort) -> Self {
        match effort {
            Effort::Low => ReasoningEffort::Low,
            Effort::Medium => ReasoningEffort::Medium,
            Effort::High => ReasoningEffort::High,
            Effort::Xhigh => ReasoningEffort::Xhigh,
            Effort::Max => ReasoningEffort::Max,
        }
    }
}

// This assessment is the model's judgment of one mover.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct Assessment {
    // Whether the market overreacted to the news behind the move
    pub verdict: Verdict,

    // Why the model reached its verdict
    pub explanation: String,

    // The URLs of the sources the model relied on
    pub sources: Vec<String>,
}

// This verdict says whether the market overreacted.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Overreacted,
    DidNotOverreact,
}

// Describe a verdict in words.
impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Verdict::Overreacted => "overreacted",
            Verdict::DidNotOverreact => "did not overreact",
        })
    }
}

// Create an OpenAI client with the API key from the environment.
pub fn client() -> Result<Client<OpenAIConfig>, Box<dyn Error>> {
    let api_key = env::var(OPENAI_API_KEY_ENV_VAR)
        .map_err(|error| format!("Unable to read {OPENAI_API_KEY_ENV_VAR}: {error}"))?;
    let config = OpenAIConfig::new().with_api_key(api_key);
    Ok(Client::with_config(config))
}

// Have the model research the news behind a mover's move and judge whether the market overreacted.
pub async fn assess(
    client: &Client<OpenAIConfig>,
    args: &Args,
    mover: &Mover,
) -> Result<Assessment, Box<dyn Error>> {
    // Let the model search the web as much as it needs, then require an answer in the schema.
    let request = CreateResponseArgs::default()
        .model(args.model.clone())
        .instructions(INSTRUCTIONS)
        .input(prompt(mover, Timestamp::now()))
        .tools(vec![Tool::WebSearch(WebSearchTool::default())])
        .reasoning(
            ReasoningArgs::default()
                .effort(ReasoningEffort::from(args.reasoning_effort))
                .build()?,
        )
        .text(ResponseTextParam::from(ResponseFormatJsonSchema {
            description: Some(SCHEMA_DESCRIPTION.to_owned()),
            name: SCHEMA_NAME.to_owned(),
            schema: serde_json::from_str(SCHEMA)?,
            strict: Some(true),
        }))
        .build()?;

    // Wait for the research and the answer, giving up if they take too long.
    let symbol = &mover.contract.symbol;
    let response = time::timeout(ASSESSMENT_TIMEOUT, client.responses().create(request))
        .await
        .map_err(|_| {
            format!(
                "The assessment of {symbol} took longer than {} seconds.",
                ASSESSMENT_TIMEOUT.as_secs(),
            )
        })??;

    // Read the answer, which a refusal or an incomplete response lacks.
    let text = response.output_text().ok_or_else(|| {
        format!(
            "The model gave no assessment of {symbol} (status: {:?}).",
            response.status,
        )
    })?;
    Ok(parse_assessment(&text)?)
}

// Describe a mover and its prices for the model, saying so when a figure is unknown.
fn prompt(mover: &Mover, now: Timestamp) -> String {
    let quote = mover.quote.as_ref();
    let figure = |value: Option<String>| value.unwrap_or_else(|| "unknown".to_owned());
    let price = |price: Option<f64>| figure(price.map(|price| format!("${price:.2}")));

    format!(
        concat!(
            "Stock: {}\n",
            "Current time: {} Eastern\n",
            "Previous close: {}\n",
            "Last price: {}\n",
            "Change since the previous close: {}\n",
            "Shares traded today: {}\n",
        ),
        mover.contract.symbol,
        eastern_time(now).strftime("%Y-%m-%d %H:%M"),
        price(quote.and_then(|quote| quote.close)),
        price(quote.and_then(|quote| quote.last)),
        figure(
            mover
                .change_percent()
                .map(|change| format!("{change:+.2}%")),
        ),
        figure(
            quote
                .and_then(|quote| quote.volume)
                .map(|volume| format!("{volume:.0}")),
        ),
    )
}

// Parse the model's answer, which follows the schema.
fn parse_assessment(text: &str) -> serde_json::Result<Assessment> {
    serde_json::from_str(text)
}

#[cfg(test)]
mod tests {
    use super::{Args, Assessment, Effort, SCHEMA, Verdict, parse_assessment, prompt};
    use crate::screener::Mover;
    use clap::Parser;
    use ibapi::{contracts::Contract, market_data::realtime::Quote};
    use jiff::Timestamp;

    // This parser exposes the assessment arguments for focused tests.
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn default_args() {
        // Confirm the command line and the bot get the same defaults.
        let cli = TestCli::try_parse_from(["screen"]).unwrap();

        assert_eq!(cli.args, Args::default());
        assert_eq!(cli.args.model, "gpt-6.3-astra");
        assert_eq!(cli.args.reasoning_effort, Effort::High);
    }

    #[test]
    fn explicit_args() {
        // Confirm the model and reasoning effort can be chosen, but only from the listed levels.
        let cli = TestCli::try_parse_from([
            "screen",
            "--assessment-model",
            "gpt-5.2-pro",
            "--assessment-reasoning-effort",
            "high",
        ])
        .unwrap();

        assert_eq!(cli.args.model, "gpt-5.2-pro");
        assert_eq!(cli.args.reasoning_effort, Effort::High);
        assert!(
            TestCli::try_parse_from(["screen", "--assessment-reasoning-effort", "extreme"])
                .is_err(),
        );
    }

    #[test]
    fn describe_the_move() {
        // Confirm the prompt gives the prices in Eastern time and the change since the close.
        let mut quote = Quote::default();
        quote.last = Some(112.0_f64);
        quote.close = Some(100.0_f64);
        quote.volume = Some(1_234_567.0_f64);
        let mover = Mover {
            contract: Contract::stock("NVDA").build(),
            quote: Some(quote),
        };
        let now = "2026-12-14T15:15:00Z".parse::<Timestamp>().unwrap();

        assert_eq!(
            prompt(&mover, now),
            concat!(
                "Stock: NVDA\n",
                "Current time: 2026-12-14 10:15 Eastern\n",
                "Previous close: $100.00\n",
                "Last price: $112.00\n",
                "Change since the previous close: +12.00%\n",
                "Shares traded today: 1234567\n",
            ),
        );
    }

    #[test]
    fn describe_unknown_figures() {
        // Confirm figures missing from the quote are called unknown rather than left out.
        let mover = Mover {
            contract: Contract::stock("AAPL").build(),
            quote: None,
        };
        let now = "2026-07-01T14:00:00Z".parse::<Timestamp>().unwrap();

        assert_eq!(
            prompt(&mover, now),
            concat!(
                "Stock: AAPL\n",
                "Current time: 2026-07-01 10:00 Eastern\n",
                "Previous close: unknown\n",
                "Last price: unknown\n",
                "Change since the previous close: unknown\n",
                "Shares traded today: unknown\n",
            ),
        );
    }

    #[test]
    fn parse_both_verdicts() {
        // Confirm answers in the schema's shape parse into assessments.
        assert_eq!(
            parse_assessment(
                r#"{"verdict":"overreacted","explanation":"Why.","sources":["https://a.example"]}"#,
            )
            .unwrap(),
            Assessment {
                verdict: Verdict::Overreacted,
                explanation: "Why.".to_owned(),
                sources: vec!["https://a.example".to_owned()],
            },
        );
        assert_eq!(
            parse_assessment(r#"{"verdict":"did_not_overreact","explanation":"","sources":[]}"#)
                .unwrap()
                .verdict,
            Verdict::DidNotOverreact,
        );
    }

    #[test]
    fn reject_answers_outside_the_schema() {
        // Confirm an unknown verdict or a missing field is an error rather than a guess.
        assert!(parse_assessment(r#"{"verdict":"maybe","explanation":"","sources":[]}"#).is_err());
        assert!(parse_assessment(r#"{"verdict":"overreacted","sources":[]}"#).is_err());
        assert!(parse_assessment("not JSON").is_err());
    }

    #[test]
    fn schema_matches_the_verdicts() {
        // Confirm the schema offers exactly the verdicts the parser accepts, and requires every
        // field.
        let schema: serde_json::Value = serde_json::from_str(SCHEMA).unwrap();
        for verdict in schema["properties"]["verdict"]["enum"].as_array().unwrap() {
            let answer = format!(r#"{{"verdict":{verdict},"explanation":"","sources":[]}}"#);
            assert!(parse_assessment(&answer).is_ok());
        }
        assert_eq!(
            schema["required"],
            serde_json::json!(["verdict", "explanation", "sources"]),
        );
    }
}
