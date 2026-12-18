use crate::{
    market_hours::{SELL_START_TIME, eastern_time},
    screen::Mover,
};
use async_openai::{
    Client,
    config::OpenAIConfig,
    types::responses::{
        CreateResponseArgs, ReasoningArgs, ReasoningEffort, ResponseFormatJsonSchema,
        ResponseTextParam, Tool, WebSearchTool,
    },
};
use clap::{Args as ClapArgs, ValueEnum};
use futures::future::join_all;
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
// 8 minutes. A connection that stalls without failing is only caught by this timeout, so it's short
// enough to leave the bot time to retry within its daily screening window.
const ASSESSMENT_TIMEOUT: Duration = Duration::from_mins(15);

// This names and describes the structured output for the model.
const SCHEMA_NAME: &str = "overreaction_assessment";
const SCHEMA_DESCRIPTION: &str = "Whether the market overreacted to the news behind a move";

// This JSON schema gives the shape of the model's answer, which strict structured outputs enforce.
// The model writes the fields in this order, so it lays out its evidence and reasoning before it
// commits to a verdict.
const SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "sources": {
      "type": "array",
      "items": { "type": "string" },
      "description": "URLs of the sources relied on"
    },
    "explanation": {
      "type": "string",
      "description": "A comprehensive explanation of the judgment"
    },
    "price_target": {
      "type": "number",
      "description": "The expected price in dollars when the trader sells, later today"
    },
    "verdict": {
      "type": "string",
      "enum": ["overreacted", "did_not_overreact"],
      "description": "Whether the market overreacted to the news behind the move"
    },
    "confidence": {
      "type": "string",
      "enum": ["low", "medium", "high"],
      "description": "How confident the verdict is"
    }
  },
  "required": ["sources", "explanation", "price_target", "verdict", "confidence"],
  "additionalProperties": false
}"#;

// These instructions give the model its role. The input gives it the task.
const INSTRUCTIONS: &str = "\
You are a research analyst for a trader who places directional options bets on US stocks that \
moved sharply since the previous close, buying in the morning and selling the same afternoon.";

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
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Assessment {
    // Whether the market overreacted to the news behind the move
    pub verdict: Verdict,

    // How confident the model is in its verdict
    pub confidence: Confidence,

    // Why the model reached its verdict
    pub explanation: String,

    // The price in dollars at which the model expects the stock to trade when the bot sells, later
    // the same day. Asking for it makes the model commit to how far the move will go, even though
    // nothing uses it yet.
    pub price_target: f64,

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

// This level says how confident the model is in its verdict.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

// Describe a confidence level in words.
impl fmt::Display for Confidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Confidence::Low => "low",
            Confidence::Medium => "medium",
            Confidence::High => "high",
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

// Assess every mover at once, returning each one's assessment, or why it failed, in order.
pub async fn assess_all<'a>(
    client: &Client<OpenAIConfig>,
    args: &Args,
    movers: impl IntoIterator<Item = &'a Mover>,
) -> Vec<Result<Assessment, Box<dyn Error + Send + Sync>>> {
    join_all(movers.into_iter().map(|mover| assess(client, args, mover))).await
}

// Have the model research the news behind a mover's move and judge whether the market overreacted.
pub async fn assess(
    client: &Client<OpenAIConfig>,
    args: &Args,
    mover: &Mover,
) -> Result<Assessment, Box<dyn Error + Send + Sync>> {
    // Let the model search the web as much as it needs, then require an answer in the schema.
    let request = CreateResponseArgs::default()
        .model(args.model.clone())
        .instructions(INSTRUCTIONS)
        .input(assessment_request(mover, Timestamp::now()))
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

// Ask for an assessment of a mover: describe its move, saying so when a figure is unknown, and
// explain what to research, how to judge the move, and what to answer with.
fn assessment_request(mover: &Mover, now: Timestamp) -> String {
    // Fill in the figures for the template.
    let figure = |value: Option<String>| value.unwrap_or_else(|| "unknown".to_owned());
    let price = |price: Option<f64>| figure(price.map(|price| format!("${price:.2}")));
    let symbol = &mover.contract.symbol;
    let time = eastern_time(now).strftime("%Y-%m-%d %H:%M");
    let sell_time = SELL_START_TIME.strftime("%-I:%M %p");
    let previous_close = price(mover.quote.close);
    let last_price = price(mover.quote.last);
    let change = figure(
        mover
            .change_percent()
            .map(|change| format!("{change:+.2}%")),
    );

    format!(
        "\
Assess the move in {symbol}. It's {time} Eastern.

Previous close: {previous_close}
Last price: {last_price}
Change since the previous close: {change}

Use web search to find the news or events that drove the move, such as earnings, guidance, company \
announcements, filings, analyst actions, or sector and macroeconomic news. Then judge whether the \
market overreacted: whether the move is larger than the news justifies, so that a partial reversal \
between now and {sell_time} Eastern today is more likely than a continuation. The trader sells at \
{sell_time}, so judge only that window, not the rest of the session or later days. Weigh the size \
of the move against the substance of the news, how much of the news was already expected, how much \
the stock usually moves over a few hours, how its peers and the broader market are moving, and any \
events scheduled before {sell_time} that could move the stock, such as economic data, speeches, or \
company events.

If you can't find a clear catalyst, say so, and judge whether a move of that size without clear \
news is likely to hold until {sell_time}.

Also estimate the price at which {symbol} will trade at {sell_time} Eastern today.

Give the URLs of the sources you relied on, an explanation, your price target, your verdict, and \
how confident you are in it (low, medium, or high). In the explanation, work through the evidence \
before you reach a conclusion. Make it comprehensive: cover the catalyst you found, how the move \
compares with the news, the stock's usual volatility, and its peers, and what your price target is \
based on, naming the specific facts you relied on.",
    )
}

// Parse the model's answer, which follows the schema.
fn parse_assessment(text: &str) -> serde_json::Result<Assessment> {
    serde_json::from_str(text)
}

#[cfg(test)]
mod tests {
    use super::{
        Args, Assessment, Confidence, Effort, SCHEMA, Verdict, assessment_request, parse_assessment,
    };
    use crate::{options::tests::quoted_put, screen::Mover};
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
    fn describe_known_figures() {
        // Confirm the request names the stock and gives the time in Eastern time, the prices, and
        // the change since the close, then asks about the window until the bot sells. The whole
        // request is spelled out, so this shows exactly what the model is asked.
        let mut quote = Quote::default();
        quote.last = Some(112.0_f64);
        quote.close = Some(100.0_f64);
        let mover = Mover {
            contract: Contract::stock("NVDA").build(),
            quote,
            option: quoted_put("NVDA", 1.9_f64, 2.1_f64),
        };
        let now = "2026-12-14T15:15:00Z".parse::<Timestamp>().unwrap();

        assert_eq!(
            assessment_request(&mover, now),
            concat!(
                "Assess the move in NVDA. It's 2026-12-14 10:15 Eastern.\n\n",
                "Previous close: $100.00\n",
                "Last price: $112.00\n",
                "Change since the previous close: +12.00%\n\n",
                "Use web search to find the news or events that drove the move, such as earnings, ",
                "guidance, company announcements, filings, analyst actions, or sector and ",
                "macroeconomic news. Then judge whether the market overreacted: whether the move ",
                "is larger than the news justifies, so that a partial reversal between now and ",
                "1:30 PM Eastern today is more likely than a continuation. The trader sells at ",
                "1:30 PM, so judge only that window, not the rest of the session or later days. ",
                "Weigh the size of the move against the substance of the news, how much of the ",
                "news was already expected, how much the stock usually moves over a few hours, ",
                "how its peers and the broader market are moving, and any events scheduled before ",
                "1:30 PM that could move the stock, such as economic data, speeches, or company ",
                "events.\n\n",
                "If you can't find a clear catalyst, say so, and judge whether a move of that ",
                "size without clear news is likely to hold until 1:30 PM.\n\n",
                "Also estimate the price at which NVDA will trade at 1:30 PM Eastern today.\n\n",
                "Give the URLs of the sources you relied on, an explanation, your price target, ",
                "your verdict, and how confident you are in it (low, medium, or high). In the ",
                "explanation, work through the evidence before you reach a conclusion. Make it ",
                "comprehensive: cover the catalyst you found, how the move compares with the ",
                "news, the stock's usual volatility, and its peers, and what your price target is ",
                "based on, naming the specific facts you relied on.",
            ),
        );
    }

    #[test]
    fn describe_unknown_figures() {
        // Confirm figures missing from the quote are called unknown rather than left out.
        let mover = Mover {
            contract: Contract::stock("AAPL").build(),
            quote: Quote::default(),
            option: quoted_put("AAPL", 1.9_f64, 2.1_f64),
        };
        let now = "2026-07-01T14:00:00Z".parse::<Timestamp>().unwrap();

        assert!(assessment_request(&mover, now).starts_with(concat!(
            "Assess the move in AAPL. It's 2026-07-01 10:00 Eastern.\n\n",
            "Previous close: unknown\n",
            "Last price: unknown\n",
            "Change since the previous close: unknown\n\n",
        )));
    }

    #[test]
    fn parse_both_verdicts() {
        // Confirm answers in the schema's shape parse into assessments.
        assert_eq!(
            parse_assessment(concat!(
                r#"{"verdict":"overreacted","confidence":"high","explanation":"Why.","#,
                r#""price_target":101.5,"sources":["https://a.example"]}"#,
            ))
            .unwrap(),
            Assessment {
                verdict: Verdict::Overreacted,
                confidence: Confidence::High,
                explanation: "Why.".to_owned(),
                price_target: 101.5_f64,
                sources: vec!["https://a.example".to_owned()],
            },
        );
        assert_eq!(
            parse_assessment(concat!(
                r#"{"verdict":"did_not_overreact","confidence":"low","explanation":"","#,
                r#""price_target":20,"sources":[]}"#,
            ))
            .unwrap()
            .verdict,
            Verdict::DidNotOverreact,
        );
    }

    #[test]
    fn reject_answers_outside_the_schema() {
        // Confirm an unknown verdict or confidence, a missing field, or a target that isn't a
        // number is an error rather than a guess.
        let answer = |verdict: &str, confidence: &str, target: &str| {
            format!(
                concat!(
                    r#"{{"verdict":{},"confidence":{},"explanation":"","#,
                    r#""price_target":{},"sources":[]}}"#,
                ),
                verdict,
                confidence,
                target,
            )
        };

        assert!(parse_assessment(&answer(r#""overreacted""#, r#""high""#, "1")).is_ok());
        assert!(parse_assessment(&answer(r#""maybe""#, r#""high""#, "1")).is_err());
        assert!(parse_assessment(&answer(r#""overreacted""#, r#""certain""#, "1")).is_err());
        assert!(parse_assessment(&answer(r#""overreacted""#, r#""high""#, r#""$1""#)).is_err());
        assert!(
            parse_assessment(r#"{"verdict":"overreacted","explanation":"","sources":[]}"#).is_err(),
        );
        assert!(parse_assessment("not JSON").is_err());
    }

    #[test]
    fn schema_matches_the_verdicts_and_confidence_levels() {
        // Confirm the schema offers exactly the verdicts and confidence levels the parser accepts,
        // and requires every field.
        let schema: serde_json::Value = serde_json::from_str(SCHEMA).unwrap();
        for verdict in schema["properties"]["verdict"]["enum"].as_array().unwrap() {
            for confidence in schema["properties"]["confidence"]["enum"]
                .as_array()
                .unwrap()
            {
                let answer = format!(
                    concat!(
                        r#"{{"verdict":{},"confidence":{},"explanation":"","#,
                        r#""price_target":1,"sources":[]}}"#,
                    ),
                    verdict,
                    confidence,
                );
                assert!(parse_assessment(&answer).is_ok());
            }
        }
        assert_eq!(
            schema["required"],
            serde_json::json!([
                "sources",
                "explanation",
                "price_target",
                "verdict",
                "confidence",
            ]),
        );
    }

    #[test]
    fn schema_asks_for_the_verdict_after_the_explanation() {
        // Confirm parsing the schema keeps its fields in order, since the model answers in that
        // order.
        let schema: serde_json::Value = serde_json::from_str(SCHEMA).unwrap();
        let fields = schema["properties"].as_object().unwrap().keys();

        assert!(fields.eq([
            "sources",
            "explanation",
            "price_target",
            "verdict",
            "confidence",
        ]));
    }
}
