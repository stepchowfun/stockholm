// Parse a finite nonnegative floating-point command-line argument.
pub fn parse_nonnegative_f64(value: &str) -> Result<f64, String> {
    parse_f64_where(value, |parsed| parsed >= 0.0_f64, "nonnegative")
}

// Parse a percentage in the inclusive range from zero to one hundred.
pub fn parse_percent(value: &str) -> Result<f64, String> {
    parse_f64_where(
        value,
        |parsed| (0.0_f64..=100.0_f64).contains(&parsed),
        "in the range [0, 100]",
    )
}

// Parse a finite floating-point command-line argument that satisfies `accept`, describing the
// requirement it states in the error message otherwise.
pub fn parse_f64_where(
    value: &str,
    accept: impl Fn(f64) -> bool,
    requirement: &str,
) -> Result<f64, String> {
    let parsed = value.parse::<f64>().map_err(|error| error.to_string())?;
    if parsed.is_finite() && accept(parsed) {
        Ok(parsed)
    } else {
        Err(format!("value must be finite and {requirement}"))
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_nonnegative_f64, parse_percent};

    #[test]
    fn reject_nonfinite_and_malformed_values() {
        // Confirm every floating-point parser rejects values that aren't finite numbers.
        for parse in [parse_nonnegative_f64, parse_percent] {
            for value in ["NaN", "infinity", "-infinity", "", "one"] {
                assert!(parse(value).is_err());
            }
        }
    }

    #[test]
    fn bound_floating_point_values() {
        // Confirm each parser's boundaries, including whether they're inclusive.
        assert!(parse_nonnegative_f64("-0.5").is_err());
        assert_eq!(parse_nonnegative_f64("0"), Ok(0.0_f64));
        assert!(parse_percent("-1").is_err());
        assert_eq!(parse_percent("0"), Ok(0.0_f64));
        assert_eq!(parse_percent("100"), Ok(100.0_f64));
        assert!(parse_percent("100.1").is_err());
    }

    #[test]
    fn describe_requirements() {
        // Confirm the error message states the requirement.
        assert_eq!(
            parse_percent("101"),
            Err("value must be finite and in the range [0, 100]".to_string()),
        );
    }
}
