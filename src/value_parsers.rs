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

// Parse a finite positive floating-point command-line argument.
pub fn parse_positive_f64(value: &str) -> Result<f64, String> {
    parse_f64_where(value, |parsed| parsed > 0.0_f64, "greater than zero")
}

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

// Parse a percentage that is strictly positive and at most one hundred.
pub fn parse_positive_percent(value: &str) -> Result<f64, String> {
    parse_f64_where(
        value,
        |parsed| parsed > 0.0_f64 && parsed <= 100.0_f64,
        "in the range (0, 100]",
    )
}

// Parse a strictly positive integer command-line argument.
pub fn parse_positive_usize(value: &str) -> Result<usize, String> {
    let parsed = value.parse::<usize>().map_err(|error| error.to_string())?;
    if parsed == 0 {
        return Err("value must be greater than zero".to_string());
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::{
        parse_nonnegative_f64, parse_percent, parse_positive_f64, parse_positive_percent,
        parse_positive_usize,
    };

    #[test]
    fn reject_nonfinite_and_malformed_values() {
        // Confirm every floating-point parser rejects values that aren't finite numbers.
        for parse in [
            parse_positive_f64,
            parse_nonnegative_f64,
            parse_percent,
            parse_positive_percent,
        ] {
            for value in ["NaN", "infinity", "-infinity", "", "one"] {
                assert!(parse(value).is_err());
            }
        }
    }

    #[test]
    fn bound_floating_point_values() {
        // Confirm each parser's boundaries, including whether they're inclusive.
        assert!(parse_positive_f64("0").is_err());
        assert_eq!(parse_positive_f64("0.5"), Ok(0.5_f64));
        assert!(parse_nonnegative_f64("-0.5").is_err());
        assert_eq!(parse_nonnegative_f64("0"), Ok(0.0_f64));
        assert!(parse_percent("-1").is_err());
        assert_eq!(parse_percent("0"), Ok(0.0_f64));
        assert_eq!(parse_percent("100"), Ok(100.0_f64));
        assert!(parse_percent("100.1").is_err());
        assert!(parse_positive_percent("0").is_err());
        assert_eq!(parse_positive_percent("100"), Ok(100.0_f64));
        assert!(parse_positive_percent("100.1").is_err());
    }

    #[test]
    fn describe_requirements() {
        // Confirm the error message states the requirement.
        assert_eq!(
            parse_percent("101"),
            Err("value must be finite and in the range [0, 100]".to_string()),
        );
    }

    #[test]
    fn bound_integers() {
        // Confirm zero, negative, and fractional integers are rejected.
        assert_eq!(parse_positive_usize("3"), Ok(3));
        for value in ["0", "-1", "1.5"] {
            assert!(parse_positive_usize(value).is_err());
        }
    }
}
