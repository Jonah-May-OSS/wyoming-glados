use regex::{Captures, Regex};
use std::sync::LazyLock;

// Longest suffixes come first, e.g. kWh before kW.
const UNITS: &[(&str, &str, &str)] = &[
    ("km/h", "kilometer per hour", "kilometers per hour"),
    ("lbs", "pound", "pounds"),
    ("gal", "gallon", "gallons"),
    ("kph", "kilometer per hour", "kilometers per hour"),
    ("mph", "mile per hour", "miles per hour"),
    ("m/s", "meter per second", "meters per second"),
    ("°C", "degree Celsius", "degrees Celsius"),
    ("°F", "degree Fahrenheit", "degrees Fahrenheit"),
    ("sec", "second", "seconds"),
    ("min", "minute", "minutes"),
    ("hrs", "hour", "hours"),
    ("kHz", "kilohertz", "kilohertz"),
    ("MHz", "megahertz", "megahertz"),
    ("GHz", "gigahertz", "gigahertz"),
    ("kWh", "kilowatt hour", "kilowatt hours"),
    ("mAh", "milliamp hour", "milliamp hours"),
    ("mg", "milligram", "milligrams"),
    ("kg", "kilogram", "kilograms"),
    ("lb", "pound", "pounds"),
    ("oz", "ounce", "ounces"),
    ("mm", "millimeter", "millimeters"),
    ("cm", "centimeter", "centimeters"),
    ("km", "kilometer", "kilometers"),
    ("in", "inch", "inches"),
    ("ft", "foot", "feet"),
    ("yd", "yard", "yards"),
    ("mi", "mile", "miles"),
    ("ml", "milliliter", "milliliters"),
    ("mL", "milliliter", "milliliters"),
    ("°", "degree", "degrees"),
    ("ms", "millisecond", "milliseconds"),
    ("hr", "hour", "hours"),
    ("Hz", "hertz", "hertz"),
    ("kW", "kilowatt", "kilowatts"),
    ("KB", "kilobyte", "kilobytes"),
    ("MB", "megabyte", "megabytes"),
    ("GB", "gigabyte", "gigabytes"),
    ("TB", "terabyte", "terabytes"),
    ("g", "gram", "grams"),
    ("t", "tonne", "tonnes"),
    ("m", "meter", "meters"),
    ("l", "liter", "liters"),
    ("L", "liter", "liters"),
    ("%", "percent", "percent"),
    ("h", "hour", "hours"),
    ("W", "watt", "watts"),
    ("V", "volt", "volts"),
    ("A", "amp", "amps"),
];

static QUANTITY: LazyLock<Regex> = LazyLock::new(|| {
    let units = UNITS
        .iter()
        .map(|(unit, _, _)| regex::escape(unit))
        .collect::<Vec<_>>();
    Regex::new(&format!(
        r"(?:^|[^\pL\pN_])(-?\d+(?:[.,]\d+)*)(\s?)({})(?:$|[^\pL\pN_/])",
        units.join("|")
    ))
    .unwrap()
});
static RANGE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\d)[ \t]*[–—][ \t]*").unwrap());
static DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d").unwrap());
static COMMA_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*,(?:\s*,)+").unwrap());
static COMMA_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",\s*([.!?…]|$)").unwrap());

fn horizontal(c: &char) -> bool {
    matches!(c, ' ' | '\t')
}

fn pause_dashes(text: &str) -> String {
    let chars: Vec<_> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        while chars.get(i).is_some_and(horizontal) {
            i += 1;
        }
        let dash = i;
        match chars.get(i) {
            Some('—' | '–' | '―') => i += 1,
            Some('-') => {
                while chars.get(i) == Some(&'-') {
                    i += 1;
                }
            }
            _ => {
                if i < chars.len() {
                    i += 1;
                }
                out.extend(&chars[start..i]);
                continue;
            }
        }
        let after = i;
        while chars.get(i).is_some_and(horizontal) {
            i += 1;
        }
        let previous_word = start > 0 && !chars[start - 1].is_whitespace();
        let long = chars[dash] != '-' || after - dash >= 2;
        let end = i == chars.len() || chars[i..] == ['\n'];
        let spaced = dash > start && (end || (i > after && !chars[i].is_whitespace()));
        if previous_word && (long || spaced) {
            out.push_str(", ");
        } else if !previous_word && chars[dash] == '-' && after - dash >= 3 {
            // A run at the start of a line can match after its first hyphen.
            out.extend(&chars[start..=dash]);
            out.push_str(", ");
        } else {
            out.extend(&chars[start..after]);
            i = after;
        }
    }
    out
}

fn expand_units(text: &str) -> String {
    let mut expanded = String::with_capacity(text.len());
    let mut offset = 0;
    while let Some(c) = QUANTITY.captures_at(text, offset) {
        let number = c.get(1).unwrap();
        let end = c.get(3).unwrap().end();
        let unit = &c[3];
        let ambiguous = matches!(
            unit,
            "in" | "A" | "t" | "h" | "m" | "g" | "l" | "L" | "V" | "W" | "min"
        );
        if ambiguous && !c[2].is_empty() {
            expanded.push_str(&text[offset..end]);
        } else {
            expanded.push_str(&text[offset..number.end()]);
            expanded.push(' ');
            let (_, singular, plural) = UNITS.iter().find(|entry| entry.0 == unit).unwrap();
            let word = if matches!(number.as_str().trim_start_matches('-'), "1" | "1.0") {
                singular
            } else {
                plural
            };
            expanded.push_str(word);
        }
        // Leave the trailing delimiter available for the next quantity.
        offset = end;
    }
    expanded.push_str(&text[offset..]);
    expanded
}

pub(super) fn normalize(text: &str) -> String {
    let expanded = expand_units(text);
    let ranges = RANGE.replace_all(&expanded, |c: &Captures| {
        if DIGIT.is_match(&expanded[c.get(0).unwrap().end()..]) {
            format!("{} to ", &c[1])
        } else {
            c[0].to_owned()
        }
    });
    let pauses = pause_dashes(&ranges);
    let commas = COMMA_RUN.replace_all(&pauses, ",");
    COMMA_END.replace_all(&commas, "$1").trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numbers_units_and_pauses() {
        for (input, expected) in [
            (
                "I was able - well, forced really - to relive it.",
                "I was able, well, forced really, to relive it.",
            ),
            ("Wait -- what? He probably -", "Wait, what? He probably"),
            ("5kg—well—1 kg.", "5 kilograms, well, 1 kilogram."),
            (
                "21°C, 2.5 GB, 20%, 3kWh",
                "21 degrees Celsius, 2.5 gigabytes, 20 percent, 3 kilowatt hours",
            ),
            (
                "3 km/h – 60 mph",
                "3 kilometers per hour, 60 miles per hour",
            ),
            ("ages 3–5–7", "ages 3 to 5 to 7"),
            ("5 in the box, 5min", "5 in the box, 5 minutes"),
            ("B2B, mp3s, 1990s, 10s, -5", "B2B, mp3s, 1990s, 10s, -5"),
            (
                "First item\n- second item\n— Hello",
                "First item\n- second item\n— Hello",
            ),
            ("extra,, comma,—!", "extra, comma!"),
            ("-1.0kg and 30 sec.", "-1.0 kilogram and 30 seconds."),
        ] {
            assert_eq!(normalize(input), expected, "{input}");
        }
    }
}
