//! Sentence and clause boundaries shared by successive Wyoming text chunks.

use regex::Regex;
use std::sync::LazyLock;

static BOUNDARY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[.!?…。！？؟।॥]+|[,;:，、؛：]").unwrap());
static ABBREVIATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:(?:\b\p{L}\.){1,4}|\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.)$").unwrap()
});
static DECIMAL_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d\.$").unwrap());
static DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d").unwrap());
static CAPITAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^["'“‘«(\[]*[\p{Lu}\p{Lt}]"#).unwrap());
static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\p{L}[\p{L}\p{M}'’-]*|\d+").unwrap());
static WORD_ASTERISKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\*+([^*]+)\*+").unwrap());
static LINE_ASTERISKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^\s*\*+").unwrap());

pub(super) fn remove_asterisks(text: &str) -> String {
    if !text.contains('*') {
        return text.to_owned();
    }
    let text = WORD_ASTERISKS.replace_all(text, "$1");
    LINE_ASTERISKS.replace_all(&text, "").into_owned()
}

#[derive(Default)]
pub(super) struct Sentences {
    text: String,
    // Skip punctuation already settled on the previous call. Lookahead for a
    // decimal, ellipsis or long clause can span multiple Wyoming frames.
    scan_from: usize,
}

impl Sentences {
    pub(super) fn push<E>(
        &mut self,
        chunk: &str,
        mut emit: impl FnMut(String) -> Result<(), E>,
    ) -> Result<(), E> {
        self.text.push_str(chunk);
        let mut start = 0;
        let mut resume = self.text.len();
        for boundary in BOUNDARY.find_iter(&self.text[self.scan_from..]) {
            let index = self.scan_from + boundary.start();
            let end = self.scan_from + boundary.end();
            let mark = boundary.as_str();
            let candidate = &self.text[start..end];
            let tail = &self.text[end..];
            let rest = tail.trim_start();
            if ",;:，、؛：".contains(mark) {
                if WORD.find_iter(candidate).nth(5).is_none() {
                    continue;
                }
                if tail.is_empty()
                    || (tail.starts_with(char::is_whitespace) && !WORD.is_match(rest))
                {
                    resume = resume.min(index);
                    continue;
                }
                if !tail.starts_with(char::is_whitespace) {
                    continue;
                }
            } else {
                let decimal = DECIMAL_END.is_match(candidate);
                let ellipsis = mark != "." && mark.chars().all(|c| matches!(c, '.' | '…'));
                if ABBREVIATION.is_match(candidate)
                    || (decimal && (rest.is_empty() || DIGIT.is_match(rest)))
                    || (ellipsis && !CAPITAL.is_match(rest))
                {
                    // A new punctuation mark could extend a run at the end,
                    // e.g. an abbreviation followed by an exclamation mark.
                    // A capital or digit can also arrive after whitespace.
                    let waiting_for_capital = ellipsis
                        && rest
                            .chars()
                            .all(|c| matches!(c, '"' | '\'' | '“' | '‘' | '«' | '(' | '['));
                    if tail.is_empty() || (decimal && rest.is_empty()) || waiting_for_capital {
                        resume = resume.min(index);
                    }
                    continue;
                }
            }
            emit(remove_asterisks(candidate.trim()))?;
            start = end;
            resume = self.text.len();
        }
        if start > 0 {
            self.text.drain(..start);
        }
        self.scan_from = resume - start;
        Ok(())
    }

    pub(super) fn finish(&mut self) -> String {
        self.scan_from = 0;
        remove_asterisks(std::mem::take(&mut self.text).trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_and_unicode_boundaries() {
        let mut sentences = Sentences::default();
        let mut result = Vec::new();
        for chunk in [
            "Dr. Smith in the U.S. measured 3.",
            "14. Really?! This is a fairly long opening clause,",
            " and then… ",
            "«",
            "À bientôt！ مرحبا؟ नमस्ते। **Tail**",
        ] {
            sentences
                .push(chunk, |s| {
                    result.push(s);
                    Ok::<_, ()>(())
                })
                .unwrap();
        }
        assert_eq!(
            result,
            [
                "Dr. Smith in the U.S. measured 3.14.",
                "Really?!",
                "This is a fairly long opening clause,",
                "and then…",
                "«À bientôt！",
                "مرحبا؟",
                "नमस्ते।",
            ]
        );
        assert_eq!(sentences.finish(), "Tail");
        assert_eq!(sentences.finish(), "");
    }

    #[test]
    fn retains_pauses_and_short_clauses() {
        let mut sentences = Sentences::default();
        let mut result = Vec::new();
        for chunk in [
            "Something more... ",
            "educational. Short clause, still buffering",
        ] {
            sentences
                .push(chunk, |s| {
                    result.push(s);
                    Ok::<_, ()>(())
                })
                .unwrap();
        }
        assert_eq!(result, ["Something more... educational."]);
        assert_eq!(sentences.finish(), "Short clause, still buffering");
        assert_eq!(
            remove_asterisks("**Important** message"),
            "Important message"
        );
        assert_eq!(remove_asterisks("\n* List item"), " List item");
    }
}
