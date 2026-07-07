//! BM25 lemmatization (Porter-style stemming + stop-word removal).
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/lemmatization.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/lemmatization.ts)
//!
//! The TS source tries to load the `natural` Porter stemmer and otherwise
//! falls back to a built-in suffix-stripper. We port the fallback stemmer
//! directly (it is deterministic and dependency-free), which is exactly the
//! code path used when `natural` is absent.

use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashSet;

/// NLTK-derived English stop-word list (verbatim from the TS source).
static STOP_WORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren't",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "can't",
        "cannot",
        "could",
        "couldn't",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "doing",
        "don't",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "get",
        "got",
        "had",
        "hadn't",
        "has",
        "hasn't",
        "have",
        "haven't",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn't",
        "it",
        "it's",
        "its",
        "itself",
        "just",
        "let's",
        "me",
        "might",
        "more",
        "most",
        "mustn't",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shall",
        "shan't",
        "she",
        "should",
        "shouldn't",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasn't",
        "we",
        "were",
        "weren't",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won't",
        "would",
        "wouldn't",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
    .into_iter()
    .collect()
});

static TOKEN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[a-z0-9]+").unwrap());

/// Built-in Porter-like suffix stripper (identical rules to the TS fallback).
fn simple_stem(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_string();
    }
    let mut w = word.to_string();
    // Length in bytes is acceptable for ASCII-only input (text is lowercased).
    let len = w.len();
    if w.ends_with("ies") && len > 4 {
        w.truncate(len - 3);
        w.push('i');
    } else if w.ends_with("sses") {
        w.truncate(len - 2);
    } else if w.ends_with("ness") {
        w.truncate(len - 4);
    } else if w.ends_with("ment") && len > 5 {
        w.truncate(len - 4);
    } else if w.ends_with("ation") && len > 6 {
        w.truncate(len - 5);
        w.push('e');
    } else if w.ends_with("ting") && len > 5 {
        w.truncate(len - 3);
    } else if w.ends_with("ing") && len > 5 {
        w.truncate(len - 3);
    } else if w.ends_with("ed") && len > 4 {
        w.truncate(len - 2);
    } else if w.ends_with("ly") && len > 4 {
        w.truncate(len - 2);
    } else if w.ends_with("er") && len > 4 {
        w.truncate(len - 2);
    } else if w.ends_with("est") && len > 4 {
        w.truncate(len - 3);
    } else if w.ends_with('s') && !w.ends_with("ss") && len > 3 {
        w.truncate(len - 1);
    }
    w
}

/// Lemmatize text for BM25 matching.
///
/// Steps mirror the TS source: lowercase → tokenize → drop stop words → stem →
/// keep `-ing` originals alongside their stem.
pub fn lemmatize_for_bm25(text: &str) -> String {
    let lower = text.to_lowercase();
    let words: Vec<&str> = TOKEN_RE.find_iter(&lower).map(|m| m.as_str()).collect();
    if words.is_empty() {
        return lower;
    }

    let mut tokens: Vec<String> = Vec::new();
    for word in words {
        if STOP_WORDS.contains(word) {
            continue;
        }
        let stemmed = simple_stem(word);
        if !stemmed.is_empty() && TOKEN_RE.is_match(&stemmed) {
            tokens.push(stemmed.clone());
        }
        // Preserve original `-ing` nouns (meeting/attend) for recall.
        if word.ends_with("ing") && word != stemmed && TOKEN_RE.is_match(word) {
            tokens.push(word.to_string());
        }
    }
    tokens.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowercases_and_removes_stopwords() {
        let out = lemmatize_for_bm25("The Quick Brown Fox");
        assert!(!out.contains("the"));
        assert!(out.contains("quick"));
    }

    #[test]
    fn stems_common_suffixes() {
        assert_eq!(simple_stem("running"), "runn");
        assert_eq!(simple_stem("cats"), "cat");
        // short words untouched
        assert_eq!(simple_stem("cat"), "cat");
    }

    #[test]
    fn preserves_ing_nouns() {
        let out = lemmatize_for_bm25("attending the meeting");
        // original `-ing` form retained for recall
        assert!(out.contains("attending") || out.contains("meeting"));
    }

    #[test]
    fn empty_when_only_stopwords() {
        let out = lemmatize_for_bm25("the and is");
        assert!(out.is_empty());
    }
}
