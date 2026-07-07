//! Entity extraction from text using regex heuristics.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/entity_extraction.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/entity_extraction.ts)
//!
//! The TS source uses the `compromise` NLP package when available and otherwise
//! falls back to regex-only extraction. We port the regex fallback directly —
//! it is deterministic and dependency-free, matching the "compromise not
//! installed" code path. Entity types extracted: `PROPER`, `QUOTED`, `TOPIC`,
//! `IDENTIFIER`.

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Filter lists (verbatim from the TS source / Python original)
// ---------------------------------------------------------------------------

static GENERIC_HEADS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "thing stuff way time experience situation case fact matter issue idea thought feeling place area part kind type sort lot bit day year week month moment instance example technique method approach process step tool result outcome goal task item topic scale size level degree amount number style look color colour shape form piece section side end edge surface point"
        .split_whitespace()
        .collect()
});

static NON_SPECIFIC_ADJ: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "many few several some any all most more less much little enough various numerous multiple countless great good bad nice terrible awful awesome amazing wonderful horrible excellent poor best worst fine okay new old recent past future current previous next last first latest early late former modern ancient big small large tiny huge enormous long short tall high low wide narrow thick thin deep shallow similar different same other another such certain important main major minor key primary real actual true whole entire full complete total basic simple interesting boring exciting special particular general common unique rare typical usual normal regular possible likely potential available necessary only solo individual team group joint collaborative final initial side top"
        .split_whitespace()
        .collect()
});

static TOPIC_PREFIX_WORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "a an the my your our their his her its this that these those"
        .split_whitespace()
        .collect()
});

static GENERIC_ENDINGS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "work works job jobs task tasks stuff things thing info information details data content material materials activities activity efforts effort options option choices choice results result output outputs products product items item"
        .split_whitespace()
        .collect()
});

static GENERIC_CAPS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "works items things stuff resources options tips ideas steps ways methods tools features benefits examples details notes instructions guidelines recommendations suggestions overview summary conclusion introduction pros cons advantages disadvantages"
        .split_whitespace()
        .collect()
});

static GENERIC_SINGLE_ENTITY_TERMS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    "user assistant agent customer client person people human memory message conversation chat session system top"
        .split_whitespace()
        .collect()
});

static FORMATTING_MARKERS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "*", "-", "+", "\u{2022}", "\u{2013}", "\u{2014}", "#", "##", "###", "**", "__",
    ]
    .into_iter()
    .collect()
});

static INNER_CONNECTORS: Lazy<HashSet<&'static str>> =
    Lazy::new(|| ["of", "the", "in", "for", "at"].into_iter().collect());

// Compiled regexes
static RE_DOUBLE_QUOTE: Lazy<Regex> = Lazy::new(|| Regex::new(r#""([^"]+)""#).unwrap());
// Lookahead-free variant of the TS single-quote regex. The bracket and brace
// inside the leading class are escaped to keep the parser unambiguous.
static RE_SINGLE_QUOTE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:^|[\s(\[\{,;])'([^']+)'(?:[\s.,;:!?)\]\}]|$)").unwrap());
static RE_IDENTIFIER: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+\b").unwrap());
static RE_TOKENIZE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)*|\d[\d,]*(?:\.\d+)?|[,:;.!?&]").unwrap()
});
static RE_COMPOUND: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b([A-Z][a-z]+(?:\s+(?:of|the|for|in)\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")
        .unwrap()
});
static RE_LOWER_COMPOUND: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b([a-z]+(?:\s+[a-z]+){1,3})\b").unwrap());
static RE_METRIC: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\d[\d,]*(?:\.\d+)?$").unwrap());
static RE_ARTIFACT_STAR: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s\*\s|\s\*$|^\*\s").unwrap());
static RE_LEAD_BULLET: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[\u{2022}\-+\u{2013}\u{2014}]").unwrap());
static RE_COORD_NAME: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b[A-Z][\w-]+\s+and\s+[A-Z][\w-]+\b").unwrap());

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// The kind of an [`ExtractedEntity`] (mirrors the TS union).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityType {
    Proper,
    Quoted,
    Topic,
    Identifier,
}

/// An extracted entity span (mirrors `ExtractedEntity`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedEntity {
    #[serde(rename = "type")]
    pub kind: EntityType,
    pub text: String,
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn has_artifacts(txt: &str) -> bool {
    if txt.contains("**") || txt.contains("__") || txt.contains(":*") {
        return true;
    }
    if RE_ARTIFACT_STAR.is_match(txt) {
        return true;
    }
    if txt.contains("  ") || txt.contains('\n') || txt.contains('\t') {
        return true;
    }
    if txt.chars().count() > 100 {
        return true;
    }
    if RE_LEAD_BULLET.is_match(txt) {
        return true;
    }
    false
}

fn strip_generic_ending(words: &[String]) -> Vec<String> {
    if words.len() <= 1 {
        return words.to_vec();
    }
    if let Some(last) = words.last() {
        if GENERIC_ENDINGS.contains(last.as_str()) && words.len() > 2 {
            return words[..words.len() - 1].to_vec();
        }
    }
    words.to_vec()
}

fn strip_topic_prefix(words: &[String]) -> Vec<String> {
    let mut start = 0;
    while start < words.len() && TOPIC_PREFIX_WORDS.contains(words[start].to_lowercase().as_str()) {
        start += 1;
    }
    words[start..].to_vec()
}

fn clean_token(token: &str) -> String {
    // strip leading/trailing non-[word/dot] chars
    let re = Regex::new(r"^[^\w.]+|[^\w.]+$").unwrap();
    re.replace_all(token, "").to_string()
}

fn tokenize(text: &str) -> Vec<String> {
    RE_TOKENIZE
        .find_iter(text)
        .map(|m| m.as_str().to_string())
        .collect()
}

fn is_capitalized(token: &str) -> bool {
    token.starts_with(|c: char| c.is_ascii_uppercase())
        && token.chars().any(|c| c.is_ascii_alphabetic())
}

fn has_internal_cap_or_digit(token: &str) -> bool {
    let has_digit = token.chars().any(|c| c.is_ascii_digit());
    let rest_upper = token.chars().skip(1).any(|c| c.is_ascii_uppercase());
    let all_caps = {
        let uppers: String = token.chars().filter(|c| c.is_ascii_uppercase()).collect();
        uppers.len() >= 2
            && uppers.len() == token.chars().filter(|c| c.is_ascii_alphabetic()).count()
    };
    has_digit || rest_upper || all_caps
}

fn is_bad_single_name_token(token: &str) -> bool {
    let lower = token.to_lowercase();
    GENERIC_SINGLE_ENTITY_TERMS.contains(lower.as_str()) || GENERIC_CAPS.contains(lower.as_str())
}

fn looks_like_metric_count(token: &str) -> bool {
    RE_METRIC.is_match(token)
}

fn is_metric_list_context(tokens: &[String], idx: usize) -> bool {
    let prev = if idx > 0 {
        tokens.get(idx - 1).map(String::as_str).unwrap_or("")
    } else {
        ""
    };
    let next = tokens.get(idx + 1).map(String::as_str).unwrap_or("");
    matches!(prev, ":" | "," | ";") || matches!(next, "," | ";")
}

fn is_sentence_start(tokens: &[String], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = &tokens[idx - 1];
    matches!(prev.as_str(), "." | "!" | "?" | ":") || FORMATTING_MARKERS.contains(prev.as_str())
}

fn is_list_item_name_token(tokens: &[String], idx: usize) -> bool {
    let token = clean_token(&tokens[idx]);
    if !is_capitalized(&token) || is_bad_single_name_token(&token) {
        return false;
    }
    let next = tokens
        .get(idx + 1)
        .map(|t| clean_token(t))
        .unwrap_or_default();
    if !looks_like_metric_count(&next) {
        return false;
    }
    is_metric_list_context(tokens, idx) || is_metric_list_context(tokens, idx + 1)
}

fn is_name_token(tokens: &[String], idx: usize) -> bool {
    let token = clean_token(&tokens[idx]);
    if token.is_empty() || !is_capitalized(&token) || is_bad_single_name_token(&token) {
        return false;
    }
    if has_internal_cap_or_digit(&token) || is_list_item_name_token(tokens, idx) {
        return true;
    }
    !is_sentence_start(tokens, idx)
}

fn clean_entity_text(text: &str) -> String {
    let re_stars = Regex::new(r"^\*+\s*|\s*\*+$").unwrap();
    let re_colon = Regex::new(r"\s*:+$").unwrap();
    let re_numbered = Regex::new(r"^\d+\s*\.\s*").unwrap();
    let re_trailing_num = Regex::new(r"\s+\d[\d,]*(?:\.\d+)?$").unwrap();
    let re_punct = Regex::new(r"[.,;!?]+$").unwrap();
    let re_ws = Regex::new(r"\s+").unwrap();

    let s = re_stars.replace_all(text, "");
    let s = re_colon.replace_all(&s, "");
    let s = re_numbered.replace_all(&s, "");
    let s = re_trailing_num.replace_all(&s, "");
    let s = re_punct.replace_all(&s, "");
    let s = s.trim();
    re_ws.replace_all(s, " ").to_string()
}

fn is_coordinated_name_topic(text: &str) -> bool {
    RE_COORD_NAME.is_match(text)
}

// ---------------------------------------------------------------------------
// Extraction strategies
// ---------------------------------------------------------------------------

fn extract_quoted(text: &str) -> Vec<ExtractedEntity> {
    let mut entities = Vec::new();
    for caps in RE_DOUBLE_QUOTE.captures_iter(text) {
        if let Some(m) = caps.get(1) {
            let inner = m.as_str().trim();
            if inner.chars().count() > 2 {
                entities.push(ExtractedEntity {
                    kind: EntityType::Quoted,
                    text: inner.to_string(),
                });
            }
        }
    }
    for caps in RE_SINGLE_QUOTE.captures_iter(text) {
        if let Some(m) = caps.get(1) {
            let inner = m.as_str().trim();
            if inner.chars().count() > 2 {
                entities.push(ExtractedEntity {
                    kind: EntityType::Quoted,
                    text: inner.to_string(),
                });
            }
        }
    }
    entities
}

fn extract_identifiers(text: &str) -> Vec<ExtractedEntity> {
    RE_IDENTIFIER
        .find_iter(text)
        .map(|m| ExtractedEntity {
            kind: EntityType::Identifier,
            text: m.as_str().to_string(),
        })
        .collect()
}

fn extract_proper(text: &str) -> Vec<ExtractedEntity> {
    let tokens = tokenize(text);
    let mut entities = Vec::new();
    let mut i = 0;

    while i < tokens.len() {
        let token = clean_token(&tokens[i]);
        let next = tokens.get(i + 1).cloned().unwrap_or_default();
        let after_next = tokens
            .get(i + 2)
            .map(|t| clean_token(t))
            .unwrap_or_default();

        // `Token & Token` coordination.
        if !token.is_empty()
            && next == "&"
            && !after_next.is_empty()
            && is_capitalized(&token)
            && is_capitalized(&after_next)
            && !is_bad_single_name_token(&token)
            && !is_bad_single_name_token(&after_next)
        {
            entities.push(ExtractedEntity {
                kind: EntityType::Proper,
                text: clean_entity_text(&format!("{token} & {after_next}")),
            });
            i += 3;
            continue;
        }

        if !is_name_token(&tokens, i) {
            i += 1;
            continue;
        }

        let mut span = vec![clean_token(&tokens[i])];
        let mut j = i + 1;
        while j < tokens.len() {
            let current = clean_token(&tokens[j]);
            if is_name_token(&tokens, j) {
                span.push(current);
                j += 1;
                continue;
            }
            if INNER_CONNECTORS.contains(current.to_lowercase().as_str())
                && j + 1 < tokens.len()
                && is_name_token(&tokens, j + 1)
            {
                span.push(current);
                span.push(clean_token(&tokens[j + 1]));
                j += 2;
                continue;
            }
            break;
        }

        let phrase = clean_entity_text(&span.join(" "));
        if phrase.chars().count() > 2 {
            entities.push(ExtractedEntity {
                kind: EntityType::Proper,
                text: phrase,
            });
        }
        i = j.max(i + 1);
    }

    entities
}

/// Regex-only compound extraction (the TS fallback when `compromise` is absent).
fn extract_compounds_regex(text: &str) -> Vec<ExtractedEntity> {
    let mut entities = Vec::new();

    // Capitalized multi-word sequences.
    for caps in RE_COMPOUND.captures_iter(text) {
        if let Some(m) = caps.get(1) {
            let phrase = m.as_str().trim();
            if phrase.chars().count() > 3 && phrase.contains(' ') {
                let words: Vec<String> = phrase.split_whitespace().map(str::to_string).collect();
                if let Some(head) = words.last() {
                    if !GENERIC_HEADS.contains(head.to_lowercase().as_str()) {
                        let filtered: Vec<String> = words
                            .iter()
                            .filter(|w| !NON_SPECIFIC_ADJ.contains(w.to_lowercase().as_str()))
                            .cloned()
                            .collect();
                        let cleaned = strip_generic_ending(&strip_topic_prefix(&filtered));
                        if cleaned.len() >= 2 {
                            entities.push(ExtractedEntity {
                                kind: EntityType::Topic,
                                text: clean_entity_text(&cleaned.join(" ")),
                            });
                        }
                    }
                }
            }
        }
    }

    // Lowercase compound patterns (machine learning, deep learning, ...).
    for caps in RE_LOWER_COMPOUND.captures_iter(text) {
        if let Some(m) = caps.get(1) {
            let phrase = m.as_str().trim();
            let words: Vec<String> = phrase.split_whitespace().map(str::to_string).collect();
            if (2..=4).contains(&words.len()) && phrase.chars().count() > 5 {
                if let Some(head) = words.last() {
                    let all_generic = words.iter().all(|w| {
                        NON_SPECIFIC_ADJ.contains(w.to_lowercase().as_str())
                            || GENERIC_HEADS.contains(w.to_lowercase().as_str())
                    });
                    if !all_generic && !GENERIC_HEADS.contains(head.to_lowercase().as_str()) {
                        let has_content_word = words.iter().any(|w| {
                            !NON_SPECIFIC_ADJ.contains(w.to_lowercase().as_str())
                                && !GENERIC_HEADS.contains(w.to_lowercase().as_str())
                                && w.chars().count() > 2
                        });
                        if has_content_word {
                            let filtered: Vec<String> = words
                                .iter()
                                .filter(|w| !NON_SPECIFIC_ADJ.contains(w.to_lowercase().as_str()))
                                .cloned()
                                .collect();
                            let cleaned = strip_generic_ending(&strip_topic_prefix(&filtered));
                            if cleaned.len() >= 2 {
                                entities.push(ExtractedEntity {
                                    kind: EntityType::Topic,
                                    text: clean_entity_text(&cleaned.join(" ")),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    entities
}

/// Whole-word containment check (replaces the TS dynamic `RegExp`).
fn is_token_substring_of(short: &str, long: &str) -> bool {
    // Match `short` delimited by whitespace or string boundaries.
    let long_tokens: Vec<&str> = long.split_whitespace().collect();
    let short_tokens: Vec<&str> = short.split_whitespace().collect();
    if short_tokens.is_empty() || short_tokens.len() > long_tokens.len() {
        return false;
    }
    // Sub-sequence match on whitespace-split tokens.
    for window in long_tokens.windows(short_tokens.len()) {
        if window
            .iter()
            .zip(short_tokens.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

fn type_priority(t: EntityType) -> u8 {
    match t {
        EntityType::Proper => 0,
        EntityType::Identifier => 1,
        EntityType::Quoted => 2,
        EntityType::Topic => 3,
    }
}

/// Extract named entities, quoted text, and noun compounds from text.
///
/// Mirrors `extractEntities`. Runs the regex fallback for TOPIC extraction
/// (the `compromise`-absent path in the TS source).
pub fn extract_entities(text: &str) -> Vec<ExtractedEntity> {
    let mut raw: Vec<ExtractedEntity> = Vec::new();
    raw.extend(extract_quoted(text));
    raw.extend(extract_proper(text));
    raw.extend(extract_identifiers(text));
    raw.extend(extract_compounds_regex(text));

    // First dedup pass: by lowercased text.
    let mut seen: HashSet<String> = HashSet::new();
    let mut deduped: Vec<ExtractedEntity> = Vec::new();
    for entity in raw {
        let key = entity.text.to_lowercase().trim().to_string();
        if key.chars().count() > 2 && seen.insert(key) {
            deduped.push(entity);
        }
    }

    // Cleanup pass.
    let mut cleaned: Vec<ExtractedEntity> = Vec::new();
    for entity in deduped {
        let mut txt = entity.text.trim().to_string();
        txt = clean_entity_text(&txt);

        if txt.is_empty() || txt.chars().count() <= 2 || has_artifacts(&txt) {
            continue;
        }
        if entity.kind == EntityType::Topic
            && (txt.starts_with(|c: char| c.is_ascii_digit()) || is_coordinated_name_topic(&txt))
        {
            continue;
        }
        if entity.kind == EntityType::Proper
            && !txt.contains(' ')
            && GENERIC_CAPS.contains(txt.to_lowercase().as_str())
        {
            continue;
        }
        cleaned.push(ExtractedEntity {
            kind: entity.kind,
            text: txt,
        });
    }

    // Keep best type per entity (PROPER > IDENTIFIER > QUOTED > TOPIC).
    let mut best: HashMap<String, ExtractedEntity> = HashMap::new();
    for entity in cleaned {
        let key = entity.text.to_lowercase();
        let promote = match best.get(&key) {
            None => true,
            Some(existing) => type_priority(entity.kind) < type_priority(existing.kind),
        };
        if promote {
            best.insert(key, entity);
        }
    }
    let best_entities: Vec<ExtractedEntity> = best.into_values().collect();

    // Remove entities that are token-substrings of a longer entity of equal
    // or higher priority.
    best_entities
        .iter()
        .filter(|entity| {
            !best_entities.iter().any(|other| {
                !entity.text.eq_ignore_ascii_case(&other.text)
                    && type_priority(entity.kind) >= type_priority(other.kind)
                    && is_token_substring_of(
                        &entity.text.to_lowercase(),
                        &other.text.to_lowercase(),
                    )
            })
        })
        .cloned()
        .collect()
}

/// Extract entities from multiple texts (mirrors `extractEntitiesBatch`).
pub fn extract_entities_batch(texts: &[String]) -> Vec<Vec<ExtractedEntity>> {
    texts.iter().map(|t| extract_entities(t)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_quoted_entities() {
        let out = extract_entities(r#"He said "machine learning" is great"#);
        assert!(out
            .iter()
            .any(|e| e.text.eq_ignore_ascii_case("machine learning")));
    }

    #[test]
    fn extracts_dotted_identifier() {
        let out = extract_entities("see person.properties.email for details");
        assert!(out.iter().any(
            |e| e.kind == EntityType::Identifier && e.text.contains("person.properties.email")
        ));
    }

    #[test]
    fn extracts_proper_names() {
        let out = extract_entities("Alice met Bob at Stanford University yesterday.");
        // At least one of the proper names should be captured.
        assert!(out
            .iter()
            .any(|e| e.text.contains("Alice") || e.text.contains("Bob")));
    }

    #[test]
    fn skips_formatting_artifacts() {
        let out = extract_entities("**bold** __underline__");
        // Artifacts are filtered out — no entity should contain markdown stars.
        for e in &out {
            assert!(!e.text.contains('*'));
            assert!(!e.text.contains("__"));
        }
    }

    #[test]
    fn batch_returns_one_vec_per_input() {
        let out = extract_entities_batch(&["hello world".into(), "rust lang".into()]);
        assert_eq!(out.len(), 2);
    }
}
