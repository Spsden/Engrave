//! Hybrid-retrieval scoring utilities.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/scoring.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/scoring.ts)

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Weight contributed by an entity boost (mirrors `ENTITY_BOOST_WEIGHT`).
pub const ENTITY_BOOST_WEIGHT: f64 = 0.5;

/// Per-result score breakdown (mirrors `ScoreDetails`). Populated when
/// `explain` is requested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreDetails {
    pub semantic_score: f64,
    pub bm25_score: f64,
    pub entity_boost: f64,
    pub raw_score: f64,
    pub max_possible_score: f64,
    pub final_score: f64,
    pub threshold: f64,
}

/// A ranked candidate (mirrors `ScoredResult`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredResult {
    pub id: String,
    pub score: f64,
    pub payload: serde_json::Map<String, serde_json::Value>,
    pub score_details: Option<ScoreDetails>,
}

/// Query-length-adaptive sigmoid parameters `[midpoint, steepness]`
/// (mirrors `getBm25Params`).
pub fn get_bm25_params(query: &str, lemmatized: Option<&str>) -> (f64, f64) {
    let text = lemmatized.unwrap_or(query);
    let num_terms = text
        .trim()
        .split_whitespace()
        .filter(|s| !s.is_empty())
        .count();
    let num_terms = if num_terms == 0 { 1 } else { num_terms };

    if num_terms <= 3 {
        (5.0, 0.7)
    } else if num_terms <= 6 {
        (7.0, 0.6)
    } else if num_terms <= 9 {
        (9.0, 0.5)
    } else if num_terms <= 15 {
        (10.0, 0.5)
    } else {
        (12.0, 0.5)
    }
}

/// Logistic-sigmoid normalization of a raw BM25 score into `[0, 1]`
/// (mirrors `normalizeBm25`).
pub fn normalize_bm25(raw_score: f64, midpoint: f64, steepness: f64) -> f64 {
    1.0 / (1.0 + (-steepness * (raw_score - midpoint)).exp())
}

/// Additive fusion of semantic + BM25 + entity signals with a threshold gate
/// and adaptive divisor (mirrors `scoreAndRank`).
pub fn score_and_rank(
    semantic_results: &[SemanticCandidate],
    bm25_scores: &HashMap<String, f64>,
    entity_boosts: &HashMap<String, f64>,
    threshold: f64,
    top_k: usize,
    explain: bool,
) -> Vec<ScoredResult> {
    let has_bm25 = !bm25_scores.is_empty();
    let has_entity = !entity_boosts.is_empty();

    let mut max_possible = 1.0;
    if has_bm25 {
        max_possible += 1.0;
    }
    if has_entity {
        max_possible += ENTITY_BOOST_WEIGHT;
    }

    let mut scored: Vec<ScoredResult> = Vec::new();

    for result in semantic_results {
        let mem_id = match &result.id {
            Some(id) => id.clone(),
            None => continue,
        };

        let semantic_score = result.score;
        if semantic_score < threshold {
            continue;
        }

        let bm25_score = *bm25_scores.get(&mem_id).unwrap_or(&0.0);
        let entity_boost = *entity_boosts.get(&mem_id).unwrap_or(&0.0);

        let raw_combined = semantic_score + bm25_score + entity_boost;
        let combined = (raw_combined / max_possible).min(1.0);

        let entry = ScoredResult {
            id: mem_id,
            score: combined,
            payload: result.payload.clone(),
            score_details: if explain {
                Some(ScoreDetails {
                    semantic_score: semantic_score,
                    bm25_score,
                    entity_boost,
                    raw_score: raw_combined,
                    max_possible_score: max_possible,
                    final_score: combined,
                    threshold,
                })
            } else {
                None
            },
        };
        scored.push(entry);
    }

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(top_k);
    scored
}

/// A semantic-search candidate fed into [`score_and_rank`].
#[derive(Debug, Clone, Default)]
pub struct SemanticCandidate {
    pub id: Option<String>,
    pub score: f64,
    pub payload: serde_json::Map<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn candidate(id: &str, score: f64) -> SemanticCandidate {
        SemanticCandidate {
            id: Some(id.to_string()),
            score,
            payload: serde_json::Map::new(),
        }
    }

    #[test]
    fn params_adapt_to_query_length() {
        assert_eq!(get_bm25_params("rust", None), (5.0, 0.7));
        assert_eq!(
            get_bm25_params("one two three four five six", None),
            (7.0, 0.6)
        );
        assert_eq!(
            get_bm25_params("a b c d e f g h i j k l m n o p", None),
            (12.0, 0.5)
        );
    }

    #[test]
    fn sigmoid_maps_midpoint_to_half() {
        let v = normalize_bm25(5.0, 5.0, 0.7);
        assert!((v - 0.5).abs() < 1e-9);
    }

    #[test]
    fn threshold_gates_below_threshold() {
        let sem = vec![candidate("a", 0.2), candidate("b", 0.9)];
        let bm = HashMap::new();
        let ent = HashMap::new();
        let out = score_and_rank(&sem, &bm, &ent, 0.5, 10, false);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "b");
    }

    #[test]
    fn additive_fusion_uses_all_signals() {
        let sem = vec![candidate("a", 0.8)];
        let mut bm = HashMap::new();
        bm.insert("a".to_string(), 0.6);
        let mut ent = HashMap::new();
        ent.insert("a".to_string(), ENTITY_BOOST_WEIGHT);
        let out = score_and_rank(&sem, &bm, &ent, 0.0, 10, true);
        // max_possible = 1 + 1 + 0.5 = 2.5; raw = 0.8 + 0.6 + 0.5 = 1.9 → 0.76
        assert!((out[0].score - 1.9 / 2.5).abs() < 1e-9);
        assert!(out[0].score_details.is_some());
    }

    #[test]
    fn explain_populates_details() {
        let sem = vec![candidate("a", 0.7)];
        let out = score_and_rank(&sem, &HashMap::new(), &HashMap::new(), 0.0, 10, true);
        let d = out[0].score_details.as_ref().unwrap();
        assert_eq!(d.semantic_score, 0.7);
        assert_eq!(d.max_possible_score, 1.0);
    }

    #[test]
    fn top_k_truncates() {
        let sem = vec![
            candidate("a", 0.9),
            candidate("b", 0.8),
            candidate("c", 0.7),
        ];
        let out = score_and_rank(&sem, &HashMap::new(), &HashMap::new(), 0.0, 2, false);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].id, "a");
    }

    #[test]
    fn ignores_null_ids() {
        let mut sem = vec![candidate("a", 0.9)];
        sem.push(SemanticCandidate {
            id: None,
            score: 1.0,
            payload: serde_json::Map::from_iter([("x".to_string(), json!(1))].into_iter()),
        });
        let out = score_and_rank(&sem, &HashMap::new(), &HashMap::new(), 0.0, 10, false);
        assert_eq!(out.len(), 1);
    }
}
