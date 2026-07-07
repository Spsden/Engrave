//! Shared vector-store helpers: cosine similarity, BM25 tokenization, and the
//! payload-filter grammar (`eq`/`ne`/`gt`/.../`AND`/`OR`/`NOT`, wildcard `*`,
//! array `in`). Extracted so every backend (in-memory, redb, ...) reuses it.

use serde_json::{Map, Value};

use crate::types::SearchFilters;

/// Cosine similarity between two equal-ish-length float slices.
pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let n = a.len().min(b.len());
    for i in 0..n {
        dot += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Whitespace-tokenize text to lowercase tokens (mirrors the TS `tokenize`).
pub(crate) fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split_whitespace()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Recursive payload filter (mirrors `MemoryVectorStore.filterVector`).
pub(crate) fn filter_payload(
    payload: &Map<String, Value>,
    filters: Option<&SearchFilters>,
) -> bool {
    let Some(filters) = filters else {
        return true;
    };
    if filters.user_id.is_none()
        && filters.agent_id.is_none()
        && filters.run_id.is_none()
        && filters.extra.is_empty()
    {
        return true;
    }

    // Merge explicit entity fields + extra into one evaluation map,
    // normalizing $and/$or/$not → AND/OR/NOT.
    let mut merged: Map<String, Value> = Map::new();
    if let Some(u) = &filters.user_id {
        merged.insert("user_id".into(), Value::String(u.clone()));
    }
    if let Some(a) = &filters.agent_id {
        merged.insert("agent_id".into(), Value::String(a.clone()));
    }
    if let Some(r) = &filters.run_id {
        merged.insert("run_id".into(), Value::String(r.clone()));
    }
    for (k, v) in &filters.extra {
        let norm_key = match k.as_str() {
            "$and" => "AND",
            "$or" => "OR",
            "$not" => "NOT",
            other => other,
        };
        merged
            .entry(norm_key.to_string())
            .or_insert_with(|| v.clone());
    }

    for (key, value) in &merged {
        match key.as_str() {
            "AND" => {
                if !eval_logical(payload, value, Logical::And) {
                    return false;
                }
            }
            "OR" => {
                if !eval_logical(payload, value, Logical::Or) {
                    return false;
                }
            }
            "NOT" => {
                if !eval_logical(payload, value, Logical::Not) {
                    return false;
                }
            }
            _ => {
                if !match_field_condition(payload, key, value) {
                    return false;
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy)]
enum Logical {
    And,
    Or,
    Not,
}

fn filters_from_value(value: &Value) -> Option<SearchFilters> {
    let obj = value.as_object()?;
    let mut f = SearchFilters::default();
    if let Some(u) = obj.get("user_id").and_then(|v| v.as_str()) {
        f.user_id = Some(u.to_string());
    }
    if let Some(a) = obj.get("agent_id").and_then(|v| v.as_str()) {
        f.agent_id = Some(a.to_string());
    }
    if let Some(r) = obj.get("run_id").and_then(|v| v.as_str()) {
        f.run_id = Some(r.to_string());
    }
    for (k, v) in obj {
        if !matches!(k.as_str(), "user_id" | "agent_id" | "run_id") {
            f.extra.insert(k.clone(), v.clone());
        }
    }
    Some(f)
}

fn eval_logical(payload: &Map<String, Value>, value: &Value, op: Logical) -> bool {
    let Some(arr) = value.as_array() else {
        return false;
    };
    let sub_filters: Vec<SearchFilters> = arr.iter().filter_map(filters_from_value).collect();
    match op {
        Logical::And => sub_filters.iter().all(|f| filter_payload(payload, Some(f))),
        Logical::Or => sub_filters.iter().any(|f| filter_payload(payload, Some(f))),
        Logical::Not => sub_filters
            .iter()
            .all(|f| !filter_payload(payload, Some(f))),
    }
}

/// Total ordering between two JSON values (numbers compared numerically).
fn compare(a: Option<&Value>, b: Option<&Value>) -> Option<i8> {
    let av = a?.as_f64()?;
    let bv = b?.as_f64()?;
    Some(if av > bv {
        1
    } else if av < bv {
        -1
    } else {
        0
    })
}

/// Match a single `{ key: value }` condition against a payload (mirrors
/// `matchFieldCondition`).
fn match_field_condition(payload: &Map<String, Value>, key: &str, value: &Value) -> bool {
    let payload_value = payload.get(key);
    match value {
        Value::Null => payload_value.is_none(),
        Value::Object(ops) => {
            if let Some(v) = ops.get("eq") {
                return payload_value == Some(v);
            }
            if let Some(v) = ops.get("ne") {
                return payload_value != Some(v);
            }
            if let Some(v) = ops.get("gt") {
                return compare(payload_value, Some(v)).map_or(false, |o| o > 0);
            }
            if let Some(v) = ops.get("gte") {
                return compare(payload_value, Some(v)).map_or(false, |o| o >= 0);
            }
            if let Some(v) = ops.get("lt") {
                return compare(payload_value, Some(v)).map_or(false, |o| o < 0);
            }
            if let Some(v) = ops.get("lte") {
                return compare(payload_value, Some(v)).map_or(false, |o| o <= 0);
            }
            if let Some(v) = ops.get("in") {
                if let Some(arr) = v.as_array() {
                    return arr.iter().any(|x| payload_value == Some(x));
                }
            }
            if let Some(v) = ops.get("nin") {
                if let Some(arr) = v.as_array() {
                    return !arr.iter().any(|x| payload_value == Some(x));
                }
                return true;
            }
            if let Some(v) = ops.get("contains") {
                return payload_value
                    .and_then(|p| p.as_str())
                    .map_or(false, |s| s.contains(v.as_str().unwrap_or("")));
            }
            if let Some(v) = ops.get("icontains") {
                let needle = v.as_str().unwrap_or("").to_lowercase();
                return payload_value
                    .and_then(|p| p.as_str())
                    .map_or(false, |s| s.to_lowercase().contains(&needle));
            }
            payload_value == Some(value)
        }
        Value::Array(arr) => arr.iter().any(|x| payload_value == Some(x)),
        Value::String(s) if s == "*" => payload_value.is_some(),
        _ => payload_value == Some(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn map(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    #[test]
    fn cosine_is_unity_for_identical_vectors() {
        let v = vec![1.0_f32, 0.0, 0.0];
        assert!((cosine_similarity(&v, &v) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn equality_filter_matches() {
        let p = map(&[("topic", json!("rust"))]);
        assert!(filter_payload(
            &p,
            Some(&SearchFilters {
                extra: [("topic".to_string(), json!("rust"))].into_iter().collect(),
                ..Default::default()
            })
        ));
        assert!(!filter_payload(
            &p,
            Some(&SearchFilters {
                extra: [("topic".to_string(), json!("go"))].into_iter().collect(),
                ..Default::default()
            })
        ));
    }

    #[test]
    fn or_filter_works() {
        let p = map(&[("user_id", json!("alice"))]);
        let or = json!([{"user_id":"alice"},{"user_id":"bob"}]);
        assert!(filter_payload(
            &p,
            Some(&SearchFilters {
                extra: [("OR".to_string(), or)].into_iter().collect(),
                ..Default::default()
            })
        ));
    }

    #[test]
    fn range_operator_gt() {
        let p = map(&[("age", json!(30))]);
        assert!(filter_payload(
            &p,
            Some(&SearchFilters {
                extra: [("age".to_string(), json!({"gt": 25}))]
                    .into_iter()
                    .collect(),
                ..Default::default()
            })
        ));
        assert!(!filter_payload(
            &p,
            Some(&SearchFilters {
                extra: [("age".to_string(), json!({"gt": 35}))]
                    .into_iter()
                    .collect(),
                ..Default::default()
            })
        ));
    }
}
