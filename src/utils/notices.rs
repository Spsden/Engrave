//! Upgrade / scale / temporal notices.
//!
//! 1:1 port (structurally) of: [`mem0-ts/oss/src/utils/notices.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/notices.ts)
//!
//! The TS source phones home to PostHog to fetch notice copy and writes to
//! `~/.mem0/config.json`. For the embedded build the entire subsystem is
//! inert: detection helpers return `None` and display helpers are no-ops.
//! The only behaviorally-meaningful surface is the OSS "feature not supported"
//! error messages, which are returned verbatim.

// Plain error copy (verbatim from the TS source).
pub const TEMPORAL_TIMESTAMP_PLAIN_ERROR: &str =
    "The timestamp parameter is not supported by the OSS Memory SDK.";
pub const TEMPORAL_REFERENCE_DATE_PLAIN_ERROR: &str =
    "The referenceDate parameter is not supported by the OSS Memory SDK.";
pub const DECAY_FEATURE_PLAIN_ERROR: &str =
    "The decay parameter is not supported by the OSS Memory SDK.";

/// Trigger shape for scale-threshold detection (mirrors `ScaleThresholdTrigger`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScaleThresholdTrigger {
    pub trigger_function: String,
    pub trigger_source: String,
    pub trigger_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_count: Option<u64>,
    pub threshold: u64,
}

/// Trigger shape for slow-query detection (mirrors `PerformanceSlowQueryTrigger`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PerformanceSlowQueryTrigger {
    pub trigger_function: String,
    pub trigger_reason: String,
    pub elapsed_ms: u64,
    pub threshold_ms: u64,
    pub top_k: u64,
    pub result_count: u64,
}

/// Trigger shape for temporal-usage detection (mirrors `TemporalUsageTrigger`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TemporalUsageTrigger {
    pub trigger_function: String,
    pub trigger_source: String,
    pub trigger_reason: String,
}

// --- Inert detection helpers ----------------------------------------------

/// Inert. Always returns `None` (no scale-threshold notice fires).
pub fn detect_scale_threshold_from_top_k(_top_k: u64) -> Option<ScaleThresholdTrigger> {
    None
}

/// Inert. Always returns `None`.
pub async fn detect_scale_threshold_from_add_result(
    _telemetry_id: &str,
    _add_result: &serde_json::Value,
) -> Option<ScaleThresholdTrigger> {
    None
}

/// Inert. Always returns `None`.
pub fn detect_performance_slow_query(
    _elapsed_ms: u64,
    _top_k: u64,
    _result_count: u64,
) -> Option<PerformanceSlowQueryTrigger> {
    None
}

/// Inert. Always returns `None`.
pub fn detect_temporal_usage_from_metadata(
    _metadata: &serde_json::Value,
) -> Option<TemporalUsageTrigger> {
    None
}

/// Inert. Always returns `None`.
pub fn detect_temporal_usage_from_search(
    _query: &str,
    _filters: Option<&crate::types::SearchFilters>,
) -> Option<TemporalUsageTrigger> {
    None
}

// --- Inert display helpers ------------------------------------------------

/// No-op (no first-run notice in the embedded build).
pub async fn display_first_run_notice(_telemetry_id: &str, _trigger_function: &str) {}

/// No-op.
pub async fn display_temporal_usage_notice(_telemetry_id: &str, _trigger: TemporalUsageTrigger) {}

/// No-op.
pub async fn display_decay_usage_notice(_telemetry_id: &str) {}

/// No-op.
pub async fn display_scale_threshold_notice(_telemetry_id: &str, _trigger: ScaleThresholdTrigger) {}

/// No-op.
pub async fn display_performance_slow_query_notice(
    _telemetry_id: &str,
    _trigger: PerformanceSlowQueryTrigger,
) {
}

// --- Feature-error messages (behaviorally meaningful) ---------------------

/// Returns the plain "feature not supported" message for `decay`.
pub async fn get_decay_feature_error_message() -> String {
    DECAY_FEATURE_PLAIN_ERROR.to_string()
}

/// Returns the plain "feature not supported" message for `timestamp` or
/// `referenceDate`.
pub async fn get_temporal_feature_error_message(for_timestamp: bool) -> String {
    if for_timestamp {
        TEMPORAL_TIMESTAMP_PLAIN_ERROR.to_string()
    } else {
        TEMPORAL_REFERENCE_DATE_PLAIN_ERROR.to_string()
    }
}

/// Inert counter (mirrors `getDecayUsageDeleteCountAfterSuccess`).
pub fn get_decay_usage_delete_count_after_success() -> u32 {
    0
}

/// Inert eligibility check (mirrors `isDecayUsageDeleteEligible`).
pub fn is_decay_usage_delete_eligible(_delete_count: u32) -> bool {
    false
}
