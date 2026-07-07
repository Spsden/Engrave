//! Telemetry sink.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/telemetry.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/telemetry.ts)
//!
//! **Inert by default for the embedded build.** The TS source ships a PostHog
//! client that phones home; for an embeddable library we disable it entirely
//! (equivalent to `MEM0_TELEMETRY=false`). Every public function is a no-op so
//! the engine's telemetry call-sites compile without a network dependency.

/// Whether the telemetry sink is active. Always `false` in this port.
#[inline]
pub fn is_telemetry_enabled() -> bool {
    false
}

/// No-op stand-in for `captureClientEvent`.
pub async fn capture_client_event(
    _event_name: &str,
    _telemetry_id: &str,
    _additional_data: serde_json::Map<String, serde_json::Value>,
) {
    // intentionally inert
}

/// No-op stand-in for `captureNoticeEvent`.
pub async fn capture_notice_event(
    _telemetry_id: &str,
    _properties: serde_json::Map<String, serde_json::Value>,
) {
    // intentionally inert
}

/// The SDK version reported in (disabled) events.
pub fn client_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
