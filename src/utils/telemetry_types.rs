//! Telemetry types.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/telemetry.types.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/telemetry.types.ts)

use serde::{Deserialize, Serialize};

/// Data forwarded to the (inert) telemetry sink (mirrors `TelemetryEventData`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetryEventData {
    pub function: String,
    pub method: String,
    pub api_host: Option<String>,
    pub timestamp: Option<String>,
    pub client_source: Option<String>,
    pub client_version: Option<String>,
    pub sample_rate: Option<f64>,
}

/// Minimal telemetry handle carried by a `Memory` instance (mirrors
/// `TelemetryInstance`). Only `telemetry_id` is consulted because the OSS
/// telemetry sink is inert in this port.
pub trait TelemetryInstance: Send + Sync {
    /// Anonymous distinct id used by the (disabled) PostHog sink.
    fn telemetry_id(&self) -> &str;
}
