//! Structured logger.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/logger.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/logger.ts)
//!
//! The TS source wires four `console.*` methods behind a `Logger` interface.
//! Rust maps the same four levels onto the [`tracing`] facade so output is
//! structured and configurable by the embedder.

use tracing::{debug, error, info, warn};

/// Emit an informational log line (mirrors `logger.info`).
#[inline]
pub fn info_msg(message: &str) {
    info!("{message}");
}

/// Emit an error log line (mirrors `logger.error`).
#[inline]
pub fn error_msg(message: &str) {
    error!("{message}");
}

/// Emit a debug log line (mirrors `logger.debug`).
#[inline]
pub fn debug_msg(message: &str) {
    debug!("{message}");
}

/// Emit a warning log line (mirrors `logger.warn`).
#[inline]
pub fn warn_msg(message: &str) {
    warn!("{message}");
}
