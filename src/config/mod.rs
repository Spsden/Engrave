//! Configuration subsystem.
//!
//! The Rust port intentionally uses explicit configuration: no provider,
//! model, storage path, or dimension defaults are injected at runtime.

pub mod manager;

pub use manager::ConfigManager;
