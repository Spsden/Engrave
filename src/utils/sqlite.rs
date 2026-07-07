//! Filesystem path helpers for on-disk stores.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/sqlite.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/sqlite.ts)
//!
//! The TS helpers center on the default vector-store DB path under
//! `~/.mem0/`. We keep the same layout.

use std::path::{Path, PathBuf};

/// `~/.mem0/vector_store.db` — the default on-disk location for the vector
/// store (mirrors `getDefaultVectorStoreDbPath`).
///
/// Falls back to `./vector_store.db` when the home directory cannot be
/// resolved, which keeps the embeddable contract total (no panic).
pub fn get_default_vector_store_db_path() -> PathBuf {
    match dirs_or_home() {
        Some(home) => home.join(".mem0").join("vector_store.db"),
        None => PathBuf::from("vector_store.db"),
    }
}

/// Create the parent directory of `db_path` if missing (mirrors
/// `ensureSQLiteDirectory`). No-op for `:memory:` / `file:` URIs.
pub fn ensure_sqlite_directory(db_path: &str) {
    if db_path.is_empty() || db_path == ":memory:" || db_path.starts_with("file:") {
        return;
    }
    let path = Path::new(db_path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
}

fn dirs_or_home() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("MEM0_DIR") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    std::env::var_os("HOME").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_dir_is_noop_for_memory_uri() {
        // Should not panic / not create anything for the in-memory sentinel.
        ensure_sqlite_directory(":memory:");
        ensure_sqlite_directory("");
        ensure_sqlite_directory("file::memory:?cache=shared");
    }

    #[test]
    fn default_path_lives_under_mem0_dir() {
        let p = get_default_vector_store_db_path();
        let s = p.to_string_lossy();
        assert!(s.ends_with("vector_store.db"));
    }
}
