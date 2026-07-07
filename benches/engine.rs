//! End-to-end engine benchmarks (`Memory::add` / `search` / `get_all` / `get`
//! / `update` / `delete`), driven entirely by offline mock providers.
//!
//! Run with:
//!   cargo bench --bench engine -- --warm-up-time 1 --measurement-time 2

#[path = "support.rs"]
mod support;

use criterion::{black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};

use mem0::memory::{
    AddMemoryOptions, Entity, GetAllMemoryOptions, MessageInput, SearchMemoryOptions,
};
use mem0::types::SearchFilters;

use support::{run, EXTRACTION_JSON};

/// `add` with full inference (the 8-phase pipeline: embed → search existing →
/// LLM extraction → batch-embed → hash-dedup → insert → entity-link → history).
fn add_infer(c: &mut Criterion) {
    let mut g = c.benchmark_group("engine/add");
    g.bench_function("infer=true", |b| {
        b.iter_batched(
            || support::make_engine(EXTRACTION_JSON),
            |engine| {
                run(engine.add(
                    MessageInput::String(
                        "I like Rust and I'm building an embedded memory library".into(),
                    ),
                    AddMemoryOptions {
                        entity: Entity {
                            user_id: Some("alice".into()),
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                ))
            },
            BatchSize::SmallInput,
        )
    });
    // Raw insert path: one message → one `create_memory` (no LLM, no dedup).
    g.bench_function("infer=false", |b| {
        b.iter_batched(
            || support::make_engine(""),
            |engine| {
                run(engine.add(
                    MessageInput::String(support::gen_text(0)),
                    AddMemoryOptions {
                        entity: Entity {
                            user_id: Some("alice".into()),
                            ..Default::default()
                        },
                        infer: Some(false),
                        ..Default::default()
                    },
                ))
            },
            BatchSize::SmallInput,
        )
    });
    g.finish();
}

/// Hybrid search across different corpus sizes.
fn search(c: &mut Criterion) {
    let mut g = c.benchmark_group("engine/search");
    for &n in &[100usize, 1000usize] {
        // Build one populated engine per size (read-only benchmark).
        let engine = support::make_engine("");
        run(support::populate(&engine, "u", n));

        let options = SearchMemoryOptions {
            filters: Some(support::user_filter("u")),
            top_k: Some(20),
            threshold: Some(0.0),
            ..Default::default()
        };
        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| run(engine.search(black_box("rust async runtime"), options.clone())))
        });
    }
    g.finish();
}

/// `get_all` (list) across corpus sizes.
fn get_all(c: &mut Criterion) {
    let mut g = c.benchmark_group("engine/get_all");
    for &n in &[100usize, 1000usize] {
        let engine = support::make_engine("");
        run(support::populate(&engine, "u", n));
        let options = GetAllMemoryOptions {
            filters: Some(support::user_filter("u")),
            top_k: Some(n as u32),
        };
        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| run(engine.get_all(options.clone())))
        });
    }
    g.finish();
}

/// Single `get` by id over a populated store.
fn get_one(c: &mut Criterion) {
    let engine = support::make_engine("");
    run(support::populate(&engine, "u", 1000));
    let id = run(engine.get_all(mem0::memory::GetAllMemoryOptions {
        filters: Some(support::user_filter("u")),
        top_k: Some(1),
    }))
    .expect("get_all")
    .results[0]
        .id
        .clone();

    c.bench_function("engine/get/single", |b| {
        b.iter(|| run(engine.get(black_box(&id))))
    });
}

/// `update` (re-embed + re-link entities). Fresh engine + memory per iter.
fn update(c: &mut Criterion) {
    c.bench_function("engine/update", |b| {
        b.iter_batched(
            || {
                let engine = support::make_engine("");
                let id = run(support::add_raw(
                    &engine,
                    "u",
                    "seed memory about rust and async",
                ));
                (engine, id)
            },
            |(engine, id)| {
                run(engine.update(&id, "updated memory: now prefers kotlin and coroutines"))
            },
            BatchSize::SmallInput,
        )
    });
}

/// `delete` (vector delete + entity-store cleanup). Fresh engine + memory per iter.
fn delete(c: &mut Criterion) {
    c.bench_function("engine/delete", |b| {
        b.iter_batched(
            || {
                let engine = support::make_engine("");
                let id = run(support::add_raw(
                    &engine,
                    "u",
                    "seed memory about kubernetes and grpc",
                ));
                (engine, id)
            },
            |(engine, id)| run(engine.delete(&id)),
            BatchSize::SmallInput,
        )
    });
}

/// Config merge (the pure synchronous path every `Memory::new` runs).
fn config_merge(c: &mut Criterion) {
    use mem0::config::{ConfigManager, PartialMemoryConfig};
    use serde_json::json;
    let raw = json!({
        "embedder": { "provider": "openai", "config": { "embeddingDims": 1536 } },
        "vectorStore": { "provider": "memory", "config": {} },
        "llm": { "provider": "openai", "config": { "model": "gpt-4o-mini", "temperature": 0.1, "top_p": 0.9 } },
        "historyStore": { "provider": "sqlite", "config": { "historyDbPath": "/tmp/m.db" } }
    });
    c.bench_function("engine/config_merge", |b| {
        b.iter(|| {
            let partial = PartialMemoryConfig::from_json(raw.clone()).expect("partial");
            ConfigManager::merge_config(black_box(partial)).expect("merge")
        })
    });
}

criterion_group!(
    benches,
    add_infer,
    search,
    get_all,
    get_one,
    update,
    delete,
    config_merge,
);
criterion_main!(benches);
