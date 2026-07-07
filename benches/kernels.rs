//! Micro-benchmarks for the hot inner kernels: the mock embedder, the
//! scoring/fusion math, entity extraction, lemmatization, and the in-memory
//! vector store's search / keyword-search scans.
//!
//! Run with:
//!   cargo bench --bench kernels -- --warm-up-time 1 --measurement-time 2

#[path = "support.rs"]
mod support;

use std::collections::HashMap;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

use mem0::embeddings::{Embedder, MockEmbedder};
use mem0::types::{SearchFilters, VectorStoreConfig};
use mem0::utils::entity_extraction::{extract_entities, extract_entities_batch};
use mem0::utils::lemmatization::lemmatize_for_bm25;
use mem0::utils::scoring::{
    get_bm25_params, normalize_bm25, score_and_rank, SemanticCandidate, ENTITY_BOOST_WEIGHT,
};
use mem0::vector_stores::{MemoryVectorStore, VectorStore};

use serde_json::{json, Map, Value};

use support::run;

// ---------------------------------------------------------------------------
// Embedder (mock SHA-256 bag-of-tokens)
// ---------------------------------------------------------------------------

fn embed(c: &mut Criterion) {
    let embedder = MockEmbedder::default();
    let mut texts: HashMap<&str, String> = [
        ("8 tokens", "the quick brown fox jumps over the lazy dog"),
        ("32 tokens", "rust async runtime tokio kubernetes postgres graphql webassembly tokio linux python redis react sqlite protobuf grpc kafka nginx rust async runtime tokio kubernetes postgres graphql webassembly tokio linux python"),
    ]
    .into_iter()
    .map(|(k, v)| (k, v.to_string()))
    .collect();
    texts.insert(
        "128 tokens",
        (0..128)
            .map(|i| format!("token{i}"))
            .collect::<Vec<_>>()
            .join(" "),
    );

    let mut g = c.benchmark_group("embed/mock");
    for label in ["8 tokens", "32 tokens", "128 tokens"] {
        let text = texts[label].clone();
        g.bench_with_input(BenchmarkId::from_parameter(label), &text, |b, text| {
            b.iter(|| run(embedder.embed(black_box(text))))
        });
    }
    g.finish();
}

// ---------------------------------------------------------------------------
// Scoring / fusion
// ---------------------------------------------------------------------------

/// Build `n` synthetic semantic candidates with deterministic-ish scores.
fn make_candidates(n: usize) -> Vec<SemanticCandidate> {
    (0..n)
        .map(|i| SemanticCandidate {
            id: Some(format!("c{i}")),
            score: 0.4 + 0.6 * ((i as f64) / (n as f64)),
            payload: Map::from_iter([("data".to_string(), json!(format!("mem {i}")))]),
        })
        .collect()
}

fn score_rank(c: &mut Criterion) {
    let mut g = c.benchmark_group("scoring/score_and_rank");
    for &n in &[60usize, 240usize] {
        let cands = make_candidates(n);

        // "plain": semantic only.
        let bm_empty: HashMap<String, f64> = HashMap::new();
        let ent_empty: HashMap<String, f64> = HashMap::new();
        g.bench_with_input(BenchmarkId::new("semantic", n), &n, |b, _| {
            b.iter(|| score_and_rank(black_box(&cands), &bm_empty, &ent_empty, 0.1, 20, false))
        });

        // "fused": semantic + BM25 + entity boost.
        let mut bm: HashMap<String, f64> = HashMap::new();
        let mut ent: HashMap<String, f64> = HashMap::new();
        for c in &cands {
            if let Some(id) = &c.id {
                if id.parse::<usize>().unwrap_or(0) % 3 == 0 {
                    bm.insert(id.clone(), 0.5);
                }
                if id.parse::<usize>().unwrap_or(0) % 5 == 0 {
                    ent.insert(id.clone(), ENTITY_BOOST_WEIGHT);
                }
            }
        }
        g.bench_with_input(BenchmarkId::new("fused", n), &n, |b, _| {
            b.iter(|| score_and_rank(black_box(&cands), &bm, &ent, 0.1, 20, false))
        });
    }
    g.finish();
}

fn normalize(c: &mut Criterion) {
    let mut g = c.benchmark_group("scoring");
    g.bench_function("normalize_bm25", |b| {
        b.iter(|| normalize_bm25(black_box(7.31), 5.0, 0.7))
    });
    g.bench_function("get_bm25_params", |b| {
        b.iter(|| get_bm25_params(black_box("rust async runtime tokio kubernetes"), None))
    });
    g.finish();
}

// ---------------------------------------------------------------------------
// Entity extraction & lemmatization
// ---------------------------------------------------------------------------

fn entity_extraction(c: &mut Criterion) {
    let text = "Alice works at Acme Corp in San Francisco. Email her at alice@acme.io \
                or call +1-415-555-0142. Her GitHub is @alice-codes and she tweets from @alice.";
    let batch: Vec<String> = (0..16).map(|i| format!("{text} (note {i})")).collect();

    let mut g = c.benchmark_group("entity_extraction");
    g.bench_function("single", |b| b.iter(|| extract_entities(black_box(text))));
    g.bench_function("batch/16", |b| {
        b.iter(|| extract_entities_batch(black_box(&batch)))
    });
    g.finish();
}

fn lemmatize(c: &mut Criterion) {
    let short = "the user is running quickly through the asynchronous programs";
    let long = (0..40)
        .map(|_| "the user is running quickly through asynchronous programs and building libraries")
        .collect::<Vec<_>>()
        .join(" ");

    let mut g = c.benchmark_group("lemmatize_for_bm25");
    g.bench_function("short", |b| b.iter(|| lemmatize_for_bm25(black_box(short))));
    g.bench_function("long", |b| b.iter(|| lemmatize_for_bm25(black_box(&long))));
    g.finish();
}

// ---------------------------------------------------------------------------
// In-memory vector store: cosine search + BM25 keyword search scans
// ---------------------------------------------------------------------------

/// Build a populated store of `n` vectors at `dim` dimensions.
fn build_store(n: usize, dim: u32) -> (MemoryVectorStore, Vec<f32>, SearchFilters) {
    let store = MemoryVectorStore::new(&VectorStoreConfig {
        dimension: Some(dim),
        ..Default::default()
    });
    let embedder = MockEmbedder::new(dim);

    let mut vectors = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut payloads = Vec::with_capacity(n);
    for i in 0..n {
        let text = support::gen_text(i);
        vectors.push(run(embedder.embed(&text)).expect("embed"));
        ids.push(format!("v{i}"));
        let mut p = Map::new();
        p.insert("data".into(), Value::String(text.clone()));
        p.insert(
            "textLemmatized".into(),
            Value::String(lemmatize_for_bm25(&text)),
        );
        p.insert("user_id".into(), Value::String("u".into()));
        payloads.push(p);
    }
    run(store.insert(vectors, ids, payloads)).expect("insert");

    let query = run(embedder.embed("rust async runtime tokio")).expect("embed query");
    let filters = support::user_filter("u");
    (store, query, filters)
}

fn vector_search(c: &mut Criterion) {
    let mut g = c.benchmark_group("vectorstore/search");
    for &(n, dim) in &[(1000usize, 64u32), (1000, 1536), (5000, 1536)] {
        let (store, query, filters) = build_store(n, dim);
        let label = format!("n={n},d={dim}");
        g.bench_with_input(BenchmarkId::from_parameter(label), &(n, dim), |b, _| {
            b.iter(|| run(store.search(black_box(query.clone()), Some(20), Some(filters.clone()))))
        });
    }
    g.finish();
}

fn keyword_search(c: &mut Criterion) {
    let mut g = c.benchmark_group("vectorstore/keyword_search");
    let (store, _query, filters) = build_store(1000, 64);
    g.bench_function("n=1000", |b| {
        b.iter(|| {
            run(store.keyword_search(
                black_box("rust async runtime"),
                Some(20),
                Some(filters.clone()),
            ))
        })
    });
    g.finish();
}

criterion_group!(
    benches,
    embed,
    score_rank,
    normalize,
    entity_extraction,
    lemmatize,
    vector_search,
    keyword_search,
);
criterion_main!(benches);
