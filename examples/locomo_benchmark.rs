//! LoCoMo benchmark for mem0-rust.
//!
//! Runs the official 10-sample LoCoMo long-conversation eval
//! (`snap-research/locomo`, `data/locomo10.json`) against the real mem0-rust
//! `Memory` engine:
//!
//!   1. INGEST — for each sample, each conversation session is fed to
//!      `Memory::add` (LLM extraction runs once per session, scoped by
//!      `user_id = sample_id`). A date-marker turn is prepended so temporal
//!      (category-2) questions are answerable.
//!   2. QA — for each question, `Memory::search` retrieves memories; a
//!      short-phrase answer is generated from the retrieved context.
//!   3. SCORE — each predicted answer is scored against the gold answer with
//!      the two standard LoCoMo metrics: **BLEU-1** (lexical) and
//!      **semantic similarity** (cosine over `nomic-embed-text`, ×100).
//!
//! LLM provider: NVIDIA Nemotron (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`)
//! with `enable_thinking=true`, `reasoning_budget=16384`, and a minimum 1-second
//! gap between successive calls. Embeddings: local Ollama `nomic-embed-text`.
//!
//! Usage:
//!   cargo run --release --example locomo_benchmark -- \
//!       --data ./locomo10.json --samples 2 --questions 10 --output target/locomo.jsonl
//!
//! Download the dataset:
//!   curl -L -o locomo10.json \
//!     https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Write;
use tokio::sync::Mutex;
use tokio::time::sleep;

use mem0::config::{ConfigManager, PartialMemoryConfig};
use mem0::embeddings::Embedder;
use mem0::llms::{GenerateOptions, Llm, LlmResponse, SimpleMessage};
use mem0::memory::{AddMemoryOptions, Entity, Memory, MessageInput, SearchMemoryOptions};
use mem0::storage::{DummyHistoryManager, HistoryManager};
use mem0::types::{EmbeddingConfig, Message, ModelSpec, SearchFilters};
use mem0::utils::EmbedderFactory;

// ---------------------------------------------------------------------------
// Nemotron LLM (NVIDIA OpenAI-compatible endpoint)
// ---------------------------------------------------------------------------

const NVIDIA_BASE: &str = "https://integrate.api.nvidia.com/v1";
const NEMOTRON_MODEL: &str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning";

/// A reasoning LLM on NVIDIA's OpenAI-compatible endpoint, with a minimum gap
/// between successive calls (rate-limit throttle).
struct NemotronLlm {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
    model: String,
    temperature: f64,
    top_p: f64,
    max_tokens: u32,
    reasoning_budget: u32,
    delay: Duration,
    last_start: Mutex<Option<Instant>>,
}

impl NemotronLlm {
    fn new(
        api_key: String,
        delay: Duration,
        max_tokens: u32,
        reasoning_budget: u32,
        timeout_secs: u64,
    ) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(timeout_secs))
                .build()
                .expect("reqwest client"),
            api_key,
            base_url: NVIDIA_BASE.into(),
            model: NEMOTRON_MODEL.into(),
            temperature: 0.6,
            top_p: 0.95,
            max_tokens,
            reasoning_budget,
            delay,
            last_start: Mutex::new(None),
        }
    }

    /// Enforce the configured minimum gap since the previous call's start.
    async fn throttle(&self) {
        let mut g = self.last_start.lock().await;
        if let Some(last) = *g {
            let elapsed = last.elapsed();
            if elapsed < self.delay {
                sleep(self.delay - elapsed).await;
            }
        }
        *g = Some(Instant::now());
    }

    /// Core completion. Returns `(content, reasoning_content)`.
    async fn complete(&self, messages: Vec<SimpleMessage>) -> Result<(String, String), String> {
        self.throttle().await;
        let msgs: Vec<Value> = messages
            .into_iter()
            .map(|m| json!({ "role": m.role, "content": m.content }))
            .collect();
        let msgs_val = msgs.clone();
        let body = json!({
            "model": self.model,
            "messages": msgs,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": false,
            "chat_template_kwargs": { "enable_thinking": true },
            "reasoning_budget": self.reasoning_budget,
        });
        let mut last_err = String::new();
        let mut parsed: Option<(String, String)> = None;
        for attempt in 0..3u32 {
            if attempt > 0 {
                sleep(Duration::from_secs(2u64 * attempt as u64)).await;
            }
            let resp = match self
                .client
                .post(format!("{}/chat/completions", self.base_url))
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    last_err = format!("nemotron request (try {}): {e}", attempt + 1);
                    eprintln!("    [retry] {last_err}");
                    continue;
                }
            };
            let status = resp.status();
            let text = match resp.text().await {
                Ok(t) => t,
                Err(e) => {
                    last_err = format!("nemotron body (try {}): {e}", attempt + 1);
                    eprintln!("    [retry] {last_err}");
                    continue;
                }
            };
            if !status.is_success() {
                last_err = format!(
                    "nemotron HTTP {status} (try {}): {}",
                    attempt + 1,
                    truncate(&text, 300)
                );
                eprintln!("    [retry] {last_err}");
                continue;
            }
            let v: Value = match serde_json::from_str(&text) {
                Ok(v) => v,
                Err(e) => {
                    last_err = format!("nemotron json parse (try {}): {e}", attempt + 1);
                    eprintln!("    [retry] {last_err}");
                    continue;
                }
            };
            let msg = match v
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("message"))
            {
                Some(m) => m,
                None => {
                    last_err =
                        format!("no choices (try {}): {}", attempt + 1, truncate(&text, 300));
                    eprintln!("    [retry] {last_err}");
                    continue;
                }
            };
            let content = msg
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            let reasoning = msg
                .get("reasoning_content")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            parsed = Some((content, reasoning));
            break;
        }
        let (content, reasoning) = match parsed {
            Some(p) => p,
            None => return Err(last_err),
        };
        if std::env::var("LOCOMO_DEBUG").is_ok() {
            let dbg = json!({
                "system": messages_first(&msgs_val, "system"),
                "user": messages_first(&msgs_val, "user"),
                "content": content,
                "content_len": content.len(),
                "reasoning_head": reasoning.chars().take(300).collect::<String>(),
                "reasoning_len": reasoning.len(),
            });
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("/tmp/nemotron_debug.jsonl")
                .and_then(|mut f| std::io::Write::write_all(&mut f, format!("{dbg}\n").as_bytes()));
        }
        Ok((content, reasoning))
    }
}

fn messages_first(msgs: &[Value], role: &str) -> String {
    msgs.iter()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some(role))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .map(|s| s.chars().take(2000).collect::<String>())
        .unwrap_or_default()
}

#[async_trait]
impl Llm for NemotronLlm {
    async fn generate_response(
        &self,
        messages: Vec<SimpleMessage>,
        _options: Option<GenerateOptions>,
    ) -> Result<Value, mem0::utils::Mem0Error> {
        let (content, _) = self
            .complete(messages)
            .await
            .map_err(mem0::utils::Mem0Error::Llm)?;
        // Return the raw content as a string; the engine's extraction parser
        // locates the JSON object inside (robust to reasoning-model prose).
        Ok(Value::String(content))
    }

    async fn generate_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<LlmResponse, mem0::utils::Mem0Error> {
        let simple: Vec<SimpleMessage> = messages
            .iter()
            .map(|m| SimpleMessage {
                role: m.role.clone(),
                content: m.content_str().to_string(),
            })
            .collect();
        let (content, _) = self
            .complete(simple)
            .await
            .map_err(mem0::utils::Mem0Error::Llm)?;
        Ok(LlmResponse {
            content,
            role: "assistant".into(),
            tool_calls: vec![],
        })
    }
}

// ---------------------------------------------------------------------------
// Dataset model
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct Sample {
    sample_id: String,
    conversation: Conversation,
    qa: Vec<Qa>,
}

#[derive(Debug, Deserialize)]
struct Conversation {
    #[serde(default)]
    speaker_a: Option<String>,
    #[serde(default)]
    speaker_b: Option<String>,
    #[serde(flatten)]
    sessions: HashMap<String, Value>,
}

#[derive(Debug, Deserialize, Clone)]
struct Turn {
    speaker: String,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize, Clone)]
struct Qa {
    question: String,
    #[serde(default, deserialize_with = "flexible_string_opt")]
    answer: Option<String>,
    #[serde(
        default,
        rename = "adversarial_answer",
        deserialize_with = "flexible_string_opt"
    )]
    adversarial_answer: Option<String>,
    #[serde(default)]
    category: Option<i64>,
}

impl Qa {
    fn gold(&self) -> String {
        self.answer
            .clone()
            .or_else(|| self.adversarial_answer.clone())
            .unwrap_or_default()
    }
}

/// Coerce an optional JSON string/number into `Option<String>` (LoCoMo gold
/// answers are sometimes bare integers, e.g. `2022`, and category-5
/// adversarial questions use `adversarial_answer`).
fn flexible_string_opt<'de, D>(d: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(d)?;
    Ok(v.map(|v| match v {
        Value::String(s) => s,
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }))
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse()?;
    let raw = std::fs::read_to_string(&args.data)
        .map_err(|e| format!("read {}: {e}", args.data.display()))?;
    let mut samples: Vec<Sample> = serde_json::from_str(&raw)?;
    if let Some(n) = args.samples {
        samples.truncate(n);
    }
    println!(
        "LoCoMo benchmark on mem0-rust — {} sample(s), ≤{} Q/sample, top_k={}, delay={}ms",
        samples.len(),
        args.questions.unwrap_or(0),
        args.top_k,
        args.delay_ms
    );

    let api_key = std::env::var("NVIDIA_API_KEY").unwrap_or_else(|_| {
        "***REMOVED***".into()
    });
    let llm: Arc<dyn Llm> = Arc::new(NemotronLlm::new(
        api_key,
        Duration::from_millis(args.delay_ms),
        args.max_tokens,
        args.reasoning_budget,
        args.timeout_secs,
    ));

    // Shared Ollama embedder (used by the engine AND for scoring).
    let emb_cfg = EmbeddingConfig {
        model: Some(ModelSpec::Named(args.embedding_model.clone())),
        base_url: Some(args.embedding_base_url.clone()),
        embedding_dims: Some(768),
        ..Default::default()
    };
    let embedder: Arc<dyn Embedder> = Arc::from(EmbedderFactory::create("ollama", emb_cfg)?);

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args.output)?);
    writeln_line(
        &mut out,
        &json!({ "kind": "run_start", "samples": samples.len(), "model": NEMOTRON_MODEL, "embedding": args.embedding_model }),
    )?;

    let mut all_scores: Vec<ScoreRow> = Vec::new();
    let run_start = Instant::now();

    for (si, sample) in samples.iter().enumerate() {
        let user_id = sample.sample_id.clone();
        println!(
            "\n[{}/{}] sample {} — ingesting",
            si + 1,
            samples.len(),
            user_id
        );

        let memory = build_engine(llm.clone(), embedder.clone())?;

        // ---- ingestion: one add() per session ----
        let mut ingested = 0usize;
        let session_keys = sorted_session_keys(&sample.conversation);
        for (ss, sk) in session_keys.iter().enumerate() {
            if matches!(args.max_sessions, Some(m) if ss >= m) {
                break;
            }
            let turns: Vec<Turn> = match sample.conversation.sessions.get(sk) {
                Some(Value::Array(a)) => a
                    .iter()
                    .filter_map(|t| serde_json::from_value::<Turn>(t.clone()).ok())
                    .collect(),
                _ => Vec::new(),
            };
            if turns.is_empty() {
                continue;
            }
            let date_str = sample
                .conversation
                .sessions
                .get(&format!("{sk}_date_time"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let mut messages = Vec::with_capacity(turns.len() + 1);
            if !date_str.is_empty() {
                messages.push(Message::text(
                    "user",
                    format!("[Conversation date: {date_str}]"),
                ));
            }
            let a = sample.conversation.speaker_a.as_deref().unwrap_or("");
            for t in &turns {
                let role = if t.speaker == a { "user" } else { "assistant" };
                messages.push(Message::text(role, format!("{}: {}", t.speaker, t.text)));
            }

            let started = Instant::now();
            let res = memory
                .add(
                    MessageInput::Messages(messages),
                    AddMemoryOptions {
                        entity: Entity {
                            user_id: Some(user_id.clone()),
                            ..Default::default()
                        },
                        infer: Some(true),
                        ..Default::default()
                    },
                )
                .await;
            match res {
                Ok(r) => {
                    ingested += r.results.len();
                    println!(
                        "    {}: +{} memories ({}ms)",
                        sk,
                        r.results.len(),
                        started.elapsed().as_millis()
                    );
                }
                Err(e) => println!("    {}: extraction error: {e}", sk),
            }
        }
        println!("  sample {}: {} memories stored", user_id, ingested);

        // ---- QA ----
        let mut qas = stratified(&sample.qa, args.questions.unwrap_or(sample.qa.len()));
        for (qi, qa) in qas.iter().enumerate() {
            let started = Instant::now();
            let search = match memory
                .search(
                    &qa.question,
                    SearchMemoryOptions {
                        filters: Some(SearchFilters {
                            user_id: Some(user_id.clone()),
                            ..Default::default()
                        }),
                        top_k: Some(args.top_k as u32),
                        threshold: Some(args.threshold),
                        ..Default::default()
                    },
                )
                .await
            {
                Ok(s) => s,
                Err(e) => {
                    println!("    Q{:02}: search error: {e}", qi + 1);
                    continue;
                }
            };
            let context = search
                .results
                .iter()
                .map(|m| format!("- {}", m.memory))
                .collect::<Vec<_>>()
                .join("\n");

            let suffix = if qa.category == Some(2) {
                " These conversations took place in 2022-2023. Answer with the exact date or time phrase from the context."
            } else {
                ""
            };
            let prompt = format!(
                "Context:\n{context}\n\nBased on the above context, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\n\nQuestion: {q}{suffix}\nShort answer:",
                q = qa.question.trim_end_matches('?'),
            );
            let chat = match llm
                .generate_chat(vec![
                    Message::text("system", "You answer questions using ONLY the provided context. Reply with a short phrase, nothing else."),
                    Message::text("user", prompt),
                ])
                .await
            {
                Ok(c) => c,
                Err(e) => {
                    println!("    Q{:02}: answer error: {e}", qi + 1);
                    continue;
                }
            };
            let pred = clean_answer(&chat.content);

            let bleu = bleu1(&pred, &qa.gold());
            let sem = semantic(&embedder, &pred, &qa.gold()).await.unwrap_or(0.0);
            let row = ScoreRow {
                sample_id: user_id.clone(),
                category: qa.category,
                question: qa.question.clone(),
                gold: qa.gold(),
                pred: pred.clone(),
                bleu1: bleu,
                semantic: sem,
                context_n: search.results.len(),
                elapsed_ms: started.elapsed().as_millis(),
            };
            println!(
                "    Q{:02} [cat{:?}] bleu1={:.2} sem={:.1} pred={:?} (gold={:?}, {}ms)",
                qi + 1,
                qa.category,
                bleu,
                sem,
                truncate(&pred, 50),
                truncate(&qa.gold(), 50),
                row.elapsed_ms
            );
            writeln_line(
                &mut out,
                &json!({ "kind": "qa", "sample": &row.sample_id, "category": row.category, "question": &row.question, "gold": &row.gold, "pred": &row.pred, "bleu1": row.bleu1, "semantic": row.semantic, "context_n": row.context_n, "elapsed_ms": row.elapsed_ms }),
            )?;
            all_scores.push(row);
        }
        // Free the per-sample in-memory store.
        drop(memory);
    }

    // ---- aggregate ----
    let summary = summarize(&all_scores);
    println!(
        "\n=== SUMMARY ({:.1}s) ===",
        run_start.elapsed().as_secs_f64()
    );
    println!("Q answered: {}", summary.answered);
    println!("BLEU-1  mean: {:.2}", summary.bleu_mean);
    println!("Semantic mean: {:.2} / 100", summary.semantic_mean);
    for cat in [1, 2, 3, 4, 5] {
        if let Some(c) = summary.by_category.get(&cat) {
            println!(
                "  cat{} (n={:3}): bleu1={:.2}  sem={:.2}",
                cat, c.n, c.bleu_mean, c.semantic_mean
            );
        }
    }
    writeln_line(
        &mut out,
        &json!({ "kind": "summary", "answered": summary.answered, "bleu_mean": summary.bleu_mean, "semantic_mean": summary.semantic_mean, "by_category": summary.by_category }),
    )?;
    out.flush()?;
    println!("\nResults: {}", args.output.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// Engine construction
// ---------------------------------------------------------------------------

fn build_engine(
    llm: Arc<dyn Llm>,
    embedder: Arc<dyn Embedder>,
) -> Result<Memory, Box<dyn std::error::Error>> {
    let partial = PartialMemoryConfig::from_json(json!({
        "embedder": { "provider": "ollama", "config": { "model": "nomic-embed-text:latest", "baseURL": "http://localhost:11434/v1" } },
        "vectorStore": { "provider": "memory", "config": { "dimension": 768 } },
        "llm": { "provider": "openai" },
        "historyStore": { "provider": "dummy" }
    }))?;
    let merged = ConfigManager::merge_config(partial)?;
    let db = Arc::new(DummyHistoryManager) as Arc<dyn HistoryManager>;
    let memory = Memory::from_merged(merged, Some(embedder), Some(llm), Some(db))?;
    Ok(memory)
}

/// Round-robin pick up to `n` questions across categories so every category
/// is represented in the sample.
fn stratified(qas: &[Qa], n: usize) -> Vec<Qa> {
    if n >= qas.len() {
        return qas.to_vec();
    }
    let mut buckets: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, q) in qas.iter().enumerate() {
        buckets.entry(q.category.unwrap_or(0)).or_default().push(i);
    }
    let mut cats: Vec<i64> = buckets.keys().copied().collect();
    cats.sort();
    let mut pos: HashMap<i64, usize> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut progressed = false;
        for c in &cats {
            if out.len() >= n {
                break;
            }
            let idxs = buckets.get(c).unwrap();
            let p = pos.entry(*c).or_default();
            if *p < idxs.len() {
                out.push(qas[idxs[*p]].clone());
                *p += 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    out
}

fn sorted_session_keys(conv: &Conversation) -> Vec<String> {
    let mut keys: Vec<(u32, String)> = conv
        .sessions
        .keys()
        .filter_map(|k| {
            let k = k.as_str();
            k.strip_prefix("session_")
                .and_then(|rest| rest.split('_').next().unwrap_or(rest).parse::<u32>().ok())
                .map(|n| (n, k.to_string()))
        })
        .filter(|(_, k)| !k.ends_with("date_time"))
        .collect();
    keys.sort_by_key(|(n, _)| *n);
    keys.into_iter().map(|(_, k)| k).collect()
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ScoreRow {
    sample_id: String,
    category: Option<i64>,
    question: String,
    gold: String,
    pred: String,
    bleu1: f64,
    semantic: f64,
    context_n: usize,
    elapsed_ms: u128,
}

#[derive(serde::Serialize)]
struct CatStat {
    n: usize,
    bleu_mean: f64,
    semantic_mean: f64,
}
struct Summary {
    answered: usize,
    bleu_mean: f64,
    semantic_mean: f64,
    by_category: HashMap<i64, CatStat>,
}

fn summarize(rows: &[ScoreRow]) -> Summary {
    let n = rows.len();
    let bleu_mean = rows.iter().map(|r| r.bleu1).sum::<f64>() / n.max(1) as f64;
    let sem_mean = rows.iter().map(|r| r.semantic).sum::<f64>() / n.max(1) as f64;
    let mut by_cat: HashMap<i64, (usize, f64, f64)> = HashMap::new();
    for r in rows {
        let cat = r.category.unwrap_or(0);
        let e = by_cat.entry(cat).or_insert((0, 0.0, 0.0));
        e.0 += 1;
        e.1 += r.bleu1;
        e.2 += r.semantic;
    }
    let by_category = by_cat
        .into_iter()
        .map(|(cat, (n, b, s))| {
            (
                cat,
                CatStat {
                    n,
                    bleu_mean: b / n as f64,
                    semantic_mean: s / n as f64,
                },
            )
        })
        .collect();
    Summary {
        answered: n,
        bleu_mean,
        semantic_mean: sem_mean,
        by_category,
    }
}

/// Modified unigram precision (BLEU-1), no brevity penalty.
fn bleu1(pred: &str, gold: &str) -> f64 {
    let p = tokenize(pred);
    if p.is_empty() {
        return 0.0;
    }
    let mut gold_counts: HashMap<String, u32> = HashMap::new();
    for t in tokenize(gold) {
        *gold_counts.entry(t).or_insert(0) += 1;
    }
    let mut hits = 0u32;
    for t in &p {
        if let Some(c) = gold_counts.get_mut(t) {
            if *c > 0 {
                *c -= 1;
                hits += 1;
            }
        }
    }
    hits as f64 / p.len() as f64
}

fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// Cosine similarity × 100 between predicted and gold answer embeddings.
async fn semantic(
    embedder: &Arc<dyn Embedder>,
    pred: &str,
    gold: &str,
) -> Result<f64, Box<dyn std::error::Error>> {
    if pred.trim().is_empty() {
        return Ok(0.0);
    }
    let (p, g) = tokio::try_join!(embedder.embed(pred), embedder.embed(gold))?;
    Ok(cosine(&p, &g) * 100.0)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum::<f64>();
    let na = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Strip common reasoning-model artifacts from a short answer.
fn clean_answer(s: &str) -> String {
    let s = s.trim();
    // Drop a leading "Short answer:" / "Answer:" label if present.
    let s = s
        .strip_prefix("Short answer:")
        .or_else(|| s.strip_prefix("Answer:"))
        .map(str::trim)
        .unwrap_or(s);
    // Take up to the first newline (reasoning models sometimes append notes).
    s.lines()
        .next()
        .unwrap_or(s)
        .trim()
        .trim_end_matches('.')
        .trim()
        .to_string()
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn truncate(s: &str, n: usize) -> String {
    let s: String = s.chars().take(n).collect();
    if s.chars().count() == n {
        format!("{s}…")
    } else {
        s
    }
}

fn writeln_line(
    w: &mut std::io::BufWriter<std::fs::File>,
    v: &Value,
) -> Result<(), Box<dyn std::error::Error>> {
    serde_json::to_writer(&mut *w, v)?;
    use std::io::Write;
    w.write_all(b"\n")?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Args
// ---------------------------------------------------------------------------

struct Args {
    data: std::path::PathBuf,
    samples: Option<usize>,
    max_sessions: Option<usize>,
    questions: Option<usize>,
    output: std::path::PathBuf,
    top_k: usize,
    threshold: f64,
    delay_ms: u64,
    embedding_model: String,
    embedding_base_url: String,
    max_tokens: u32,
    reasoning_budget: u32,
    timeout_secs: u64,
}

impl Args {
    fn parse() -> Result<Self, Box<dyn std::error::Error>> {
        let mut a = Self {
            data: "locomo10.json".into(),
            samples: None,
            max_sessions: None,
            questions: None,
            output: "target/locomo.jsonl".into(),
            top_k: 10,
            threshold: 0.1,
            delay_ms: 1000,
            embedding_model: "nomic-embed-text:latest".into(),
            embedding_base_url: "http://localhost:11434/v1".into(),
            max_tokens: 4096,
            reasoning_budget: 2048,
            timeout_secs: 300,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut val = || -> Result<String, Box<dyn std::error::Error>> {
                it.next()
                    .ok_or_else(|| format!("missing value for {flag}").into())
            };
            match flag.as_str() {
                "--data" => a.data = val()?.into(),
                "--samples" => a.samples = Some(val()?.parse()?),
                "--max-sessions" => a.max_sessions = Some(val()?.parse()?),
                "--questions" => a.questions = Some(val()?.parse()?),
                "--output" => a.output = val()?.into(),
                "--top-k" => a.top_k = val()?.parse()?,
                "--threshold" => a.threshold = val()?.parse()?,
                "--delay-ms" => a.delay_ms = val()?.parse()?,
                "--embedding-model" => a.embedding_model = val()?,
                "--embedding-base-url" => a.embedding_base_url = val()?,
                "--max-tokens" => a.max_tokens = val()?.parse()?,
                "--reasoning-budget" => a.reasoning_budget = val()?.parse()?,
                "--timeout-secs" => a.timeout_secs = val()?.parse()?,
                "--help" | "-h" => {
                    eprintln!(
                        "Options: --data --samples N --max-sessions N --questions N --output PATH --top-k N --threshold F --delay-ms N --reasoning-budget N --max-tokens N --timeout-secs N --embedding-model M --embedding-base-url U"
                    );
                    std::process::exit(0);
                }
                other => return Err(format!("unknown arg: {other}").into()),
            }
        }
        Ok(a)
    }
}
