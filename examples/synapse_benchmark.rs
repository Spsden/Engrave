use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use mem0::config::PartialMemoryConfig;
use mem0::memory::{AddMemoryOptions, Entity, Memory, MessageInput, SearchMemoryOptions};
use mem0::types::SearchFilters;
use serde::Deserialize;
use serde_json::{json, Map, Value};

const DEFAULT_FIXTURE: &str =
    "/Volumes/Fatboi/mentedb-grasp/benchmarks/fixtures/synapse_production_memory.json";
const DEFAULT_OUTPUT: &str = "target/synapse_mem0_results.jsonl";
const USER_ID: &str = "synapse-benchmark-user";

#[derive(Debug, Deserialize)]
struct Fixture {
    id: String,
    project_context: String,
    memory_bank: Vec<MemoryBankSection>,
    turns: Vec<TurnFixture>,
}

#[derive(Debug, Deserialize)]
struct MemoryBankSection {
    section: String,
    #[serde(default)]
    tags: Vec<String>,
    items: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct TurnFixture {
    id: String,
    phase: Option<String>,
    title: Option<String>,
    question: String,
    #[serde(default)]
    required_context_terms: Vec<String>,
    #[serde(default)]
    forbidden_context_terms: Vec<String>,
}

#[derive(Debug, serde::Serialize)]
struct TurnRecord {
    kind: &'static str,
    turn_index: usize,
    turn_id: String,
    phase: Option<String>,
    title: Option<String>,
    question: String,
    context_count: usize,
    context_total: usize,
    context_matched: usize,
    context_pass: bool,
    missing_context_terms: Vec<String>,
    forbidden_context_terms: Vec<String>,
    forbidden_matched_terms: Vec<String>,
    forbidden_pass: bool,
    context_snippets: Vec<String>,
    top_results: Vec<ResultRecord>,
    elapsed_ms: u128,
}

#[derive(Debug, serde::Serialize)]
struct ResultRecord {
    rank: usize,
    id: String,
    score: Option<f64>,
    memory: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse()?;
    let fixture: Fixture = serde_json::from_str(&fs::read_to_string(&args.fixture)?)?;
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(run_benchmark(fixture, args))
}

async fn run_benchmark(fixture: Fixture, args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let memory = Memory::new(PartialMemoryConfig::from_json(json!({
        "embedder": {
            "provider": args.embedding_provider,
            "config": {
                "model": args.embedding_model,
                "baseURL": args.embedding_base_url
            }
        },
        "vectorStore": {
            "provider": "memory",
            "config": {
                "collectionName": "synapse_mem0_benchmark"
            }
        },
        "llm": { "provider": "mock" },
        "historyStore": {
            "provider": "sqlite",
            "config": { "historyDbPath": ":memory:" }
        }
    }))?)?;

    let output = File::create(&args.output)?;
    let mut writer = BufWriter::new(output);

    let seeded = seed_memory_bank(&memory, &fixture).await?;
    write_json_line(
        &mut writer,
        &json!({
            "kind": "run_start",
            "fixture_id": fixture.id,
            "project_context": fixture.project_context,
            "runner": "mem0-rust",
            "user_id": USER_ID,
            "seeded_memory_count": seeded,
            "embedding_provider": args.embedding_provider,
            "embedding_model": args.embedding_model,
            "top_k": args.top_k,
            "threshold": args.threshold,
        }),
    )?;

    println!("Fixture: {}", fixture.id);
    println!("Seeded memories: {seeded}");
    println!(
        "Embedding: {} / {}",
        args.embedding_provider, args.embedding_model
    );
    println!("Top-K: {}", args.top_k);
    println!("Output: {}", args.output.display());

    let mut records = Vec::new();
    for (idx, turn) in fixture.turns.iter().enumerate() {
        let started = Instant::now();
        let result = memory
            .search(
                &turn.question,
                SearchMemoryOptions {
                    filters: Some(SearchFilters {
                        user_id: Some(USER_ID.to_string()),
                        ..Default::default()
                    }),
                    top_k: Some(args.top_k as u32),
                    threshold: Some(args.threshold),
                    explain: Some(true),
                    ..Default::default()
                },
            )
            .await?;
        let elapsed_ms = started.elapsed().as_millis();

        let context_text = result
            .results
            .iter()
            .map(|item| item.memory.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let missing = missing_terms(&context_text, &turn.required_context_terms);
        let forbidden_matched = matched_terms(&context_text, &turn.forbidden_context_terms);
        let context_pass = missing.is_empty() && forbidden_matched.is_empty();

        let top_results: Vec<ResultRecord> = result
            .results
            .iter()
            .enumerate()
            .map(|(rank, item)| ResultRecord {
                rank: rank + 1,
                id: item.id.clone(),
                score: item.score,
                memory: item.memory.clone(),
            })
            .collect();

        let record = TurnRecord {
            kind: "turn",
            turn_index: idx + 1,
            turn_id: turn.id.clone(),
            phase: turn.phase.clone(),
            title: turn.title.clone(),
            question: turn.question.clone(),
            context_count: result.results.len(),
            context_total: turn.required_context_terms.len(),
            context_matched: turn.required_context_terms.len() - missing.len(),
            context_pass,
            missing_context_terms: missing,
            forbidden_context_terms: turn.forbidden_context_terms.clone(),
            forbidden_matched_terms: forbidden_matched,
            forbidden_pass: turn.forbidden_context_terms.is_empty()
                || matched_terms(&context_text, &turn.forbidden_context_terms).is_empty(),
            context_snippets: top_results
                .iter()
                .map(|item| snippet(&item.memory, 220))
                .collect(),
            top_results,
            elapsed_ms,
        };

        print_turn_summary(&record);
        write_json_line(&mut writer, &record)?;
        records.push(record);
    }

    let passed = records.iter().filter(|record| record.context_pass).count();
    write_json_line(
        &mut writer,
        &json!({
            "kind": "summary",
            "fixture_id": fixture.id,
            "runner": "mem0-rust",
            "turns": records.len(),
            "context_passed": passed,
            "context_failed": records.len() - passed,
            "context_pass_rate": if records.is_empty() { 0.0 } else { passed as f64 / records.len() as f64 },
        }),
    )?;
    writer.flush()?;

    println!();
    println!(
        "Context pass rate: {}/{} ({:.1}%)",
        passed,
        records.len(),
        if records.is_empty() {
            0.0
        } else {
            passed as f64 / records.len() as f64 * 100.0
        }
    );

    Ok(())
}

async fn seed_memory_bank(
    memory: &Memory,
    fixture: &Fixture,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut count = 0;
    for section in &fixture.memory_bank {
        for item in &section.items {
            let text = format!("[{}] {}", section.section, item);
            let mut metadata = Map::new();
            metadata.insert("fixture".to_string(), Value::String(fixture.id.clone()));
            metadata.insert(
                "section".to_string(),
                Value::String(section.section.clone()),
            );
            metadata.insert(
                "tags".to_string(),
                Value::Array(section.tags.iter().cloned().map(Value::String).collect()),
            );
            memory
                .add(
                    MessageInput::String(text),
                    AddMemoryOptions {
                        entity: Entity {
                            user_id: Some(USER_ID.to_string()),
                            ..Default::default()
                        },
                        infer: Some(false),
                        metadata: Some(metadata),
                        ..Default::default()
                    },
                )
                .await?;
            count += 1;
        }
    }
    Ok(count)
}

fn missing_terms(text: &str, terms: &[String]) -> Vec<String> {
    let normalized = normalize(text);
    terms
        .iter()
        .filter(|term| !normalized.contains(&normalize(term)))
        .cloned()
        .collect()
}

fn matched_terms(text: &str, terms: &[String]) -> Vec<String> {
    let normalized = normalize(text);
    terms
        .iter()
        .filter(|term| normalized.contains(&normalize(term)))
        .cloned()
        .collect()
}

fn normalize(value: &str) -> String {
    value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn snippet(value: &str, max_chars: usize) -> String {
    value.replace('\n', " ").chars().take(max_chars).collect()
}

fn print_turn_summary(record: &TurnRecord) {
    let status = if record.context_pass { "PASS" } else { "FAIL" };
    println!(
        "{:02}. {}: {} ({}/{} context terms, {}ms)",
        record.turn_index,
        record.turn_id,
        status,
        record.context_matched,
        record.context_total,
        record.elapsed_ms
    );
    if !record.missing_context_terms.is_empty() {
        println!("    missing: {}", record.missing_context_terms.join(", "));
    }
    for snippet in record.context_snippets.iter().take(3) {
        println!("    context: {snippet}");
    }
}

fn write_json_line<T: serde::Serialize>(
    writer: &mut BufWriter<File>,
    value: &T,
) -> Result<(), Box<dyn std::error::Error>> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    Ok(())
}

#[derive(Debug)]
struct Args {
    fixture: PathBuf,
    output: PathBuf,
    embedding_provider: String,
    embedding_model: String,
    embedding_base_url: String,
    top_k: usize,
    threshold: f64,
}

impl Args {
    fn parse() -> Result<Self, Box<dyn std::error::Error>> {
        let mut args = Self {
            fixture: PathBuf::from(DEFAULT_FIXTURE),
            output: PathBuf::from(DEFAULT_OUTPUT),
            embedding_provider: "ollama".to_string(),
            embedding_model: "nomic-embed-text:latest".to_string(),
            embedding_base_url: "http://localhost:11434/v1".to_string(),
            top_k: 10,
            threshold: 0.0,
        };
        let mut values = std::env::args().skip(1);
        while let Some(flag) = values.next() {
            match flag.as_str() {
                "--fixture" => args.fixture = PathBuf::from(next_value(&mut values, &flag)?),
                "--output" => args.output = PathBuf::from(next_value(&mut values, &flag)?),
                "--embedding-provider" => {
                    args.embedding_provider = next_value(&mut values, &flag)?;
                }
                "--embedding-model" => args.embedding_model = next_value(&mut values, &flag)?,
                "--embedding-base-url" => {
                    args.embedding_base_url = next_value(&mut values, &flag)?;
                }
                "--top-k" => args.top_k = next_value(&mut values, &flag)?.parse()?,
                "--threshold" => args.threshold = next_value(&mut values, &flag)?.parse()?,
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}").into()),
            }
        }
        Ok(args)
    }
}

fn next_value(
    values: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    values
        .next()
        .ok_or_else(|| format!("{flag} requires a value").into())
}

fn print_help() {
    println!("Run the Synapse production fixture against mem0-rust.");
    println!();
    println!("Options:");
    println!("  --fixture <path>                 Defaults to {DEFAULT_FIXTURE}");
    println!("  --output <path>                  Defaults to {DEFAULT_OUTPUT}");
    println!("  --embedding-provider <provider>  Defaults to ollama");
    println!("  --embedding-model <model>        Defaults to nomic-embed-text:latest");
    println!("  --embedding-base-url <url>       Defaults to http://localhost:11434/v1");
    println!("  --top-k <n>                      Defaults to 10");
    println!("  --threshold <score>              Defaults to 0.0");
}
