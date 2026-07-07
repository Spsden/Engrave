//! BM25 ranker.
//!
//! 1:1 port of: [`mem0-ts/oss/src/utils/bm25.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/utils/bm25.ts)

use std::collections::HashMap;

/// Okapi BM25 over a fixed corpus (mirrors the TS `BM25` class).
pub struct Bm25 {
    documents: Vec<Vec<String>>,
    k1: f64,
    b: f64,
    avg_doc_length: f64,
    doc_freq: HashMap<String, u32>,
    doc_lengths: Vec<usize>,
    idf: HashMap<String, f64>,
}

impl Bm25 {
    /// Build a ranker with the standard Okapi params `k1 = 1.5`, `b = 0.75`.
    pub fn new(documents: Vec<Vec<String>>, k1: f64, b: f64) -> Self {
        let doc_lengths: Vec<usize> = documents.iter().map(|d| d.len()).collect();
        let total: usize = doc_lengths.iter().sum();
        let n = documents.len().max(1);
        let avg_doc_length = total as f64 / n as f64;

        let mut me = Self {
            documents,
            k1,
            b,
            avg_doc_length,
            doc_freq: HashMap::new(),
            doc_lengths,
            idf: HashMap::new(),
        };
        me.compute_idf();
        me
    }

    fn compute_idf(&mut self) {
        let n = self.documents.len();
        // Count document frequency for each distinct term.
        for doc in &self.documents {
            let mut terms = std::collections::HashSet::new();
            for term in doc {
                terms.insert(term.clone());
            }
            for term in terms {
                *self.doc_freq.entry(term).or_insert(0) += 1;
            }
        }
        // IDF using the +1 smoothed form from the TS source.
        for (term, freq) in &self.doc_freq {
            let idf = ((n as f64 - *freq as f64 + 0.5) / (*freq as f64 + 0.5) + 1.0).ln();
            self.idf.insert(term.clone(), idf);
        }
    }

    fn score(&self, query: &[String], doc_idx: usize) -> f64 {
        let doc = &self.documents[doc_idx];
        let doc_length = self.doc_lengths[doc_idx] as f64;
        let mut score = 0.0;

        // Term frequencies within this document.
        let mut tf: HashMap<&String, usize> = HashMap::new();
        for t in doc {
            *tf.entry(t).or_insert(0) += 1;
        }

        for term in query {
            let tf_val = *tf.get(term).unwrap_or(&0) as f64;
            if tf_val == 0.0 {
                continue;
            }
            let idf = *self.idf.get(term).unwrap_or(&0.0);
            score += (idf * tf_val * (self.k1 + 1.0))
                / (tf_val + self.k1 * (1.0 - self.b + (self.b * doc_length) / self.avg_doc_length));
        }
        score
    }

    /// Return the corpus documents ranked by relevance to `query` (best first).
    pub fn search(&self, query: Vec<String>) -> Vec<&Vec<String>> {
        let mut scored: Vec<(usize, f64)> = (0..self.documents.len())
            .map(|i| (i, self.score(&query, i)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.iter().map(|(i, _)| &self.documents[*i]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn ranks_relevant_doc_first() {
        let corpus = vec![
            doc("the quick brown fox"),
            doc("rust is a systems programming language"),
            doc("fox fox fox the lazy dog"),
        ];
        let bm = Bm25::new(corpus, 1.5, 0.75);
        let ranked = bm.search(doc("fox dog"));
        // Documents containing the query terms must outrank the irrelevant one.
        let top_text = ranked[0].first().map(String::as_str).unwrap_or("");
        assert!(top_text == "fox" || top_text == "the");
    }

    #[test]
    fn empty_corpus_is_safe() {
        let bm = Bm25::new(vec![], 1.5, 0.75);
        let ranked = bm.search(doc("anything"));
        assert!(ranked.is_empty());
    }
}
