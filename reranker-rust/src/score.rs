//! Vector similarity, score blending and fingerprints: no I/O.

use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};

pub const EFFNET: &str = "discogs-effnet";
pub const STYLE: &str = "discogs400";
pub const CLAP: &str = "clap-music";

const PROVENANCE_WEIGHT: f64 = 0.45;
const EFFNET_WEIGHT: f64 = 0.55;
const CLAP_WEIGHT: f64 = 0.30;
const STYLE_WEIGHT: f64 = 0.15;
/// Bump when scoring changes in a way the models, weights and top-k do not show. A changed
/// signature forces one complete rebuild.
const ALGORITHM_VERSION: u32 = 2;

/// One embedding space: unit vectors stored back to back, `dim` values per key.
#[derive(Default)]
pub struct Space {
    keys: Vec<String>,
    values: Vec<f32>,
    dim: usize,
}

pub struct Affinity {
    pub similarity: f64,
    pub neighbor: String,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Independent lanes let the compiler vectorize a sum it may not reorder itself.
    const LANES: usize = 16;
    let (a_body, a_tail) = a.split_at(a.len() - a.len() % LANES);
    let (b_body, b_tail) = b.split_at(a_body.len());
    let mut lanes = [0.0f32; LANES];
    for (x, y) in a_body
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(b_body.as_chunks::<LANES>().0)
    {
        for i in 0..LANES {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// Decodes a little-endian float32 blob and scales it to unit length.
pub fn unit_vector(key: &str, blob: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        !blob.is_empty() && blob.len().is_multiple_of(4),
        "embedding for {key} is not a float32 vector ({} bytes)",
        blob.len()
    );
    let mut vector: Vec<f32> = blob
        .as_chunks()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    let norm = dot(&vector, &vector).sqrt() + 1e-9;
    vector.iter_mut().for_each(|x| *x /= norm);
    Ok(vector)
}

impl Space {
    pub fn add(&mut self, key: String, vector: &[f32]) -> Result<()> {
        if self.keys.is_empty() {
            self.dim = vector.len();
        }
        ensure!(
            vector.len() == self.dim,
            "embedding for {key} has {} dimensions, expected {}",
            vector.len(),
            self.dim
        );
        self.values.extend_from_slice(vector);
        self.keys.push(key);
        Ok(())
    }

    /// Mean cosine similarity to the `top_k` nearest keys (at least one), clamped to 0..1, and
    /// the nearest key. `None` when the space is empty or `vector` has another dimension.
    pub fn affinity(&self, vector: &[f32], top_k: usize) -> Option<Affinity> {
        if self.keys.is_empty() || vector.len() != self.dim {
            return None;
        }
        let mut hits: Vec<(f32, usize)> = self
            .values
            .chunks_exact(self.dim)
            .enumerate()
            .map(|(i, row)| (dot(row, vector), i))
            .collect();
        // Best first; an equal similarity keeps the earlier key.
        let best_first =
            |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        let count = top_k.clamp(1, hits.len());
        hits.select_nth_unstable_by(count - 1, best_first);
        hits.truncate(count);
        hits.sort_unstable_by(best_first);
        let mean = hits.iter().map(|hit| f64::from(hit.0)).sum::<f64>() / count as f64;
        Some(Affinity {
            similarity: mean.clamp(0.0, 1.0),
            neighbor: self.keys[hits[0].1].clone(),
        })
    }
}

pub fn content_score(effnet: f64, clap: f64, style: f64) -> f64 {
    EFFNET_WEIGHT * effnet + CLAP_WEIGHT * clap + STYLE_WEIGHT * style
}

pub fn combined_score(provenance_norm: f64, content: f64) -> f64 {
    PROVENANCE_WEIGHT * provenance_norm + (1.0 - PROVENANCE_WEIGHT) * content
}

/// Min-max normalization; every score is 1 when they are all equal.
pub fn normalize(score: f64, low: f64, high: f64) -> f64 {
    if high == low {
        1.0
    } else {
        (score - low) / (high - low)
    }
}

// Existing databases store these fingerprints in the spelling of the original Python version.
// Changing the spelling forces one complete rebuild.

/// SHA-256 of each part followed by a NUL, in lowercase hex.
pub fn hash_parts<S: AsRef<str>>(parts: impl IntoIterator<Item = S>) -> String {
    let mut digest = Sha256::new();
    for part in parts {
        digest.update(part.as_ref());
        digest.update([0]);
    }
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Python's `float.hex()` for finite values.
pub fn float_hex(x: f64) -> String {
    let bits = x.to_bits();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let exponent = (bits >> 52) & 0x7ff;
    let mantissa = bits & ((1 << 52) - 1);
    match (exponent, mantissa) {
        (0, 0) => format!("{sign}0x0.0p+0"),
        (0, _) => format!("{sign}0x0.{mantissa:013x}p-1022"),
        _ => format!("{sign}0x1.{mantissa:013x}p{:+}", exponent as i64 - 1023),
    }
}

/// The `candidate_rerank_state` value, spelled as `json.dumps(state, sort_keys=True)`.
pub fn state_json(reference: &str, top_k: usize, low: f64, high: f64) -> String {
    format!(
        r#"{{"bounds": ["{}", "{}"], "reference": "{reference}", "scoring": "{}"}}"#,
        float_hex(low),
        float_hex(high),
        scoring_fingerprint(top_k)
    )
}

fn scoring_fingerprint(top_k: usize) -> String {
    let mut parts = vec![ALGORITHM_VERSION.to_string(), top_k.to_string()];
    parts.extend([EFFNET, STYLE, CLAP].map(String::from));
    parts.extend([PROVENANCE_WEIGHT, EFFNET_WEIGHT, CLAP_WEIGHT, STYLE_WEIGHT].map(float_hex));
    hash_parts(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_hex_matches_python() {
        assert_eq!(float_hex(0.0), "0x0.0p+0");
        assert_eq!(float_hex(-0.0), "-0x0.0p+0");
        assert_eq!(float_hex(1.0), "0x1.0000000000000p+0");
        assert_eq!(float_hex(-10.0), "-0x1.4000000000000p+3");
        assert_eq!(float_hex(0.45), "0x1.ccccccccccccdp-2");
        assert_eq!(float_hex(f64::from_bits(1)), "0x0.0000000000001p-1022");
    }

    #[test]
    fn fingerprints_match_python() {
        // hashlib.sha256(b"a\0bc\0").hexdigest() and _scoring_fingerprint(10)
        assert_eq!(
            hash_parts(["a", "bc"]),
            "aa795aa4bbb6117911ef062e271bcb05ccfd58ea439da7d46a44e3a3fcefa790"
        );
        assert_eq!(
            scoring_fingerprint(10),
            "2961c1230ae93ee154f5c5fc4724578d72b7aa709a3886205d062d4359829420"
        );
    }

    #[test]
    fn dot_covers_the_lanes_and_the_tail() {
        let a: Vec<f32> = (1..=35).map(|i| i as f32).collect();
        assert_eq!(dot(&a, &[2.0; 35]), 1260.0);
    }

    #[test]
    fn affinity_averages_the_nearest_keys_and_names_the_closest() {
        let mut space = Space::default();
        space.add("far".into(), &[-1.0, 0.0]).unwrap();
        space.add("near".into(), &[1.0, 0.0]).unwrap();
        space.add("tied".into(), &[1.0, 0.0]).unwrap();
        space.add("side".into(), &[0.0, 1.0]).unwrap();
        let at = |k| space.affinity(&[1.0, 0.0], k).unwrap();
        assert_eq!(at(1).neighbor, "near");
        assert_eq!(at(0).similarity, 1.0);
        assert_eq!(at(3).similarity, 2.0 / 3.0);
        assert_eq!(at(99).similarity, 0.25);
        assert!(space.affinity(&[1.0], 1).is_none());
        assert!(space.add("short".into(), &[1.0]).is_err());
    }

    #[test]
    fn malformed_vectors_are_refused_and_equal_scores_normalize_to_one() {
        assert!(unit_vector("k", &[1, 2, 3]).is_err());
        assert_eq!(normalize(3.0, 3.0, 3.0), 1.0);
        assert_eq!(normalize(5.0, 0.0, 10.0), 0.5);
    }
}
