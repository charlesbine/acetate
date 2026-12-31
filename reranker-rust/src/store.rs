//! Reads and writes acetate's SQLite tables.

use std::path::Path;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use chrono::{SecondsFormat, Utc};
use rusqlite::{
    params, Connection, OpenFlags, OptionalExtension, Row, Transaction, TransactionBehavior,
};

use crate::score::{
    combined_score, content_score, float_hex, hash_parts, normalize, state_json, unit_vector,
    Affinity, Space, CLAP, EFFNET, STYLE,
};

const STATE_KEY: &str = "candidate_rerank_state";
const LIBRARY: &str = "(rs.liked = 1 OR rs.homed = 1 OR rs.plays >= 5)";

pub struct Summary {
    pub ranked: usize,
    pub duplicates: usize,
}

struct Candidate {
    key: String,
    score: f64,
    stored: Option<String>,
    fingerprint: String,
}

/// Opens an existing database; a missing file is an error, never created.
fn open(path: &Path, access: OpenFlags) -> Result<Connection> {
    let conn = Connection::open_with_flags(path, access | OpenFlags::SQLITE_OPEN_NO_MUTEX)
        .with_context(|| format!("cannot open {}; use --db or ACETATE_DB", path.display()))?;
    conn.busy_timeout(Duration::from_secs(30))?;
    // acetate owns migrations, so refuse a schema that predates incremental reranking.
    let current: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('candidate_rerank') WHERE name = 'input_fingerprint')",
        [],
        |row| row.get(0),
    )?;
    ensure!(
        current,
        "not a current acetate database; run `acetate candidates rerank` once to migrate it"
    );
    Ok(conn)
}

/// Excludes embedded candidates whose ISRC already belongs to a library recording.
fn mark_isrc_duplicates(tx: &Transaction, now: &str) -> Result<usize> {
    let pairs: Vec<(String, String)> = tx
        .prepare(
            "SELECT DISTINCT cr.candidate_key, ce.external_id
             FROM candidate_recordings cr
             JOIN candidate_external_ids ce
               ON ce.candidate_key = cr.candidate_key AND ce.provider = 'isrc'
             WHERE cr.status = 'embedded'
             ORDER BY cr.candidate_key, ce.external_id",
        )?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let mut find = tx.prepare(
        "SELECT tr.recording_key
         FROM tracks t
         JOIN track_recording tr ON tr.track_id = t.track_id
         JOIN recording_stats rs ON rs.recording_key = tr.recording_key
         WHERE t.isrc = ?
         ORDER BY rs.liked DESC, rs.plays DESC
         LIMIT 1",
    )?;
    let mut marked = 0;
    for (key, isrc) in pairs {
        let library: Option<String> = find.query_row([&isrc], |row| row.get(0)).optional()?;
        let Some(library) = library else { continue };
        tx.execute(
            "INSERT INTO candidate_duplicates(
                 candidate_key, library_recording_key, method, external_id, updated_at)
             VALUES(?, ?, 'isrc', ?, ?)
             ON CONFLICT(candidate_key) DO UPDATE SET
                 library_recording_key=excluded.library_recording_key,
                 method=excluded.method,
                 external_id=excluded.external_id,
                 updated_at=excluded.updated_at",
            [&key, &library, &isrc, now],
        )?;
        tx.execute(
            "UPDATE candidate_recordings SET status='duplicate', updated_at=? WHERE candidate_key=?",
            [now, &key],
        )?;
        tx.execute("DELETE FROM candidate_rerank WHERE candidate_key=?", [&key])?;
        marked += 1;
    }
    Ok(marked)
}

/// `model|dim|bytes|updated_at`, from the columns starting at `at`.
fn embedding_part(row: &Row, at: usize) -> rusqlite::Result<String> {
    let model: String = row.get(at)?;
    let (dim, bytes): (i64, i64) = (row.get(at + 1)?, row.get(at + 2)?);
    let updated_at: String = row.get(at + 3)?;
    Ok(format!("{model}|{dim}|{bytes}|{updated_at}"))
}

/// Hashes the library inputs that can change a nearest neighbour, without reading vectors.
fn reference_fingerprint(tx: &Transaction) -> Result<String> {
    let parts: Vec<String> = tx
        .prepare(&format!(
            "SELECT rs.recording_key, e.model, e.dim, length(e.vector), COALESCE(e.updated_at, '')
             FROM recording_stats rs
             JOIN embeddings e ON e.recording_key = rs.recording_key
             WHERE {LIBRARY} AND e.model IN (?, ?, ?)
             ORDER BY rs.recording_key, e.model"
        ))?
        .query_map([EFFNET, STYLE, CLAP], |row| {
            Ok(format!(
                "{}|{}",
                row.get::<_, String>(0)?,
                embedding_part(row, 1)?
            ))
        })?
        .collect::<Result<_, _>>()?;
    Ok(hash_parts(parts))
}

/// Every embedded candidate, best provenance score first.
fn load_candidates(tx: &Transaction) -> Result<Vec<Candidate>> {
    let mut embeddings = tx.prepare(
        "SELECT model, dim, length(vector), COALESCE(updated_at, '')
         FROM embeddings
         WHERE recording_key = ? AND model IN (?, ?, ?)
         ORDER BY model",
    )?;
    let mut candidates = tx.prepare(
        "SELECT cr.candidate_key, cr.score, rr.input_fingerprint
         FROM candidate_recordings cr
         LEFT JOIN candidate_rerank rr ON rr.candidate_key = cr.candidate_key
         WHERE cr.status = 'embedded'
         ORDER BY cr.score DESC",
    )?;
    let loaded = candidates
        .query_map([], |row| {
            let (key, score): (String, f64) = (row.get(0)?, row.get(1)?);
            let mut parts = vec![float_hex(score)];
            for part in
                embeddings.query_map([&key, EFFNET, STYLE, CLAP], |e| embedding_part(e, 0))?
            {
                parts.push(part?);
            }
            Ok(Candidate {
                key,
                score,
                stored: row.get(2)?,
                fingerprint: hash_parts(parts),
            })
        })?
        .collect::<Result<_, _>>()?;
    Ok(loaded)
}

fn affinities(
    tx: &Transaction,
    model: &str,
    stale: &[Candidate],
    top_k: usize,
) -> Result<Vec<Option<Affinity>>> {
    let mut space = Space::default();
    let mut library = tx.prepare(&format!(
        "SELECT rs.recording_key, e.vector
         FROM recording_stats rs
         JOIN embeddings e ON e.recording_key = rs.recording_key AND e.model = ?
         WHERE {LIBRARY}
         ORDER BY rs.recording_key"
    ))?;
    let mut rows = library.query([model])?;
    while let Some(row) = rows.next()? {
        let key: String = row.get(0)?;
        let vector = unit_vector(&key, row.get_ref(1)?.as_blob()?)?;
        space.add(key, &vector)?;
    }
    let mut find =
        tx.prepare("SELECT vector FROM embeddings WHERE recording_key = ? AND model = ?")?;
    stale
        .iter()
        .map(|candidate| {
            let blob: Option<Vec<u8>> = find
                .query_row([&candidate.key, model], |row| row.get(0))
                .optional()?;
            let Some(blob) = blob else { return Ok(None) };
            Ok(space.affinity(&unit_vector(&candidate.key, &blob)?, top_k))
        })
        .collect()
}

/// Blends provenance with library affinity, rescoring only stale rows unless `full`. Any change
/// to the library, score bounds, `top_k`, weights or algorithm makes every row stale.
/// Everything happens in one transaction, so a failure leaves the database unchanged.
pub fn rerank(path: &Path, top_k: usize, full: bool) -> Result<Summary> {
    let mut conn = open(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    conn.pragma_update(None, "foreign_keys", true)?;
    // Spelled like Python's datetime.now(timezone.utc).isoformat().
    let now = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let summary = rerank_in(&tx, top_k, full, &now)?;
    tx.commit()?;
    Ok(summary)
}

fn rerank_in(tx: &Transaction, top_k: usize, full: bool, now: &str) -> Result<Summary> {
    let duplicates = mark_isrc_duplicates(tx, now)?;
    let mut stale = load_candidates(tx)?;
    let (Some(first), Some(last)) = (stale.first(), stale.last()) else {
        return Ok(Summary {
            ranked: 0,
            duplicates,
        });
    };
    let (high, low) = (first.score, last.score);

    let state = state_json(&reference_fingerprint(tx)?, top_k, low, high);
    let stored: Option<String> = tx
        .query_row(
            "SELECT value FROM kv_state WHERE key = ?",
            [STATE_KEY],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    if !full && stored.as_ref() == Some(&state) {
        stale.retain(|c| c.stored.as_ref() != Some(&c.fingerprint));
    }
    if stale.is_empty() {
        return Ok(Summary {
            ranked: 0,
            duplicates,
        });
    }

    let effnet = affinities(tx, EFFNET, &stale, top_k)?;
    let clap = affinities(tx, CLAP, &stale, top_k)?;
    let style = affinities(tx, STYLE, &stale, top_k)?;
    let mut upsert = tx.prepare(
        "INSERT INTO candidate_rerank(
             candidate_key, provenance_score, provenance_norm,
             effnet_similarity, clap_similarity, style_similarity,
             content_score, combined_score,
             effnet_neighbor_key, clap_neighbor_key, style_neighbor_key,
             input_fingerprint, updated_at)
         VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(candidate_key) DO UPDATE SET
             provenance_score=excluded.provenance_score,
             provenance_norm=excluded.provenance_norm,
             effnet_similarity=excluded.effnet_similarity,
             clap_similarity=excluded.clap_similarity,
             style_similarity=excluded.style_similarity,
             content_score=excluded.content_score,
             combined_score=excluded.combined_score,
             effnet_neighbor_key=excluded.effnet_neighbor_key,
             clap_neighbor_key=excluded.clap_neighbor_key,
             style_neighbor_key=excluded.style_neighbor_key,
             input_fingerprint=excluded.input_fingerprint,
             updated_at=excluded.updated_at",
    )?;
    let mut ranked = 0;
    for (((candidate, effnet), clap), style) in stale.iter().zip(effnet).zip(clap).zip(style) {
        // A candidate missing from any space stays unranked.
        let (Some(effnet), Some(clap), Some(style)) = (effnet, clap, style) else {
            continue;
        };
        let norm = normalize(candidate.score, low, high);
        let content = content_score(effnet.similarity, clap.similarity, style.similarity);
        upsert.execute(params![
            candidate.key,
            candidate.score,
            norm,
            effnet.similarity,
            clap.similarity,
            style.similarity,
            content,
            combined_score(norm, content),
            effnet.neighbor,
            clap.neighbor,
            style.neighbor,
            candidate.fingerprint,
            now,
        ])?;
        ranked += 1;
    }
    tx.execute(
        "INSERT INTO kv_state(key, value, updated_at) VALUES(?, ?, ?)
         ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        [STATE_KEY, &state, now],
    )?;
    Ok(Summary { ranked, duplicates })
}

/// The best `limit` candidates as tab-separated lines under a header.
pub fn ranked_table(path: &Path, limit: u32) -> Result<String> {
    let conn = open(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut query = conn.prepare(
        "SELECT cr.artist, cr.title, rr.combined_score, rr.provenance_score, rr.content_score,
                ers.artist, ers.title, s.style
         FROM candidate_rerank rr
         JOIN candidate_recordings cr ON cr.candidate_key = rr.candidate_key
         LEFT JOIN recording_stats ers ON ers.recording_key = rr.effnet_neighbor_key
         LEFT JOIN recording_styles s ON s.recording_key = cr.candidate_key AND s.rank = 1
         WHERE cr.status = 'embedded'
         ORDER BY rr.combined_score DESC, rr.content_score DESC, rr.provenance_score DESC
         LIMIT ?",
    )?;
    let mut out = String::from(
        "artist\ttitle\tcombined\tprovenance\tcontent\teffnet_neighbor_artist\teffnet_neighbor_title\ttop_style\n",
    );
    let mut rows = query.query([limit])?;
    while let Some(row) = rows.next()? {
        // Keeps one record per line and one field per column.
        let text = |at| -> rusqlite::Result<String> {
            let value: Option<String> = row.get(at)?;
            Ok(value.unwrap_or_default().replace(['\t', '\n', '\r'], " "))
        };
        let real = |at| row.get::<_, f64>(at);
        out += &format!(
            "{}\t{}\t{:.3}\t{:.1}\t{:.3}\t{}\t{}\t{}\n",
            text(0)?,
            text(1)?,
            real(2)?,
            real(3)?,
            real(4)?,
            text(5)?,
            text(6)?,
            text(7)?
        );
    }
    Ok(out)
}
