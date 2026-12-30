# acetate-rerank

A standalone command-line port of `acetate candidates rerank`, written in
[Blood](https://github.com/anomalyco/blood). It needs no Python and works directly on acetate's
SQLite database.

## Build

Needs Blood 0.0.20 and `libsqlite3` (included with macOS; `libsqlite3-dev` on Debian or Ubuntu).
Blood is pre-alpha, so a later version may need source changes.

```sh
cd reranker
blood test
blood build -o acetate-rerank
```

## Use

```sh
./acetate-rerank run                 # rescore changed candidates
./acetate-rerank run --full          # rescore everything
./acetate-rerank run --top-k 20      # average 20 library neighbors (default 10)
./acetate-rerank ranked --limit 25   # best candidates as tab-separated values
```

Both commands take `--db FILE`, then `$ACETATE_DB`, then `data/acetate.db` in the current
directory. `.env` is not read. `run` makes all its changes in one transaction and exits 1 without
changing anything if it fails. The database must already have the current schema; acetate creates
and migrates it.

## Relationship to the Python version

The scheduler and web app still use `acetate/candidate_embeddings.py`. Both versions write the same
tables, fingerprints and state, so they can be used in turn on one database. A change to the
weights, models, inclusion rule or `RERANK_ALGORITHM_VERSION` must be made in both, and in the [Rust version](../reranker-rust/README.md).

`tests/test_reranker_parity.py` runs them on the same data and compares the results. It is skipped
when the binary has not been built, which includes CI.
