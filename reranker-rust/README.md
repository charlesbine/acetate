# acetate-rerank

Scores outside-library candidates against the library: 45% provenance and 55% similarity to the
nearest library recordings across EffNet, CLAP and Discogs styles. This is acetate's only
implementation of the ranking. `candidate_embeddings.rerank()` runs it for the scheduler,
`acetate candidates rerank` and `acetate candidates embed`.

```sh
cargo build --release --locked --manifest-path reranker-rust/Cargo.toml
```

acetate uses that build when it exists, then `acetate-rerank` on `PATH`. The Docker image builds
and installs its own copy. Rebuild after changing anything here. SQLite is compiled in, so the
binary needs nothing else installed.

It also runs on its own:

```sh
acetate-rerank run [--full] [--top-k N] [--db FILE]
acetate-rerank ranked [--limit N] [--db FILE]
```

The database is `--db`, then `$ACETATE_DB`, then `data/acetate.db` in the current directory. Each
run is one transaction, so a failure leaves the database unchanged. acetate owns the schema and its
migrations.

`cargo test` covers the arithmetic; `tests/test_reranker.py` checks a built binary against an
independent NumPy calculation.
