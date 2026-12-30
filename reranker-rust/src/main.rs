//! `acetate-rerank`: score outside-library candidates against the library.

mod score;
mod store;

use std::io::Write;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};

/// Rerank acetate's embedded recommendation candidates
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Database {
    /// acetate SQLite database
    #[arg(
        long,
        value_name = "FILE",
        env = "ACETATE_DB",
        default_value = "data/acetate.db"
    )]
    db: PathBuf,
}

#[derive(Subcommand)]
enum Command {
    /// Rescore changed candidates and exclude exact-ISRC duplicates
    Run {
        #[command(flatten)]
        database: Database,
        /// Library neighbors averaged per embedding space
        #[arg(long, value_name = "N", default_value_t = 10)]
        top_k: usize,
        /// Force a complete rebuild
        #[arg(long)]
        full: bool,
    },
    /// Print the best candidates as tab-separated values
    Ranked {
        #[command(flatten)]
        database: Database,
        /// How many candidates to print
        #[arg(long, value_name = "N", default_value_t = 25)]
        limit: u32,
    },
}

fn main() -> Result<()> {
    let output = match Cli::parse().command {
        Command::Run {
            database,
            top_k,
            full,
        } => {
            let done = store::rerank(&database.db, top_k, full)?;
            format!("ranked {}, duplicates {}\n", done.ranked, done.duplicates)
        }
        Command::Ranked { database, limit } => store::ranked_table(&database.db, limit)?,
    };
    std::io::stdout().write_all(output.as_bytes())?;
    Ok(())
}
