use std::{net::SocketAddr, path::PathBuf, thread};

use anyhow::{Result, ensure};
use clap::Parser;

#[derive(Parser)]
#[command(about)]
pub struct Config {
    /// HTTP listen address.
    #[arg(long, env, default_value = "127.0.0.1:8080")]
    pub bind_addr: SocketAddr,

    /// Optional bearer token for /v1. Prefer the API_KEY environment variable.
    #[arg(long, env, hide_env_values = true)]
    pub api_key: Option<String>,

    /// Maximum upload size in MiB, excluding multipart overhead.
    #[arg(long, env, default_value_t = 25, value_parser = clap::value_parser!(u16).range(1..=4095))]
    pub max_upload_mb: u16,

    /// Limit decoded audio independently of the compressed file size.
    #[arg(long, env, default_value_t = 1800, value_parser = clap::value_parser!(u32).range(1..=86400))]
    pub max_audio_seconds: u32,

    /// Maximum simultaneous uploads and transcriptions.
    #[arg(long, env, default_value_t = 2, value_parser = clap::value_parser!(u16).range(1..))]
    pub max_concurrent_requests: u16,

    #[command(flatten)]
    pub inference: InferenceConfig,
}

#[derive(clap::Args)]
pub struct InferenceConfig {
    /// Directory containing uncompressed TinyASR, Silero VAD, TinyLID and TinyPar files.
    #[arg(long, env = "TINYASR_MODEL_DIR", default_value = "models")]
    pub model_dir: PathBuf,

    /// Default language when a request omits language. "auto" enables TinyLID.
    #[arg(long, env = "TINYASR_LANGUAGE", default_value = "auto")]
    pub language: String,

    /// Split automatic requests at pauses and detect a language per segment.
    #[arg(long, env = "TINYASR_SEGMENTED", default_value_t = false, action = clap::ArgAction::Set)]
    pub segmented: bool,

    /// Restrict automatic detection to these installed base codes, e.g. en,ru.
    #[arg(long, env = "TINYASR_ALLOWED_LANGUAGES", value_delimiter = ',')]
    pub allowed_languages: Vec<String>,

    /// Full-context beam width. Set to 1 for greedy decoding.
    #[arg(long, env = "TINYASR_BEAM", default_value_t = tinyasr::DEFAULT_BEAM as u16, value_parser = clap::value_parser!(u16).range(1..=64))]
    pub beam: u16,

    /// Threads per model, including the caller.
    #[arg(long, env = "TINYASR_THREADS", default_value_t = default_threads(), value_parser = clap::value_parser!(u16).range(1..=256))]
    pub threads: u16,

    /// Insert paragraph breaks in long transcripts with TinyPar.
    #[arg(long, env = "TINYASR_PARAGRAPHS", default_value_t = true, action = clap::ArgAction::Set)]
    pub paragraphs: bool,

    /// Bias score for vocabulary extracted from the prompt.
    #[arg(long, env = "TINYASR_CONTEXT_SCORE", default_value_t = tinyasr::DEFAULT_CONTEXT_SCORE)]
    pub context_score: f32,

    /// Comma-separated vocabulary hints used when the client supplies no prompt.
    #[arg(long, env = "TINYASR_HOTWORDS", value_delimiter = ',')]
    pub hotwords: Vec<String>,

    /// Number of recently used ASR packs to keep in memory.
    #[arg(long, env = "TINYASR_CACHE_SIZE", default_value_t = 2, value_parser = clap::value_parser!(u16).range(1..))]
    pub cache_size: u16,
}

fn default_threads() -> u16 {
    thread::available_parallelism().map_or(1, |n| n.get().min(4) as u16)
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if let Some(key) = &self.api_key {
            ensure!(
                !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_graphic()),
                "API_KEY must be a non-empty token without spaces"
            );
        }
        ensure!(
            self.inference.context_score.is_finite() && self.inference.context_score > 0.0,
            "TINYASR_CONTEXT_SCORE must be finite and positive"
        );
        Ok(())
    }

    pub fn max_upload_bytes(&self) -> usize {
        usize::from(self.max_upload_mb) * 1024 * 1024
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disallow_empty_keys_and_invalid_scores() {
        let config = Config::parse_from(["test", "--api-key", ""]);
        assert!(config.validate().is_err());
        let config = Config::parse_from(["test", "--context-score", "NaN"]);
        assert!(config.validate().is_err());
    }

    #[test]
    fn reject_zero_limits() {
        for flag in [
            "--beam",
            "--threads",
            "--cache-size",
            "--max-upload-mb",
            "--max-audio-seconds",
            "--max-concurrent-requests",
        ] {
            assert!(
                Config::try_parse_from(["test", flag, "0"]).is_err(),
                "{flag}"
            );
        }
    }
}
