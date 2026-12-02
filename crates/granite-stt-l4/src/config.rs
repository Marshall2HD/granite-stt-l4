//! Model and serving configuration for `ibm-granite/granite-speech-5.0-470m-turboctc`.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 80;
pub const DELTA_WIN_LENGTH: usize = 3;
pub const LOGMEL_FLOOR_DB: f32 = 8.0;
pub const FRAME_STACKING: usize = 2;
pub const IN_FEAT_DIM: usize = N_MELS * 2 * FRAME_STACKING; // 320

pub const HIDDEN: usize = 1024;
pub const INTERMEDIATE: usize = 4096;
pub const NUM_LAYERS: usize = 16;
pub const NUM_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const CONTEXT_SIZE: usize = 128;
pub const MAX_POS_EMB: usize = 512;
pub const REL_POS_TABLE_LEN: usize = 2 * MAX_POS_EMB + 1; // 1025
pub const CONV_EXPANSION: usize = 2;
pub const CONV_INNER: usize = HIDDEN * CONV_EXPANSION; // 2048
pub const CONV_KERNEL: usize = 7;
pub const VOCAB_SIZE: usize = 16_384;
pub const PAD_TOKEN_ID: u32 = 0; // CTC blank = <unk> (id 0)
pub const NORM_EPS: f32 = 1e-5;
pub const OUTPUT_FRAME_MS: f64 = 80.0; // 10 ms mel * 2 stack * 2 sub0 * 2 sub1 = 80 ms

pub const FP8_MAX: f32 = 448.0;
pub const SUPPORTED_LANGUAGES: [&str; 7] = ["en", "fr", "de", "es", "pt", "it", "ja"];

#[derive(Debug, Deserialize, Clone)]
pub struct EncoderJsonConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_mel_bins: usize,
    pub context_size: usize,
    pub max_position_embeddings: usize,
    pub conv_expansion_factor: usize,
    pub conv_kernel_size: usize,
    pub subsample_layers: Vec<usize>,
    pub vocab_size: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ModelJsonConfig {
    pub architectures: Vec<String>,
    pub pad_token_id: u32,
    pub vocab_size: usize,
    pub encoder_config: EncoderJsonConfig,
}

impl ModelJsonConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)?;
        if cfg.encoder_config.hidden_size != HIDDEN
            || cfg.encoder_config.intermediate_size != INTERMEDIATE
            || cfg.encoder_config.num_hidden_layers != NUM_LAYERS
            || cfg.encoder_config.num_attention_heads != NUM_HEADS
            || cfg.encoder_config.head_dim != HEAD_DIM
            || cfg.encoder_config.context_size != CONTEXT_SIZE
            || cfg.encoder_config.conv_kernel_size != CONV_KERNEL
            || cfg.encoder_config.subsample_layers != [0, 1]
            || cfg.vocab_size != VOCAB_SIZE
        {
            bail!("unsupported GraniteSpeech5ForCTC config dimensions: {:?}", cfg.encoder_config);
        }
        Ok(cfg)
    }
}
