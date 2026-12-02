//! Compute backend trait for `granite-stt-l4`.

use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    Fp8W8A8,
    Fp8QAttn,
    Fp8W4A8Ffn,
}

pub struct ChunkFeatures {
    /// Row-major `[n_frames, 320]` float32 stacked log-mel + delta features.
    pub features: Vec<f32>,
    /// Number of valid 20 ms encoder input frames (`<= 1500` for <= 30 s chunks).
    pub n_frames: usize,
}

pub trait AsrBackend: Send {
    fn precision(&self) -> PrecisionMode;
    fn weights_vram_bytes(&self) -> usize;
    fn check_healthy(&self) -> Result<()>;

    /// Run encoder + self-conditioned CTC + greedy argmax on a batch of chunks.
    /// Returns one `Vec<u32>` of raw 80 ms frame token IDs per input chunk (`len == n_frames / 4`).
    fn transcribe_chunks(&mut self, chunks: &[ChunkFeatures]) -> Result<Vec<Vec<u32>>>;
}
