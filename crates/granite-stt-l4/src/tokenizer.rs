//! Pure-Rust CTC BPE decoder & frame-exact timestamp builder for `GraniteSpeech5ForCTC`.
//!
//! Reads HuggingFace `tokenizer.json` directly with zero C dependencies (`no onig`).

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use crate::config::{OUTPUT_FRAME_MS, PAD_TOKEN_ID, VOCAB_SIZE};

#[derive(Deserialize)]
struct AddedToken {
    id: usize,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct TokenizerModel {
    vocab: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    model: TokenizerModel,
}

#[derive(Debug, Clone)]
pub struct WordStamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone)]
pub struct SegmentStamp {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ChunkTranscript {
    pub text: String,
    pub words: Vec<WordStamp>,
    pub segments: Vec<SegmentStamp>,
}

enum Piece {
    Text(String),
    Byte(u8),
}

pub struct CtcDecoder {
    pieces: Vec<Piece>,
    is_special: Vec<bool>,
}

fn parse_byte_token(s: &str) -> Option<u8> {
    if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
        u8::from_str_radix(&s[3..5], 16).ok()
    } else {
        None
    }
}

impl CtcDecoder {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let tj: TokenizerJson = serde_json::from_str(&raw)?;
        let n = tj
            .model
            .vocab
            .values()
            .copied()
            .max()
            .map(|m| m + 1)
            .unwrap_or(0)
            .max(VOCAB_SIZE);
        if n < VOCAB_SIZE {
            bail!("unexpected vocab size {n} < {VOCAB_SIZE}");
        }
        let mut raw_pieces = vec![String::new(); n];
        for (tok, id) in tj.model.vocab {
            if id < n {
                raw_pieces[id] = tok;
            }
        }
        let mut is_special = vec![false; n];
        for at in tj.added_tokens {
            if at.id < n {
                raw_pieces[at.id] = at.content;
                is_special[at.id] = at.special;
            }
        }
        let pieces = raw_pieces
            .into_iter()
            .map(|s| match parse_byte_token(&s) {
                Some(b) => Piece::Byte(b),
                None => Piece::Text(s.replace('▁', " ")),
            })
            .collect();
        Ok(Self { pieces, is_special })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Collapse CTC frame IDs into deduplicated non-blank, non-special emissions with frame spans.
    pub fn collapse_frames(&self, frame_ids: &[u32]) -> Vec<(u32, usize, usize)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < frame_ids.len() {
            let id = frame_ids[i];
            let mut j = i + 1;
            while j < frame_ids.len() && frame_ids[j] == id {
                j += 1;
            }
            let idx = id as usize;
            if id != PAD_TOKEN_ID && idx < self.pieces.len() && !self.is_special[idx] {
                out.push((id, i, j));
            }
            i = j;
        }
        out
    }

    /// Decode a single chunk's frame IDs using exact 80 ms/frame timestamps offset by `chunk_start_s`.
    pub fn decode_chunk(
        &self,
        frame_ids: &[u32],
        chunk_start_s: f64,
        segment_id_base: usize,
    ) -> ChunkTranscript {
        let emissions = self.collapse_frames(frame_ids);
        if emissions.is_empty() {
            return ChunkTranscript {
                text: String::new(),
                words: Vec::new(),
                segments: Vec::new(),
            };
        }

        let frame_s = OUTPUT_FRAME_MS / 1000.0;
        let mut all_bytes = Vec::with_capacity(emissions.len() * 4);
        let mut tok_spans: Vec<(usize, usize, u32, f64, f64)> = Vec::with_capacity(emissions.len());

        for &(id, f0, f1) in &emissions {
            let b0 = all_bytes.len();
            match &self.pieces[id as usize] {
                Piece::Text(s) => all_bytes.extend_from_slice(s.as_bytes()),
                Piece::Byte(b) => all_bytes.push(*b),
            }
            let b1 = all_bytes.len();
            let t0 = chunk_start_s + (f0 as f64) * frame_s;
            let t1 = chunk_start_s + (f1 as f64) * frame_s;
            tok_spans.push((b0, b1, id, t0, t1));
        }

        let full_raw = String::from_utf8_lossy(&all_bytes).into_owned();
        let text = full_raw.trim().to_string();
        if text.is_empty() {
            return ChunkTranscript {
                text,
                words: Vec::new(),
                segments: Vec::new(),
            };
        }

        // All tok_spans offsets (b0, b1) index into `all_bytes`. Since ASCII 0x20 (' ')
        // never occurs inside multi-byte UTF-8 sequences, scanning `all_bytes` directly is
        // 100% panic-free even on partial/invalid UTF-8 byte BPE sequences.
        let trimmed_lead = all_bytes.iter().take_while(|&&b| b == b' ').count();
        let mut words = Vec::new();
        let mut cur_word_start: Option<usize> = None;
        let mut idx = trimmed_lead;
        while idx <= all_bytes.len() {
            let is_space = idx == all_bytes.len() || all_bytes[idx] == b' ';
            if is_space {
                if let Some(ws) = cur_word_start.take() {
                    let we = idx;
                    let w_str = String::from_utf8_lossy(&all_bytes[ws..we]).into_owned();
                    let (mut t_min, mut t_max) = (f64::INFINITY, 0.0_f64);
                    for &(b0, b1, _tid, s, e) in &tok_spans {
                        if b1 > ws && b0 < we {
                            t_min = t_min.min(s);
                            t_max = t_max.max(e);
                        }
                    }
                    if t_min.is_finite() {
                        words.push(WordStamp {
                            word: w_str,
                            start: (t_min * 1000.0).round() / 1000.0,
                            end: (t_max * 1000.0).round() / 1000.0,
                        });
                    }
                }
            } else if cur_word_start.is_none() {
                cur_word_start = Some(idx);
            }
            idx += 1;
        }

        let mut segments = Vec::new();
        let mut seg_start_tok = 0usize;
        let mut seg_id = segment_id_base;
        for ti in 0..tok_spans.len() {
            let (b0, b1, _, _, _) = tok_spans[ti];
            let frag_bytes = &all_bytes[b0.min(all_bytes.len())..b1.min(all_bytes.len())];
            let frag = String::from_utf8_lossy(frag_bytes);
            let ends_sentence =
                frag.ends_with('.') || frag.ends_with('?') || frag.ends_with('!') || frag.ends_with('。');
            let is_last = ti + 1 == tok_spans.len();
            if (ends_sentence && (ti - seg_start_tok) >= 4) || is_last {
                let sb0 = tok_spans[seg_start_tok].0.max(trimmed_lead).min(all_bytes.len());
                let sb1 = tok_spans[ti].1.min(all_bytes.len());
                if sb1 > sb0 {
                    let seg_text = String::from_utf8_lossy(&all_bytes[sb0..sb1]).trim().to_string();
                    if !seg_text.is_empty() {
                        let s0 = tok_spans[seg_start_tok].3;
                        let s1 = tok_spans[ti].4;
                        let toks: Vec<u32> = tok_spans[seg_start_tok..=ti].iter().map(|x| x.2).collect();
                        segments.push(SegmentStamp {
                            id: seg_id,
                            start: (s0 * 1000.0).round() / 1000.0,
                            end: (s1 * 1000.0).round() / 1000.0,
                            text: seg_text,
                            tokens: toks,
                        });
                        seg_id += 1;
                    }
                }
                seg_start_tok = ti + 1;
            }
        }

        ChunkTranscript { text, words, segments }
    }
}
