//! OpenAI transcription response formatting (`json`, `text`, `verbose_json`, `srt`, `vtt`)
//! from real CTC frame emissions.

use serde::Serialize;

use crate::tokenizer::{ChunkTranscript, SegmentStamp, WordStamp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl ResponseFormat {
    pub fn parse(s: Option<&str>) -> Result<Self, String> {
        match s.unwrap_or("json") {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            other => Err(format!("unsupported response_format '{other}' (expected json, text, verbose_json, srt, vtt)")),
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Json | Self::VerboseJson => "application/json",
            Self::Text | Self::Srt => "text/plain; charset=utf-8",
            Self::Vtt => "text/vtt; charset=utf-8",
        }
    }
}

#[derive(Serialize)]
struct VerboseWord<'a> {
    word: &'a str,
    start: f64,
    end: f64,
}

#[derive(Serialize)]
struct VerboseSegment<'a> {
    id: usize,
    seek: usize,
    start: f64,
    end: f64,
    text: &'a str,
    tokens: &'a [u32],
}

#[derive(Serialize)]
struct VerboseResponse<'a> {
    task: &'static str,
    language: &'a str,
    duration: f64,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<VerboseWord<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<VerboseSegment<'a>>>,
}

pub struct MergedTranscript {
    pub text: String,
    pub words: Vec<WordStamp>,
    pub segments: Vec<SegmentStamp>,
}

pub fn merge_chunks(chunks: Vec<ChunkTranscript>) -> MergedTranscript {
    let mut text_parts = Vec::with_capacity(chunks.len());
    let mut words = Vec::new();
    let mut segments = Vec::new();
    let mut next_seg_id = 0usize;
    for ch in chunks {
        let t = ch.text.trim();
        if !t.is_empty() {
            text_parts.push(t.to_string());
        }
        words.extend(ch.words);
        for mut seg in ch.segments {
            seg.id = next_seg_id;
            next_seg_id += 1;
            segments.push(seg);
        }
    }
    MergedTranscript {
        text: text_parts.join(" "),
        words,
        segments,
    }
}

fn fmt_ts(sec: f64, sep: char) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
}

pub fn format_response(
    merged: &MergedTranscript,
    format: ResponseFormat,
    language: &str,
    duration_s: f64,
    include_words: bool,
    include_segments: bool,
) -> String {
    match format {
        ResponseFormat::Text => merged.text.clone(),
        ResponseFormat::Json => serde_json::json!({ "text": merged.text }).to_string(),
        ResponseFormat::VerboseJson => {
            let words = if include_words {
                Some(
                    merged
                        .words
                        .iter()
                        .map(|w| VerboseWord {
                            word: &w.word,
                            start: w.start,
                            end: w.end,
                        })
                        .collect(),
                )
            } else {
                None
            };
            let segments = if include_segments {
                Some(
                    merged
                        .segments
                        .iter()
                        .map(|s| VerboseSegment {
                            id: s.id,
                            seek: (s.start * 100.0).round() as usize,
                            start: s.start,
                            end: s.end,
                            text: &s.text,
                            tokens: &s.tokens,
                        })
                        .collect(),
                )
            } else {
                None
            };
            serde_json::to_string(&VerboseResponse {
                task: "transcribe",
                language,
                duration: (duration_s * 1000.0).round() / 1000.0,
                text: &merged.text,
                words,
                segments,
            })
            .unwrap_or_else(|_| serde_json::json!({ "text": merged.text }).to_string())
        }
        ResponseFormat::Srt => {
            let mut out = String::new();
            for (idx, seg) in merged.segments.iter().enumerate() {
                use std::fmt::Write as _;
                let _ = writeln!(
                    out,
                    "{}\n{} --> {}\n{}\n",
                    idx + 1,
                    fmt_ts(seg.start, ','),
                    fmt_ts(seg.end.max(seg.start + 0.08), ','),
                    seg.text
                );
            }
            out
        }
        ResponseFormat::Vtt => {
            let mut out = String::from("WEBVTT\n\n");
            for seg in &merged.segments {
                use std::fmt::Write as _;
                let _ = writeln!(
                    out,
                    "{} --> {}\n{}\n",
                    fmt_ts(seg.start, '.'),
                    fmt_ts(seg.end.max(seg.start + 0.08), '.'),
                    seg.text
                );
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{SegmentStamp, WordStamp};

    #[test]
    fn format_response_variants() {
        assert_eq!(ResponseFormat::parse(None).unwrap(), ResponseFormat::Json);
        assert_eq!(ResponseFormat::parse(Some("srt")).unwrap(), ResponseFormat::Srt);
        assert_eq!(ResponseFormat::parse(Some("vtt")).unwrap(), ResponseFormat::Vtt);
        assert!(ResponseFormat::parse(Some("xml")).is_err());

        let m = MergedTranscript {
            text: "Hello world.".to_string(),
            words: vec![
                WordStamp { word: "Hello".into(), start: 0.08, end: 0.32 },
                WordStamp { word: "world.".into(), start: 0.40, end: 0.80 },
            ],
            segments: vec![
                SegmentStamp { id: 0, start: 0.08, end: 0.80, text: "Hello world.".into(), tokens: vec![1, 2] },
            ],
        };
        let vj: serde_json::Value = serde_json::from_str(&format_response(&m, ResponseFormat::VerboseJson, "en", 1.2, true, true)).unwrap();
        assert_eq!(vj["text"], "Hello world.");
        assert_eq!(vj["words"][0]["start"], 0.08);
        assert_eq!(vj["segments"][0]["end"], 0.8);
        let srt = format_response(&m, ResponseFormat::Srt, "en", 1.2, false, true);
        assert!(srt.contains("00:00:00,080 --> 00:00:00,800"));
        let vtt = format_response(&m, ResponseFormat::Vtt, "en", 1.2, false, true);
        assert!(vtt.starts_with("WEBVTT"));
    }
}
