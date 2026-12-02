/// Entrypoint for `granite-stt-l4`.

mod audio;
mod backend;
mod config;
mod ctc;
mod engine;
mod gpu;
mod kernels;
mod mel;
mod model;
mod server;
mod tokenizer;
mod vad;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Instant;

use crate::backend::{AsrBackend, ChunkFeatures};
use crate::config::SAMPLE_RATE;
use crate::engine::Sm89OxideEngine;
use crate::mel::MelExtractor;
use crate::tokenizer::CtcDecoder;
use crate::vad::SileroVad;

#[derive(Deserialize)]
struct ManifestRow {
    id: String,
    regime: String,
    wav_path: String,
}

#[derive(Serialize)]
struct PredClip {
    id: String,
    text: String,
    latency_ms: f64,
    error: Option<String>,
}

fn transcribe_one(
    eng: &mut Sm89OxideEngine,
    vad: &SileroVad,
    mel: &MelExtractor,
    dec: &CtcDecoder,
    bytes: &[u8],
    hint: Option<&str>,
    use_vad: bool,
    profile: bool,
) -> Result<(String, ctc::MergedTranscript, f64)> {
    let t_dec0 = Instant::now();
    let samples = audio::decode_to_16k_mono(bytes, hint, 7200)?;
    let dec_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
    let dur_s = samples.len() as f64 / SAMPLE_RATE as f64;
    let t_vad0 = Instant::now();
    let segs = if use_vad {
        vad.detect_speech_segments(&samples, 30.0)
    } else if samples.is_empty() {
        Vec::new()
    } else {
        let max_s = 30 * SAMPLE_RATE;
        (0..samples.len())
            .step_by(max_s)
            .map(|s| vad::VadSegment {
                start_sample: s,
                end_sample: (s + max_s).min(samples.len()),
            })
            .collect()
    };
    let vad_ms = t_vad0.elapsed().as_secs_f64() * 1000.0;
    if segs.is_empty() {
        if profile {
            eprintln!("profile dec={dec_ms:.2}ms vad={vad_ms:.2}ms chunks=0");
        }
        return Ok((
            String::new(),
            ctc::MergedTranscript {
                text: String::new(),
                words: Vec::new(),
                segments: Vec::new(),
            },
            dur_s,
        ));
    }

    let t_mel0 = Instant::now();
    let mut chunks = Vec::with_capacity(segs.len());
    let mut start_secs = Vec::with_capacity(segs.len());
    for (feats, n_frames, idx) in mel.extract_segments(&samples, &segs) {
        if n_frames >= 4 {
            chunks.push(ChunkFeatures {
                features: feats,
                n_frames,
            });
            start_secs.push(segs[idx].start_sample as f64 / SAMPLE_RATE as f64);
        }
    }
    let mel_ms = t_mel0.elapsed().as_secs_f64() * 1000.0;
    if chunks.is_empty() {
        return Ok((
            String::new(),
            ctc::MergedTranscript {
                text: String::new(),
                words: Vec::new(),
                segments: Vec::new(),
            },
            dur_s,
        ));
    }

    let t_gpu0 = Instant::now();
    let frame_id_vecs = eng.transcribe_chunks(&chunks)?;
    let gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1000.0;
    let t_ctc0 = Instant::now();
    let mut chunk_tr = Vec::with_capacity(frame_id_vecs.len());
    for (ids, &s0) in frame_id_vecs.iter().zip(&start_secs) {
        chunk_tr.push(dec.decode_chunk(ids, s0, 0));
    }
    let merged = ctc::merge_chunks(chunk_tr);
    let ctc_ms = t_ctc0.elapsed().as_secs_f64() * 1000.0;
    if profile {
        eprintln!("profile chunks={} dec={dec_ms:.2}ms vad={vad_ms:.2}ms mel={mel_ms:.2}ms gpu={gpu_ms:.2}ms ctc={ctc_ms:.2}ms", chunks.len());
    }
    Ok((merged.text.clone(), merged, dur_s))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("verify-cpu") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let wav_path = PathBuf::from(args.get(3).context("missing wav_path")?);
            let t0 = Instant::now();
            let bytes = std::fs::read(&wav_path)?;
            let samples = audio::decode_to_16k_mono(&bytes, wav_path.file_name().and_then(|s| s.to_str()), 3600)?;
            let t_dec = t0.elapsed().as_secs_f64() * 1000.0;

            let vad = SileroVad::load_embedded()?;
            let t1 = Instant::now();
            let probs = vad.frame_probs(&samples);
            let segs = vad.detect_speech_segments(&samples, 30.0);
            let t_vad = t1.elapsed().as_secs_f64() * 1000.0;

            let mel = MelExtractor::new();
            let t2 = Instant::now();
            let (feats, n_frames) = mel.extract(&samples);
            let t_mel = t2.elapsed().as_secs_f64() * 1000.0;

            let dec = CtcDecoder::from_dir(&model_dir)?;
            let out = serde_json::json!({
                "n_samples": samples.len(),
                "decode_ms": t_dec,
                "vad_ms": t_vad,
                "vad_probs": probs,
                "vad_segments": segs.iter().map(|s| [s.start_sample, s.end_sample]).collect::<Vec<_>>(),
                "mel_ms": t_mel,
                "mel_frames": n_frames,
                "features": feats,
                "vocab_size": dec.vocab_size(),
            });
            println!("{}", serde_json::to_string(&out)?);
        }
        Some("verify-vad-batch") => {
            let manifest_path = PathBuf::from(args.get(2).context("missing manifest.jsonl")?);
            let raw = std::fs::read_to_string(&manifest_path)?;
            let vad = SileroVad::load_embedded()?;
            let t_all = Instant::now();
            let mut ns_kept = Vec::new();
            let mut speech_dropped = Vec::new();
            let mut total_clips = 0usize;
            for line in raw.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(line)?;
                let id = v["id"].as_str().unwrap_or("");
                let reg = v["regime"].as_str().unwrap_or("");
                let wp = v["wav_path"].as_str().unwrap_or("");
                let bytes = std::fs::read(wp)?;
                let samples = audio::decode_to_16k_mono(&bytes, Some(wp), 3600)?;
                let segs = vad.detect_speech_segments(&samples, 30.0);
                total_clips += 1;
                if reg == "nonspeech_trap" && !segs.is_empty() {
                    ns_kept.push(id.to_string());
                } else if reg != "nonspeech_trap" && segs.is_empty() {
                    speech_dropped.push(id.to_string());
                }
            }
            println!(
                "clips={} wall_s={:.3} nonspeech_kept={:?} speech_dropped={:?}",
                total_clips,
                t_all.elapsed().as_secs_f64(),
                ns_kept,
                speech_dropped
            );
        }
        Some("decode-tokens") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let ids_json = args.get(3).context("missing json array of frame ids")?;
            let frame_ids: Vec<u32> = serde_json::from_str(ids_json)?;
            let dec = CtcDecoder::from_dir(&model_dir)?;
            let tr = dec.decode_chunk(&frame_ids, 0.0, 0);
            let formatted = ctc::format_response(
                &ctc::merge_chunks(vec![tr]),
                ctc::ResponseFormat::VerboseJson,
                "en",
                frame_ids.len() as f64 * 0.08,
                true,
                true,
            );
            println!("{formatted}");
        }
        Some("transcribe") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let wav_path = PathBuf::from(args.get(3).context("missing wav_path")?);
            let verbose = args.iter().any(|a| a == "--verbose" || a == "-v");
            let no_vad = args.iter().any(|a| a == "--no-vad");
            let mut eng = Sm89OxideEngine::new(&model_dir, verbose)?;
            let vad = SileroVad::load_embedded()?;
            let mel = MelExtractor::new();
            let dec = CtcDecoder::from_dir(&model_dir)?;
            let bytes = std::fs::read(&wav_path)?;
            let t0 = Instant::now();
            let (text, merged, dur_s) = transcribe_one(
                &mut eng,
                &vad,
                &mel,
                &dec,
                &bytes,
                wav_path.file_name().and_then(|s| s.to_str()),
                !no_vad,
                verbose,
            )?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("transcribe elapsed={elapsed_ms:.2}ms audio={dur_s:.2}s rtfx={:.1}x text={text:?}", dur_s * 1000.0 / elapsed_ms);
            println!("{}", ctc::format_response(&merged, ctc::ResponseFormat::VerboseJson, "en", dur_s, true, true));
        }
        Some("eval-manifest") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let manifest_path = PathBuf::from(args.get(3).context("missing manifest.jsonl")?);
            let out_path = PathBuf::from(args.get(4).context("missing out_preds.json")?);
            let verbose = args.iter().any(|a| a == "--verbose" || a == "-v");

            let mut eng = Sm89OxideEngine::new(&model_dir, verbose)?;
            let vad = SileroVad::load_embedded()?;
            let mel = MelExtractor::new();
            let dec = CtcDecoder::from_dir(&model_dir)?;

            let raw = std::fs::read_to_string(&manifest_path)?;
            let rows: Vec<ManifestRow> = raw
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(serde_json::from_str)
                .collect::<Result<_, _>>()?;

            // Warmup on first clip
            if let Some(first) = rows.first() {
                let bytes = std::fs::read(&first.wav_path)?;
                let _ = transcribe_one(&mut eng, &vad, &mel, &dec, &bytes, Some(&first.wav_path), true, false)?;
            }

            let mut clips = Vec::with_capacity(rows.len());
            let mut long_wall_s = None;
            for r in &rows {
                let bytes = std::fs::read(&r.wav_path)?;
                let t0 = Instant::now();
                let (txt, _, dur_s) = transcribe_one(&mut eng, &vad, &mel, &dec, &bytes, Some(&r.wav_path), true, verbose && r.regime == "longform_1h")?;
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if r.regime == "longform_1h" {
                    long_wall_s = Some(dt_ms / 1000.0);
                    eprintln!("longform_1h: wall={:.3}s rtfx={:.1}x", dt_ms / 1000.0, dur_s * 1000.0 / dt_ms);
                }
                clips.push(PredClip {
                    id: r.id.clone(),
                    text: txt,
                    latency_ms: (dt_ms * 100.0).round() / 100.0,
                    error: None,
                });
            }

            let payload = serde_json::json!({
                "model_id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                "backend": "granite-stt-l4 (cuda-oxide sm_89 FP8 W8A8 + CPU Silero VAD)",
                "weights_vram_mib": (eng.weights_vram_bytes() as f64) / (1024.0 * 1024.0),
                "longform_1h_wall_s": long_wall_s,
                "longform_1h_rtfx": long_wall_s.map(|w| (3600.0 / w * 10.0).round() / 10.0),
                "clips": clips,
            });
            std::fs::write(&out_path, serde_json::to_string_pretty(&payload)?)?;
            eprintln!("Wrote {}", out_path.display());
        }
                Some("debug-clip") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let wav_path = PathBuf::from(args.get(3).context("missing wav_path")?);
            let mut eng = Sm89OxideEngine::new(&model_dir, false)?;
            let mel = MelExtractor::new();
            let bytes = std::fs::read(&wav_path)?;
            let samples = audio::decode_to_16k_mono(&bytes, wav_path.file_name().and_then(|s| s.to_str()), 3600)?;
            let (feats, n_frames) = mel.extract(&samples);
            let j = eng.debug_clip(&feats, n_frames)?;
            println!("{}", serde_json::to_string_pretty(&j)?);
        }
                Some("serve") => {
            let mut model_dir = std::env::var("MODEL_DIR").ok().map(PathBuf::from);
            let mut host = std::env::var("HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
            let mut port: u16 = std::env::var("PORT").ok().and_then(|s| s.parse().ok()).unwrap_or(8000);
            let mut model_name = std::env::var("MODEL_NAME")
                .unwrap_or_else(|_| "ibm-granite/granite-speech-5.0-470m-turboctc".to_string());
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--model-dir" => { i += 1; model_dir = args.get(i).map(PathBuf::from); }
                    "--host" => { i += 1; if let Some(v) = args.get(i) { host = v.clone(); } }
                    "--port" => { i += 1; if let Some(v) = args.get(i) { port = v.parse().context("invalid --port")?; } }
                    "--model-name" => { i += 1; if let Some(v) = args.get(i) { model_name = v.clone(); } }
                    other => {
                        if !other.starts_with('-') && model_dir.is_none() {
                            model_dir = Some(PathBuf::from(other));
                        } else {
                            anyhow::bail!("unknown serve flag: {other}");
                        }
                    }
                }
                i += 1;
            }
            let model_dir = model_dir.context("serve requires --model-dir or MODEL_DIR")?;
            let cfg = server::ServerConfig { model_dir, host, port, model_name };
            server::serve_loop(cfg, |dir| {
                let eng = Sm89OxideEngine::new(dir, true)?;
                let hf = eng.health_flag();
                Ok((Box::new(eng) as Box<dyn AsrBackend>, hf))
            })?;
        }
        Some("check-determinism") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let dirty_wav = PathBuf::from(args.get(3).context("missing dirtying wav (e.g. longform_1h.wav)")?);
            let clip_wavs: Vec<PathBuf> = args[4..].iter().map(PathBuf::from).collect();
            anyhow::ensure!(!clip_wavs.is_empty(), "provide at least one clip_wav after dirty_wav");
            let mut eng = Sm89OxideEngine::new(&model_dir, true)?;
            let vad = SileroVad::load_embedded()?;
            let mel = MelExtractor::new();
            let dec = CtcDecoder::from_dir(&model_dir)?;

            let mut pre = Vec::with_capacity(clip_wavs.len());
            for p in &clip_wavs {
                let b = std::fs::read(p)?;
                let (txt, _, _) = transcribe_one(&mut eng, &vad, &mel, &dec, &b, p.file_name().and_then(|s| s.to_str()), true, false)?;
                pre.push(txt);
            }
            let dirty_b = std::fs::read(&dirty_wav)?;
            let (_, _, _) = transcribe_one(&mut eng, &vad, &mel, &dec, &dirty_b, dirty_wav.file_name().and_then(|s| s.to_str()), true, false)?;

            let mut mismatches = 0usize;
            for (p, t0) in clip_wavs.iter().zip(&pre) {
                let b = std::fs::read(p)?;
                let (t1, _, _) = transcribe_one(&mut eng, &vad, &mel, &dec, &b, p.file_name().and_then(|s| s.to_str()), true, false)?;
                let eq = &t1 == t0;
                if !eq {
                    mismatches += 1;
                    eprintln!("MISMATCH {}: pre={t0:?} post={t1:?}", p.display());
                }
            }
            println!("determinism clips={} mismatches={} score={:.4}", clip_wavs.len(), mismatches, (clip_wavs.len() - mismatches) as f64 / clip_wavs.len() as f64);
            anyhow::ensure!(mismatches == 0, "determinism failed with {mismatches} mismatches");
        }
        Some("bench") => {
            let model_dir = PathBuf::from(args.get(2).context("missing model_dir")?);
            let n_frames: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(250);
            let batch: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let iters: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(20);
            let mut eng = Sm89OxideEngine::new(&model_dir, true)?;
            let chunks: Vec<ChunkFeatures> = (0..batch)
                .map(|i| ChunkFeatures {
                    features: vec![0.1_f32 + (i as f32) * 0.01; n_frames * config::IN_FEAT_DIM],
                    n_frames,
                })
                .collect();
            for _ in 0..3 {
                let _ = eng.transcribe_chunks(&chunks)?;
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = eng.transcribe_chunks(&chunks)?;
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let p50 = times[times.len() / 2];
            println!("bench batch={batch} frames={n_frames} min={:.3}ms p50={:.3}ms max={:.3}ms", times[0], p50, times[times.len() - 1]);
            let s_in = if n_frames <= 1536 { [128,256,384,512,768,1024,1536].into_iter().find(|&b| b >= n_frames).unwrap_or(1536) } else { n_frames.div_ceil(128)*128 };
            eng.profile_breakdown(batch, s_in)?;
        }
        _ => {
            anyhow::bail!("usage: granite-stt-l4 <serve|check-determinism|verify-cpu|verify-vad-batch|decode-tokens|transcribe|eval-manifest|bench> ...");
        }
    }
    Ok(())
}
