//! Pure-Rust audio decoding and resampling to 16 kHz mono float32.
//!
//! - Fast-path for uncompressed `RIFF/WAVE` 16 kHz mono PCM16 LE (zero overhead).
//! - Full container + codec support via `symphonia 0.6` + `symphonia-opus` (WAV, M4A/AAC/ALAC, MP3, FLAC, CAF, Ogg/Vorbis/Opus, WebM/MKV).
//! - High-quality `rubato 5.1` FFT resampler when input sample rate != 16 kHz.
//! - Rejects empty, non-finite, or oversized (> max_seconds) inputs as explicit `400` client errors.

use anyhow::{Context, Result, bail};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use std::io::Cursor;
use std::sync::OnceLock;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::formats::probe::{Hint, Probe};
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

use crate::config::SAMPLE_RATE;

#[derive(Debug)]
pub struct AudioInputError(pub String);

impl std::fmt::Display for AudioInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for AudioInputError {}

fn codec_registry() -> &'static CodecRegistry {
    static REG: OnceLock<CodecRegistry> = OnceLock::new();
    REG.get_or_init(|| {
        let mut reg = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut reg);
        reg.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
        reg
    })
}

fn format_probe() -> &'static Probe {
    static PROBE: OnceLock<Probe> = OnceLock::new();
    PROBE.get_or_init(|| {
        let mut probe = Probe::default();
        symphonia::default::register_enabled_formats(&mut probe);
        probe
    })
}

/// Fast-path check for uncompressed `RIFF/WAVE` `16 kHz` mono `PCM s16le`.
fn try_fast_wav_pcm16_16k(bytes: &[u8]) -> Option<Result<Vec<f32>>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut fmt_ok = false;
    let mut is_pcm16_16k_mono = false;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return None; // malformed or streaming 0xFFFFFFFF RIFF; fall back to symphonia
        }
        if id == b"fmt " {
            if size < 16 {
                return Some(Err(AudioInputError("invalid WAV fmt chunk".into()).into()));
            }
            let fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            let ch = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            let sr = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            let align = u16::from_le_bytes([bytes[pos + 12], bytes[pos + 13]]);
            let bps = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            fmt_ok = true;
            is_pcm16_16k_mono = fmt == 1 && ch == 1 && sr == SAMPLE_RATE as u32 && align == 2 && bps == 16;
            if !is_pcm16_16k_mono {
                return None; // let symphonia handle 24-bit, float32, stereo, 44.1/48kHz, extensible, etc.
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..pos + size]);
            if fmt_ok {
                break;
            }
        }
        pos += size + (size & 1);
    }

    if !is_pcm16_16k_mono {
        return None;
    }
    let data = match data_slice {
        Some(d) => d,
        None => return Some(Err(AudioInputError("WAV file contains no data chunk".into()).into())),
    };
    if data.len() < 2 {
        return Some(Err(AudioInputError("audio stream is empty (0 samples)".into()).into()));
    }
    let n = data.len() / 2;
    let mut out = Vec::with_capacity(n);
    const SCALE: f32 = 1.0 / 32768.0;
    for b in data.chunks_exact(2) {
        let s = i16::from_le_bytes([b[0], b[1]]) as f32;
        out.push(s * SCALE);
    }
    Some(Ok(out))
}

/// Decode any supported audio container/codec into `16 kHz` mono `f32`.
/// Returns `AudioInputError` (mapped to HTTP `400`) on empty, unsupported, or corrupt audio.
pub fn decode_to_16k_mono(bytes: &[u8], filename_hint: Option<&str>, max_seconds: usize) -> Result<Vec<f32>> {
    if bytes.is_empty() {
        bail!(AudioInputError("empty audio payload".into()));
    }
    if let Some(res) = try_fast_wav_pcm16_16k(bytes) {
        let samples = res?;
        validate_samples(&samples, max_seconds)?;
        return Ok(samples);
    }

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(name) = filename_hint {
        if let Some(ext) = std::path::Path::new(name).extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
    }

    let mut format = format_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| AudioInputError(format!("unsupported or corrupt audio container: {e}")))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| AudioInputError("no audio track found in media file".into()))?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|c| c.audio())
        .ok_or_else(|| AudioInputError("missing audio codec parameters".into()))?
        .clone();

    let src_rate = audio_params
        .sample_rate
        .ok_or_else(|| AudioInputError("audio stream has unknown sample rate".into()))? as usize;
    if src_rate == 0 {
        bail!(AudioInputError("audio stream has 0 Hz sample rate".into()));
    }

    let mut decoder = codec_registry()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|e| AudioInputError(format!("unsupported audio codec: {e}")))?;

    let max_src_frames = max_seconds.saturating_mul(src_rate).saturating_add(src_rate);
    let mut mono = Vec::<f32>::new();
    let mut scratch_interleaved = Vec::<f32>::new();

    loop {
        let pkt = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(symphonia::core::errors::Error::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => {
                if mono.is_empty() {
                    bail!(AudioInputError(format!("corrupt audio stream: {e}")));
                }
                break;
            }
        };
        if pkt.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&pkt) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => {
                if mono.is_empty() {
                    bail!(AudioInputError(format!("audio decode failed: {e}")));
                }
                break;
            }
        };
        let frames = decoded.frames();
        let channels = decoded.num_planes();
        if frames == 0 || channels == 0 {
            continue;
        }
        scratch_interleaved.clear();
        decoded.copy_to_vec_interleaved(&mut scratch_interleaved);
        if channels == 1 {
            mono.extend_from_slice(&scratch_interleaved[..frames]);
        } else {
            let inv_ch = 1.0 / (channels as f32);
            for frame in scratch_interleaved.chunks_exact(channels).take(frames) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv_ch);
            }
        }
        if mono.len() > max_src_frames {
            bail!(AudioInputError(format!(
                "audio duration exceeds maximum supported {max_seconds} s"
            )));
        }
    }

    if mono.is_empty() {
        bail!(AudioInputError("audio stream decoded 0 samples".into()));
    }

    let out = if src_rate == SAMPLE_RATE {
        mono
    } else {
        resample_mono(&mono, src_rate, SAMPLE_RATE).context("resampling audio to 16 kHz")?
    };

    validate_samples(&out, max_seconds)?;
    Ok(out)
}

fn resample_mono(input: &[f32], src_rate: usize, dst_rate: usize) -> Result<Vec<f32>> {
    let chunk_size = 1024.min(input.len().max(64));
    let mut resampler = Fft::<f32>::new(src_rate, dst_rate, chunk_size, 1, FixedSync::Input)?;
    let adapter = InterleavedSlice::new(input, 1, input.len())?;
    let out_buf = resampler.process_all(&adapter, input.len(), None)?;
    Ok(out_buf.take_data())
}

fn validate_samples(samples: &[f32], max_seconds: usize) -> Result<()> {
    if samples.is_empty() {
        bail!(AudioInputError("audio contains 0 samples".into()));
    }
    if samples.len() > max_seconds.saturating_mul(SAMPLE_RATE) {
        bail!(AudioInputError(format!(
            "audio duration {:.1}s exceeds maximum {max_seconds}s",
            samples.len() as f64 / SAMPLE_RATE as f64
        )));
    }
    if samples.iter().any(|x| !x.is_finite()) {
        bail!(AudioInputError("audio contains non-finite (NaN/Inf) samples".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(sr: u32, ch: u16, pcm_samples: &[i16]) -> Vec<u8> {
        let data_bytes = (pcm_samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        let byte_rate = sr * ch as u32 * 2;
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&(ch * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in pcm_samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn empty_and_corrupt_audio_return_input_error() {
        let err0 = decode_to_16k_mono(&[], Some("empty.wav"), 60).unwrap_err();
        assert!(err0.downcast_ref::<AudioInputError>().is_some());
        let empty_wav = make_wav(16_000, 1, &[]);
        let err1 = decode_to_16k_mono(&empty_wav, Some("empty.wav"), 60).unwrap_err();
        assert!(err1.downcast_ref::<AudioInputError>().is_some());
        let err2 = decode_to_16k_mono(b"not valid audio data at all", Some("bad.mp3"), 60).unwrap_err();
        assert!(err2.downcast_ref::<AudioInputError>().is_some());
    }

    #[test]
    fn wav_16k_fastpath_and_48k_stereo_resample() {
        let s16: Vec<i16> = (0..1600).map(|i| ((i as f32 * 0.05).sin() * 10000.0) as i16).collect();
        let w16 = make_wav(16_000, 1, &s16);
        let d16 = decode_to_16k_mono(&w16, Some("clip.wav"), 60).unwrap();
        assert_eq!(d16.len(), 1600);

        let mut s48 = Vec::with_capacity(4800 * 2);
        for i in 0..4800 {
            let v = ((i as f32 * 0.02).sin() * 8000.0) as i16;
            s48.push(v);
            s48.push(v);
        }
        let w48 = make_wav(48_000, 2, &s48);
        let d48 = decode_to_16k_mono(&w48, Some("clip48.wav"), 60).unwrap();
        assert!((d48.len() as isize - 1600).abs() <= 16, "got len={}", d48.len());
    }
}
