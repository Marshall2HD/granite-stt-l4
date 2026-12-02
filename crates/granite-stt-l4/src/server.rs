//! Non-blocking dual-priority concurrent `axum` + `tokio` HTTP server for `granite-stt-l4`.
//!
//! Design guarantees:
//! - `/health`, `/version`, `/metrics`, `/v1/models` respond on the async runtime without ever blocking on GPU queues.
//! - `/health` inspects `engine.health_flag()` (`200 OK` when healthy, `503` if the GPU worker faulted).
//! - Pre-queue `400` validation: audio decode, resampling, Silero VAD, and mel extraction run on bounded `spawn_blocking`
//!   worker pools; empty/corrupt audio returns `400 Bad Request` before queuing GPU work.
//! - VAD silence gate: zero speech segments returns empty formatted transcript immediately (`0` GPU passes).
//! - Dual-priority chunk-interleaved GPU scheduler (`hi` <= 2 chunks vs `lo` > 2 chunks) with `QUEUE_CAP = 256` -> `503`,
//!   `reply.is_closed()` cancellation before every GPU batch (including mid-1h abort), per-caller error isolation,
//!   and graceful `SIGINT`/`SIGTERM` drain.

use anyhow::Result;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{Semaphore, oneshot};

use crate::audio::{self, AudioInputError};
use crate::backend::{AsrBackend, ChunkFeatures};
use crate::config::{SAMPLE_RATE, SUPPORTED_LANGUAGES};
use crate::ctc::{self, ResponseFormat};
use crate::mel::MelExtractor;
use crate::tokenizer::CtcDecoder;
use crate::vad::{SileroVad, VadSegment};

const QUEUE_CAP: usize = 256;
const MAX_HI_CHUNKS_PER_JOB: usize = 2;
const MAX_COALESCE_CHUNKS: usize = 8;
const MAX_HI_STREAK: usize = 8;
const MAX_BODY_BYTES: usize = 512 << 20; // 512 MiB
const LARGE_UPLOAD_THRESHOLD: usize = 16 << 20; // 16 MiB
const MAX_LONG_DECODE_CONCURRENT: usize = 4;
const MAX_SHORT_DECODE_CONCURRENT: usize = 16;

pub struct ServerConfig {
    pub model_dir: std::path::PathBuf,
    pub host: String,
    pub port: u16,
    pub model_name: String,
}

#[derive(Default)]
struct Metrics {
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
    requests_bad: AtomicU64,
    requests_canceled: AtomicU64,
    queue_full: AtomicU64,
    vad_skips: AtomicU64,
    chunks_total: AtomicU64,
    in_flight: AtomicU64,
    hi_depth: AtomicUsize,
    lo_depth: AtomicUsize,
}

struct InFlightGuard(Arc<Metrics>);

impl InFlightGuard {
    fn new(metrics: Arc<Metrics>) -> Self {
        metrics.in_flight.fetch_add(1, Relaxed);
        Self(metrics)
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Relaxed);
    }
}

struct ChunkTask {
    chunks: Vec<ChunkFeatures>,
    reply: oneshot::Sender<Result<Vec<Vec<u32>>, String>>,
}

struct ActiveLo {
    task: ChunkTask,
    next_chunk: usize,
    partial_ids: Vec<Vec<u32>>,
}

#[derive(Default)]
struct QueueState {
    hi: VecDeque<ChunkTask>,
    lo: VecDeque<ChunkTask>,
    closed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnqueueErr {
    Full,
    Closed,
}

struct DualQueue {
    mu: Mutex<QueueState>,
    cv: Condvar,
    metrics: Arc<Metrics>,
}

impl DualQueue {
    fn new(metrics: Arc<Metrics>) -> Self {
        Self {
            mu: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
            metrics,
        }
    }

    fn try_push(&self, task: ChunkTask) -> Result<(), EnqueueErr> {
        let is_hi = task.chunks.len() <= MAX_HI_CHUNKS_PER_JOB;
        let mut q = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return Err(EnqueueErr::Closed);
        }
        if is_hi {
            if q.hi.len() >= QUEUE_CAP {
                return Err(EnqueueErr::Full);
            }
            q.hi.push_back(task);
            self.metrics.hi_depth.store(q.hi.len(), Relaxed);
        } else {
            if q.lo.len() >= QUEUE_CAP {
                return Err(EnqueueErr::Full);
            }
            q.lo.push_back(task);
            self.metrics.lo_depth.store(q.lo.len(), Relaxed);
        }
        self.cv.notify_one();
        Ok(())
    }

    fn close(&self) {
        let mut q = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        q.closed = true;
        self.cv.notify_all();
    }
}

struct AppState {
    queue: Arc<DualQueue>,
    vad: Arc<SileroVad>,
    mel: Arc<MelExtractor>,
    dec: Arc<CtcDecoder>,
    short_cpu_sem: Arc<Semaphore>,
    long_cpu_sem: Arc<Semaphore>,
    gpu_healthy: Arc<AtomicBool>,
    model_name: String,
    created: u64,
    metrics: Arc<Metrics>,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn err_resp(status: StatusCode, kind: &str, msg: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": msg,
            "type": kind,
            "code": status.as_u16(),
        }
    });
    (status, [(header::CONTENT_TYPE, "application/json")], body.to_string()).into_response()
}

pub fn normalize_language(raw: Option<&str>) -> Result<String, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok("en".to_string());
    };
    let lower = s.to_ascii_lowercase();
    if lower == "auto" {
        return Ok("en".to_string());
    }
    let primary = lower.split(['-', '_']).next().unwrap_or(&lower);
    if SUPPORTED_LANGUAGES.contains(&primary) {
        Ok(primary.to_string())
    } else {
        Err(format!(
            "unsupported language '{s}' (supported: {})",
            SUPPORTED_LANGUAGES.join(", ")
        ))
    }
}

fn parse_bool_str(raw: &str, field: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        other => Err(format!("invalid boolean '{other}' for field '{field}'")),
    }
}

struct ParsedMultipart {
    file_bytes: Vec<u8>,
    filename: Option<String>,
    language: String,
    format: ResponseFormat,
    want_words: bool,
    want_segments: bool,
    use_vad: bool,
}

async fn parse_multipart(mut mp: Multipart) -> Result<ParsedMultipart, (StatusCode, &'static str, String)> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut raw_lang: Option<String> = None;
    let mut raw_fmt: Option<String> = None;
    let mut granularities: Vec<String> = Vec::new();
    let mut use_vad = true;

    loop {
        let field = match mp.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "BadRequestError",
                    format!("invalid multipart form data: {e}"),
                ));
            }
        };
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                filename = field.file_name().map(|s| s.to_string());
                let bytes = field.bytes().await.map_err(|e| {
                    (
                        StatusCode::BAD_REQUEST,
                        "BadRequestError",
                        format!("failed reading audio upload: {e}"),
                    )
                })?;
                file_bytes = Some(bytes.to_vec());
            }
            "language" => {
                let txt = field.text().await.map_err(|e| {
                    (StatusCode::BAD_REQUEST, "BadRequestError", format!("invalid language field: {e}"))
                })?;
                raw_lang = Some(txt);
            }
            "response_format" => {
                let txt = field.text().await.map_err(|e| {
                    (StatusCode::BAD_REQUEST, "BadRequestError", format!("invalid response_format field: {e}"))
                })?;
                raw_fmt = Some(txt);
            }
            "timestamp_granularities[]" | "timestamp_granularities" => {
                let txt = field.text().await.map_err(|e| {
                    (StatusCode::BAD_REQUEST, "BadRequestError", format!("invalid timestamp_granularities: {e}"))
                })?;
                for part in txt.split(',') {
                    let p = part.trim().to_ascii_lowercase();
                    if !p.is_empty() {
                        granularities.push(p);
                    }
                }
            }
            "vad" => {
                let txt = field.text().await.map_err(|e| {
                    (StatusCode::BAD_REQUEST, "BadRequestError", format!("invalid vad field: {e}"))
                })?;
                use_vad = parse_bool_str(&txt, "vad")
                    .map_err(|m| (StatusCode::BAD_REQUEST, "BadRequestError", m))?;
            }
            _ => {
                // Consume unknown fields cleanly (model, prompt, temperature, etc.)
                let _ = field.bytes().await;
            }
        }
    }

    let file_bytes = file_bytes.ok_or((
        StatusCode::BAD_REQUEST,
        "BadRequestError",
        "missing required multipart field 'file'".to_string(),
    ))?;
    if file_bytes.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "BadRequestError",
            "uploaded audio file is empty (0 bytes)".to_string(),
        ));
    }

    let language = normalize_language(raw_lang.as_deref())
        .map_err(|m| (StatusCode::BAD_REQUEST, "BadRequestError", m))?;
    let format = ResponseFormat::parse(raw_fmt.as_deref())
        .map_err(|m| (StatusCode::BAD_REQUEST, "BadRequestError", m))?;

    let mut want_words = false;
    let mut want_segments = false;
    for g in &granularities {
        match g.as_str() {
            "word" => want_words = true,
            "segment" => want_segments = true,
            other => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "BadRequestError",
                    format!("unsupported timestamp_granularity '{other}' (expected word, segment)"),
                ));
            }
        }
    }
    if granularities.is_empty() {
        want_segments = true;
    }

    Ok(ParsedMultipart {
        file_bytes,
        filename,
        language,
        format,
        want_words,
        want_segments,
        use_vad,
    })
}

struct PreparedAudio {
    chunks: Vec<ChunkFeatures>,
    start_secs: Vec<f64>,
    duration_s: f64,
}

fn prepare_audio_sync(
    vad: &SileroVad,
    mel: &MelExtractor,
    bytes: &[u8],
    hint: Option<&str>,
    use_vad: bool,
) -> Result<PreparedAudio, (StatusCode, &'static str, String)> {
    let samples = match audio::decode_to_16k_mono(bytes, hint, 7200) {
        Ok(s) => s,
        Err(e) => {
            let status = if e.downcast_ref::<AudioInputError>().is_some() {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::BAD_REQUEST
            };
            return Err((status, "BadRequestError", e.to_string()));
        }
    };
    let duration_s = samples.len() as f64 / SAMPLE_RATE as f64;
    let segs: Vec<VadSegment> = if use_vad {
        vad.detect_speech_segments(&samples, 30.0)
    } else if samples.is_empty() {
        Vec::new()
    } else {
        let max_s = 30 * SAMPLE_RATE;
        (0..samples.len())
            .step_by(max_s)
            .map(|s| VadSegment {
                start_sample: s,
                end_sample: (s + max_s).min(samples.len()),
            })
            .collect()
    };

    if segs.is_empty() {
        return Ok(PreparedAudio {
            chunks: Vec::new(),
            start_secs: Vec::new(),
            duration_s,
        });
    }

    let extracted = mel.extract_segments(&samples, &segs);
    drop(samples);

    let mut chunks = Vec::with_capacity(extracted.len());
    let mut start_secs = Vec::with_capacity(extracted.len());
    for (feats, n_frames, idx) in extracted {
        if n_frames >= 4 {
            chunks.push(ChunkFeatures { features: feats, n_frames });
            start_secs.push(segs[idx].start_sample as f64 / SAMPLE_RATE as f64);
        }
    }

    Ok(PreparedAudio {
        chunks,
        start_secs,
        duration_s,
    })
}

async fn transcriptions(State(app): State<Arc<AppState>>, mp: Multipart) -> Response {
    let _guard = InFlightGuard::new(app.metrics.clone());
    let req = match parse_multipart(mp).await {
        Ok(r) => r,
        Err((st, kind, msg)) => {
            app.metrics.requests_bad.fetch_add(1, Relaxed);
            return err_resp(st, kind, &msg);
        }
    };

    if !app.gpu_healthy.load(Relaxed) {
        app.metrics.requests_err.fetch_add(1, Relaxed);
        return err_resp(StatusCode::SERVICE_UNAVAILABLE, "ServiceUnavailableError", "GPU engine unhealthy");
    }

    let is_large = req.file_bytes.len() > LARGE_UPLOAD_THRESHOLD;
    let _cpu_permit = if is_large {
        app.long_cpu_sem.acquire().await.ok()
    } else {
        app.short_cpu_sem.acquire().await.ok()
    };
    if _cpu_permit.is_none() {
        app.metrics.requests_err.fetch_add(1, Relaxed);
        return err_resp(StatusCode::SERVICE_UNAVAILABLE, "ServiceUnavailableError", "server shutting down");
    }

    let vad = app.vad.clone();
    let mel = app.mel.clone();
    let prep = tokio::task::spawn_blocking(move || {
        prepare_audio_sync(&vad, &mel, &req.file_bytes, req.filename.as_deref(), req.use_vad)
    })
    .await;
    drop(_cpu_permit);

    let prep = match prep {
        Ok(Ok(p)) => p,
        Ok(Err((st, kind, msg))) => {
            app.metrics.requests_bad.fetch_add(1, Relaxed);
            return err_resp(st, kind, &msg);
        }
        Err(e) => {
            app.metrics.requests_err.fetch_add(1, Relaxed);
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "InternalServerError", &e.to_string());
        }
    };

    if prep.chunks.is_empty() {
        app.metrics.vad_skips.fetch_add(1, Relaxed);
        app.metrics.requests_ok.fetch_add(1, Relaxed);
        let empty = ctc::MergedTranscript {
            text: String::new(),
            words: Vec::new(),
            segments: Vec::new(),
        };
        let body = ctc::format_response(
            &empty,
            req.format,
            &req.language,
            prep.duration_s,
            req.want_words,
            req.want_segments,
        );
        return ([(header::CONTENT_TYPE, req.format.content_type())], body).into_response();
    }

    app.metrics.chunks_total.fetch_add(prep.chunks.len() as u64, Relaxed);
    let (reply_tx, reply_rx) = oneshot::channel();
    if let Err(e) = app.queue.try_push(ChunkTask {
        chunks: prep.chunks,
        reply: reply_tx,
    }) {
        match e {
            EnqueueErr::Full => {
                app.metrics.queue_full.fetch_add(1, Relaxed);
                return err_resp(StatusCode::SERVICE_UNAVAILABLE, "ServiceUnavailableError", "GPU scheduler queue full");
            }
            EnqueueErr::Closed => {
                app.metrics.requests_err.fetch_add(1, Relaxed);
                return err_resp(StatusCode::SERVICE_UNAVAILABLE, "ServiceUnavailableError", "GPU scheduler stopped");
            }
        }
    }

    let id_vecs = match reply_rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            app.metrics.requests_err.fetch_add(1, Relaxed);
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "InternalServerError", &e);
        }
        Err(_) => {
            app.metrics.requests_err.fetch_add(1, Relaxed);
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "InternalServerError", "GPU worker dropped request");
        }
    };

    let dec = app.dec.clone();
    let start_secs = prep.start_secs;
    let duration_s = prep.duration_s;
    let fmt = req.format;
    let lang = req.language;
    let want_w = req.want_words;
    let want_s = req.want_segments;

    let body = if id_vecs.len() <= 4 {
        let mut chs = Vec::with_capacity(id_vecs.len());
        for (ids, &s0) in id_vecs.iter().zip(&start_secs) {
            chs.push(dec.decode_chunk(ids, s0, 0));
        }
        let merged = ctc::merge_chunks(chs);
        ctc::format_response(&merged, fmt, &lang, duration_s, want_w, want_s)
    } else {
        match tokio::task::spawn_blocking(move || {
            let mut chs = Vec::with_capacity(id_vecs.len());
            for (ids, &s0) in id_vecs.iter().zip(&start_secs) {
                chs.push(dec.decode_chunk(ids, s0, 0));
            }
            let merged = ctc::merge_chunks(chs);
            ctc::format_response(&merged, fmt, &lang, duration_s, want_w, want_s)
        })
        .await
        {
            Ok(b) => b,
            Err(e) => {
                app.metrics.requests_err.fetch_add(1, Relaxed);
                return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "InternalServerError", &e.to_string());
            }
        }
    };

    app.metrics.requests_ok.fetch_add(1, Relaxed);
    ([(header::CONTENT_TYPE, fmt.content_type())], body).into_response()
}

/// Drain up to `MAX_COALESCE_CHUNKS` live `hi` requests without waiting or starving `lo`.
fn collect_hi_batch(queue: &Arc<DualQueue>, first: ChunkTask) -> Vec<ChunkTask> {
    let mut batch = Vec::with_capacity(MAX_COALESCE_CHUNKS);
    let mut chunk_sum = first.chunks.len();
    batch.push(first);
    if chunk_sum >= MAX_COALESCE_CHUNKS {
        return batch;
    }
    let mut q = queue.mu.lock().unwrap_or_else(|e| e.into_inner());
    while chunk_sum < MAX_COALESCE_CHUNKS {
        let Some(front) = q.hi.front() else {
            break;
        };
        if front.reply.is_closed() {
            let canceled = q.hi.pop_front().unwrap();
            drop(canceled);
            queue.metrics.requests_canceled.fetch_add(1, Relaxed);
            continue;
        }
        if chunk_sum + front.chunks.len() > MAX_COALESCE_CHUNKS {
            break;
        }
        let next = q.hi.pop_front().unwrap();
        chunk_sum += next.chunks.len();
        batch.push(next);
    }
    queue.metrics.hi_depth.store(q.hi.len(), Relaxed);
    batch
}

fn run_gpu_worker(
    mut backend: Box<dyn AsrBackend>,
    queue: Arc<DualQueue>,
) {
    let mut active_lo: Option<ActiveLo> = None;
    let mut hi_streak = 0usize;

    loop {
        enum Work {
            Hi(ChunkTask),
            LoSlice,
            Exit,
        }

        let work = {
            let mut q = queue.mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                // Purge canceled hi head
                while matches!(q.hi.front(), Some(t) if t.reply.is_closed()) {
                    q.hi.pop_front();
                    queue.metrics.requests_canceled.fetch_add(1, Relaxed);
                }
                while matches!(q.lo.front(), Some(t) if t.reply.is_closed()) {
                    q.lo.pop_front();
                    queue.metrics.requests_canceled.fetch_add(1, Relaxed);
                }
                queue.metrics.hi_depth.store(q.hi.len(), Relaxed);
                queue.metrics.lo_depth.store(q.lo.len(), Relaxed);

                if active_lo.is_none() && !q.lo.is_empty() && (q.hi.is_empty() || hi_streak >= MAX_HI_STREAK) {
                    let t = q.lo.pop_front().unwrap();
                    queue.metrics.lo_depth.store(q.lo.len(), Relaxed);
                    let total = t.chunks.len();
                    active_lo = Some(ActiveLo {
                        task: t,
                        next_chunk: 0,
                        partial_ids: Vec::with_capacity(total),
                    });
                }

                let has_lo = active_lo.is_some() || !q.lo.is_empty();
                if !q.hi.is_empty() && (!has_lo || hi_streak < MAX_HI_STREAK) {
                    let t = q.hi.pop_front().unwrap();
                    queue.metrics.hi_depth.store(q.hi.len(), Relaxed);
                    break Work::Hi(t);
                }
                if active_lo.is_some() {
                    break Work::LoSlice;
                }
                if !q.lo.is_empty() {
                    let t = q.lo.pop_front().unwrap();
                    queue.metrics.lo_depth.store(q.lo.len(), Relaxed);
                    let total = t.chunks.len();
                    active_lo = Some(ActiveLo {
                        task: t,
                        next_chunk: 0,
                        partial_ids: Vec::with_capacity(total),
                    });
                    break Work::LoSlice;
                }
                if q.closed {
                    break Work::Exit;
                }
                q = queue.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };

        match work {
            Work::Exit => break,
            Work::Hi(first) => {
                hi_streak += 1;
                let tasks = collect_hi_batch(&queue, first);
                let mut combined = Vec::with_capacity(MAX_COALESCE_CHUNKS);
                let mut counts = Vec::with_capacity(tasks.len());
                for t in &tasks {
                    counts.push(t.chunks.len());
                    for c in &t.chunks {
                        combined.push(ChunkFeatures {
                            features: c.features.clone(),
                            n_frames: c.n_frames,
                        });
                    }
                }
                match backend.transcribe_chunks(&combined) {
                    Ok(all_ids) => {
                        let mut it = all_ids.into_iter();
                        for (t, cnt) in tasks.into_iter().zip(counts) {
                            let part: Vec<Vec<u32>> = it.by_ref().take(cnt).collect();
                            let _ = t.reply.send(Ok(part));
                        }
                    }
                    Err(e) => {
                        // Per-caller error isolation on coalesced batch failure
                        if tasks.len() == 1 {
                            let t = tasks.into_iter().next().unwrap();
                            let _ = t.reply.send(Err(e.to_string()));
                        } else {
                            for t in tasks {
                                if t.reply.is_closed() {
                                    queue.metrics.requests_canceled.fetch_add(1, Relaxed);
                                    continue;
                                }
                                match backend.transcribe_chunks(&t.chunks) {
                                    Ok(res) => {
                                        let _ = t.reply.send(Ok(res));
                                    }
                                    Err(err) => {
                                        let _ = t.reply.send(Err(err.to_string()));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Work::LoSlice => {
                hi_streak = 0;
                if let Some(mut act) = active_lo.take() {
                    if act.task.reply.is_closed() {
                        queue.metrics.requests_canceled.fetch_add(1, Relaxed);
                        continue;
                    }
                    let start = act.next_chunk;
                    let end = (start + MAX_COALESCE_CHUNKS).min(act.task.chunks.len());
                    match backend.transcribe_chunks(&act.task.chunks[start..end]) {
                        Ok(slice_ids) => {
                            act.partial_ids.extend(slice_ids);
                            act.next_chunk = end;
                            if act.next_chunk >= act.task.chunks.len() {
                                let _ = act.task.reply.send(Ok(act.partial_ids));
                            } else {
                                active_lo = Some(act);
                            }
                        }
                        Err(e) => {
                            let _ = act.task.reply.send(Err(e.to_string()));
                        }
                    }
                }
            }
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

pub fn serve_loop<F>(cfg: ServerConfig, make_engine: F) -> Result<()>
where
    F: FnOnce(&std::path::Path) -> Result<(Box<dyn AsrBackend>, Arc<AtomicBool>)> + Send + 'static,
{
    let vad = Arc::new(SileroVad::load_embedded()?);
    let mel = Arc::new(MelExtractor::new());
    let dec = Arc::new(CtcDecoder::from_dir(&cfg.model_dir)?);
    let metrics = Arc::new(Metrics::default());
    let queue = Arc::new(DualQueue::new(metrics.clone()));

    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<Arc<AtomicBool>, String>>();
    let dir = cfg.model_dir.clone();
    let worker_q = queue.clone();

    let worker = std::thread::Builder::new()
        .name("granite-gpu".into())
        .spawn(move || {
            let (backend, health_flag) = match make_engine(&dir) {
                Ok(pair) => {
                    let _ = ready_tx.send(Ok(pair.1.clone()));
                    pair
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            let _ = health_flag;
            run_gpu_worker(backend, worker_q);
        })?;

    let gpu_healthy = ready_rx.recv()?.map_err(|e| anyhow::anyhow!(e))?;

    let app = Arc::new(AppState {
        queue: queue.clone(),
        vad,
        mel,
        dec,
        short_cpu_sem: Arc::new(Semaphore::new(MAX_SHORT_DECODE_CONCURRENT)),
        long_cpu_sem: Arc::new(Semaphore::new(MAX_LONG_DECODE_CONCURRENT)),
        gpu_healthy,
        model_name: cfg.model_name,
        created: now_secs(),
        metrics,
    });

    let health_app = app.clone();
    let metrics_app = app.clone();
    let models_app = app.clone();
    let router = axum::Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/models", get(move || async move {
            let body = serde_json::json!({
                "object": "list",
                "data": [{ "id": models_app.model_name, "object": "model", "created": models_app.created }]
            });
            ([(header::CONTENT_TYPE, "application/json")], body.to_string())
        }))
        .route("/health", get(move || async move {
            if health_app.gpu_healthy.load(Relaxed) {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            }
        }))
        .route("/version", get(|| async {
            ([(header::CONTENT_TYPE, "application/json")], r#"{"version":"granite-stt-l4-0.1.0","model":"ibm-granite/granite-speech-5.0-470m-turboctc"}"#)
        }))
        .route("/metrics", get(move || async move {
            let m = &metrics_app.metrics;
            format!(
                "granite_requests_ok {}\ngranite_requests_err {}\ngranite_requests_bad {}\ngranite_requests_canceled {}\ngranite_queue_full {}\ngranite_vad_skips {}\ngranite_chunks_total {}\ngranite_in_flight {}\ngranite_hi_queue_depth {}\ngranite_lo_queue_depth {}\n",
                m.requests_ok.load(Relaxed),
                m.requests_err.load(Relaxed),
                m.requests_bad.load(Relaxed),
                m.requests_canceled.load(Relaxed),
                m.queue_full.load(Relaxed),
                m.vad_skips.load(Relaxed),
                m.chunks_total.load(Relaxed),
                m.in_flight.load(Relaxed),
                m.hi_depth.load(Relaxed),
                m.lo_depth.load(Relaxed),
            )
        }))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(app);

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let res = rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port)).await?;
        eprintln!("granite-stt-l4: listening on {}:{}", cfg.host, cfg.port);
        axum::serve(listener, router)
            .with_graceful_shutdown(shutdown_signal())
            .await?;
        Ok::<(), anyhow::Error>(())
    });
    queue.close();
    let _ = worker.join();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        fail_multi: bool,
    }

    impl AsrBackend for MockBackend {
        fn precision(&self) -> crate::backend::PrecisionMode {
            crate::backend::PrecisionMode::Fp8W8A8
        }
        fn weights_vram_bytes(&self) -> usize { 0 }
        fn check_healthy(&self) -> Result<()> { Ok(()) }
        fn transcribe_chunks(&mut self, chunks: &[ChunkFeatures]) -> Result<Vec<Vec<u32>>> {
            if chunks.iter().any(|c| c.n_frames == 999) {
                anyhow::bail!("bad input (triggered batch fault when coalesced: fail_multi={})", self.fail_multi);
            }
            Ok(chunks.iter().map(|c| vec![c.n_frames as u32]).collect())
        }
    }

    #[test]
    fn language_normalization_and_validation() {
        assert_eq!(normalize_language(None).unwrap(), "en");
        assert_eq!(normalize_language(Some("auto")).unwrap(), "en");
        assert_eq!(normalize_language(Some("EN-us")).unwrap(), "en");
        assert_eq!(normalize_language(Some("ja")).unwrap(), "ja");
        assert!(normalize_language(Some("klingon")).is_err());
    }

    #[test]
    fn scheduler_priority_cancel_and_isolation() {
        let metrics = Arc::new(Metrics::default());
        let queue = Arc::new(DualQueue::new(metrics.clone()));
        let q2 = queue.clone();
        let worker = std::thread::spawn(move || {
            run_gpu_worker(Box::new(MockBackend { fail_multi: true }), q2);
        });

        // Enqueue a 20-chunk lo task + two hi tasks + one pre-canceled hi task
        let (lo_tx, lo_rx) = oneshot::channel();
        queue.try_push(ChunkTask {
            chunks: (0..20).map(|i| ChunkFeatures { features: vec![], n_frames: 100 + i }).collect(),
            reply: lo_tx,
        }).unwrap();

        let (c_tx, c_rx) = oneshot::channel();
        drop(c_rx); // canceled before GPU picks it up
        queue.try_push(ChunkTask {
            chunks: vec![ChunkFeatures { features: vec![], n_frames: 11 }],
            reply: c_tx,
        }).unwrap();

        let (ok_tx, ok_rx) = oneshot::channel();
        queue.try_push(ChunkTask {
            chunks: vec![ChunkFeatures { features: vec![], n_frames: 42 }],
            reply: ok_tx,
        }).unwrap();

        let (bad_tx, bad_rx) = oneshot::channel();
        queue.try_push(ChunkTask {
            chunks: vec![ChunkFeatures { features: vec![], n_frames: 999 }],
            reply: bad_tx,
        }).unwrap();

        assert_eq!(ok_rx.blocking_recv().unwrap().unwrap(), vec![vec![42]]);
        assert!(bad_rx.blocking_recv().unwrap().is_err());
        let lo_res = lo_rx.blocking_recv().unwrap().unwrap();
        assert_eq!(lo_res.len(), 20);
        assert_eq!(lo_res[19], vec![119]);
        assert!(metrics.requests_canceled.load(Relaxed) >= 1);

        queue.close();
        worker.join().unwrap();
    }
}
