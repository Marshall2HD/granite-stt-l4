#!/usr/bin/env python3
"""End-to-end OpenAI contract, multi-codec, error isolation, and 32-worker concurrent stress test."""
import concurrent.futures
import io
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18089"
EXPECTED_0 = "Concord returned to its place amidst the tents."


def http_req(path, data=None, headers=None, timeout=120.0):
    req = urllib.request.Request(BASE + path, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def encode_multipart(fields, files):
    boundary = "----GraniteTestBoundary7e9a3b"
    buf = io.BytesIO()
    for k, v in fields:
        buf.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for k, fname, ctype, raw in files:
        buf.write(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n".encode()
        )
        buf.write(raw)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode())
    return buf.getvalue(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def post_audio(raw_bytes, fname, fields=(), timeout=120.0):
    body, hdrs = encode_multipart(list(fields), [("file", fname, "application/octet-stream", raw_bytes)])
    t0 = time.perf_counter()
    code, resp = http_req("/v1/audio/transcriptions", data=body, headers=hdrs, timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    return code, resp, ms


def wait_ready():
    for _ in range(120):
        try:
            code, _ = http_req("/health", timeout=2.0)
            if code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Server did not become healthy within 30s")


def main():
    wait_ready()
    print("[1/5] Control endpoints...")
    code, vtxt = http_req("/version")
    assert code == 200 and "granite-stt-l4" in vtxt, (code, vtxt)
    code, mtxt = http_req("/v1/models")
    assert code == 200 and "turboctc" in mtxt, (code, mtxt)

    print("[2/5] Pre-queue 400 validation & error isolation...")
    assert post_audio(b"", "empty.wav")[0] == 400
    empty_wav = io.BytesIO()
    sf.write(empty_wav, np.zeros((0,), dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    assert post_audio(empty_wav.getvalue(), "empty44.wav")[0] == 400
    assert post_audio(b"not-valid-audio-garbage-payload", "bad.mp3")[0] == 400
    wav0_bytes = Path("/tmp/asr_shootout_audio/clean_en/clean_en_000.wav").read_bytes()
    assert post_audio(wav0_bytes, "clean.wav", fields=[("response_format", "xml")])[0] == 400
    assert post_audio(wav0_bytes, "clean.wav", fields=[("language", "klingon")])[0] == 400
    assert post_audio(wav0_bytes, "clean.wav", fields=[("timestamp_granularities[]", "phoneme")])[0] == 400
    body_no_file, hdrs_nf = encode_multipart([("language", "en")], [])
    assert http_req("/v1/audio/transcriptions", data=body_no_file, headers=hdrs_nf)[0] == 400

    print("[3/5] Formats, real CTC timestamps & VAD silence traps...")
    for fmt in ("json", "text", "verbose_json", "srt", "vtt"):
        fields = [("response_format", fmt)]
        if fmt == "verbose_json":
            fields.append(("timestamp_granularities[]", "word"))
            fields.append(("timestamp_granularities[]", "segment"))
        c, r, _ = post_audio(wav0_bytes, "clean_en_000.wav", fields=fields)
        assert c == 200, (fmt, c, r)
        if fmt == "json":
            assert json.loads(r)["text"] == EXPECTED_0, r
        elif fmt == "text":
            assert r.strip() == EXPECTED_0, r
        elif fmt == "verbose_json":
            obj = json.loads(r)
            assert obj["text"] == EXPECTED_0, obj
            words = obj["words"]
            assert len(words) == 8, words
            # Real non-linear CTC emission timing (intervals between words are NOT uniform)
            gaps = [round(words[i+1]["start"] - words[i]["end"], 3) for i in range(len(words)-1)]
            assert any(g > 0.0 for g in gaps) and all(w["end"] >= w["start"] for w in words), words
            assert len(obj["segments"]) >= 1 and obj["segments"][0]["tokens"], obj["segments"]
        elif fmt == "srt":
            assert "00:00:00," in r and EXPECTED_0 in r, r
        elif fmt == "vtt":
            assert r.startswith("WEBVTT") and EXPECTED_0 in r, r

    for trap in [
        "/tmp/asr_shootout_audio/nonspeech_trap/nonspeech_trap_000_silence_2s.wav",
        "/tmp/asr_shootout_audio/nonspeech_trap/nonspeech_trap_002_white_noise_5s.wav",
        "/tmp/asr_shootout_audio/nonspeech_trap/nonspeech_trap_004_hum_60hz_5s.wav",
    ]:
        c, r, _ = post_audio(Path(trap).read_bytes(), Path(trap).name)
        assert c == 200 and json.loads(r)["text"] == "", (trap, c, r)

    print("[4/5] Multi-codec decoding & 48kHz stereo resampling...")
    arr0, sr0 = sf.read("/tmp/asr_shootout_audio/clean_en/clean_en_000.wav", dtype="float32")
    assert sr0 == 16000
    # Synthesize 48kHz stereo WAV
    idx = np.arange(0, len(arr0) * 3) / 3.0
    mono48 = np.interp(idx, np.arange(len(arr0)), arr0).astype(np.float32)
    stereo48 = np.stack([mono48, mono48], axis=-1)
    codecs = []
    b = io.BytesIO(); sf.write(b, stereo48, 48000, format="WAV", subtype="PCM_16"); codecs.append(("s48.wav", b.getvalue()))
    b = io.BytesIO(); sf.write(b, arr0, 16000, format="FLAC", subtype="PCM_16"); codecs.append(("c.flac", b.getvalue()))
    b = io.BytesIO(); sf.write(b, arr0, 16000, format="MP3", subtype="MPEG_LAYER_III"); codecs.append(("c.mp3", b.getvalue()))
    b = io.BytesIO(); sf.write(b, stereo48, 48000, format="OGG", subtype="OPUS"); codecs.append(("c.ogg", b.getvalue()))
    b = io.BytesIO(); sf.write(b, arr0, 16000, format="OGG", subtype="VORBIS"); codecs.append(("c_vorbis.ogg", b.getvalue()))
    for fname, raw in codecs:
        c, r, ms = post_audio(raw, fname)
        assert c == 200, (fname, c, r)
        txt = json.loads(r)["text"]
        assert "Concord returned" in txt and "tents" in txt, (fname, txt)
        print(f"  codec {fname:<12}: ok ({ms:.1f}ms) -> {txt!r}")

    print("[5/5] 32-worker concurrent mixed stress test (1h uploads + short clips + /health + cancels)...")
    long_bytes = Path("/tmp/asr_shootout_audio/longform_1h/longform_1h.wav").read_bytes()
    short_pool = [
        ("clean_en_000.wav", wav0_bytes, "en"),
        ("noisy_en_000.wav", Path("/tmp/asr_shootout_audio/noisy_en/noisy_en_000.wav").read_bytes(), "en"),
        ("multilingual_es_00.wav", Path("/tmp/asr_shootout_audio/multilingual_check/multilingual_es_00.wav").read_bytes(), "es"),
        ("multilingual_fr_00.wav", Path("/tmp/asr_shootout_audio/multilingual_check/multilingual_fr_00.wav").read_bytes(), "fr"),
        ("multilingual_ja_00.wav", Path("/tmp/asr_shootout_audio/multilingual_check/multilingual_ja_00.wav").read_bytes(), "ja"),
    ]
    short_lats, long_lats, health_lats = [], [], []
    errors = []

    def long_worker():
        c, r, ms = post_audio(long_bytes, "longform_1h.wav", timeout=180.0)
        if c != 200 or len(json.loads(r)["text"]) < 1000:
            errors.append(("long", c, r[:200]))
        else:
            long_lats.append(ms)

    def short_worker(wid):
        for k in range(12):
            fn, raw, lang = short_pool[(wid + k) % len(short_pool)]
            c, r, ms = post_audio(raw, fn, fields=[("language", lang)], timeout=60.0)
            if c != 200 or not json.loads(r)["text"]:
                errors.append(("short", fn, c, r[:200]))
            else:
                short_lats.append(ms)

    def health_worker(stop_flag):
        while not stop_flag["stop"]:
            t0 = time.perf_counter()
            c, _ = http_req("/health", timeout=2.0)
            ms = (time.perf_counter() - t0) * 1000.0
            if c != 200:
                errors.append(("health", c))
            health_lats.append(ms)
            time.sleep(0.05)

    def cancel_worker():
        body, hdrs = encode_multipart([], [("file", "cancel.wav", "application/octet-stream", wav0_bytes)])
        for _ in range(3):
            try:
                http_req("/v1/audio/transcriptions", data=body, headers=hdrs, timeout=0.002)
            except Exception:
                pass
            time.sleep(0.2)

    stop_flag = {"stop": False}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        futs = []
        futs.append(ex.submit(long_worker))
        futs.append(ex.submit(long_worker))
        hf = ex.submit(health_worker, stop_flag)
        cf = ex.submit(cancel_worker)
        for w in range(28):
            futs.append(ex.submit(short_worker, w))
        for f in futs:
            f.result()
        cf.result()
        stop_flag["stop"] = True
        hf.result()

    assert not errors, f"Stress test errors: {errors[:5]}"
    sl = sorted(short_lats)
    hl = sorted(health_lats)
    print(f"  short_reqs={len(sl)} p50={statistics.median(sl):.1f}ms p95={sl[int(0.95*len(sl))]:.1f}ms max={max(sl):.1f}ms")
    print(f"  long_1h_reqs={len(long_lats)} lats_ms={[round(x,1) for x in long_lats]}")
    print(f"  health_probes={len(hl)} p95={hl[int(0.95*len(hl))]:.2f}ms max={max(hl):.2f}ms")
    code, met = http_req("/metrics")
    assert code == 200
    print("  /metrics snapshot:\n" + "\n".join("    " + ln for ln in met.strip().splitlines()))
    print("ALL SERVER STRESS CHECKS PASSED")


if __name__ == "__main__":
    main()
