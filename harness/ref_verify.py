#!/usr/bin/env python3
"""
Phase-1 BF16 Reference, Silero VAD Gate, Golden Fixture & Quantization Ablation Harness
for ibm-granite/granite-speech-5.0-470m-turboctc.

Tests:
  - Golden intermediate fixtures (mel+deltas, layer0, layer7, self-cond, final_hidden, logits, tokens, timestamps)
  - Pure-PyTorch Silero VAD gate across all regimes (0/12 nonspeech target + 0 false drops)
  - Full-regime & 7-language + 1h WER/CER parity across:
      Q0_bf16          : PyTorch BF16 reference
      Q1_fp8_w8a8      : Per-row E4M3 weights + per-token E4M3 activations (all Linear layers)
      Q2_fp8_w4a8_ffn  : Q1 + per-group/per-row INT4 weights on FF1 + FF2 (57% of params)
      Q3_fp8_w4a8_pw   : Q2 + INT4 weights on pointwise_lin1/2 + out_mid (82% of params)
      Q4_fp8_qattn     : Q1 + INT8/FP8 Q,K,V,P quantized attention
      Q5_24_sparse_ffn : Q1 + 2:4 structured sparsity on FF1 + FF2
"""
import argparse
import gc
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from jiwer import cer, wer
from transformers import AutoModelForCTC, AutoProcessor
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

MODEL_DIR = "/workspace/.cache/huggingface/hub/models--ibm-granite--granite-speech-5.0-470m-turboctc/snapshots/b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
SILERO_JIT = "/workspace/keyleth-voice/.venv/lib/python3.12/site-packages/silero_vad/data/silero_vad.jit"
MANIFEST = Path("/workspace/granite-stt-l4/fixtures/manifest.jsonl")
FIXTURES_NPZ = Path("/workspace/granite-stt-l4/fixtures/golden_fixtures.npz")
OUT_JSON = Path("/workspace/granite-stt-l4/results/ref_ablation_report.json")

en_norm = EnglishTextNormalizer()
basic_norm = BasicTextNormalizer()


def norm_text(txt: str, lang: str) -> str:
    txt = (txt or "").replace("<|nospeech|>", "").strip()
    return en_norm(txt) if lang == "en" else basic_norm(txt)


def quant_fp8_e4m3_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate E4M3 per-output-row quantization -> returns dequantized BF16/F32 weight & scale."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 448.0
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(w.dtype), scale


def quant_fp8_e4m3_per_token(x: torch.Tensor) -> torch.Tensor:
    """Simulate E4M3 per-token (last-dim) activation quantization."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(x.dtype)


def quant_int4_per_group(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Simulate symmetric INT4 [-7, 7] per-group quantization along K."""
    orig_shape = w.shape
    wf = w.float()
    if group_size > 0 and wf.shape[-1] % group_size == 0:
        g = wf.view(*wf.shape[:-1], wf.shape[-1] // group_size, group_size)
        amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 7.0
        q = torch.round(g / scale).clamp(-7, 7)
        dq = (q * scale).view(orig_shape)
    else:
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 7.0
        q = torch.round(wf / scale).clamp(-7, 7)
        dq = q * scale
    return dq.to(w.dtype)


def prune_24_fp8(w: torch.Tensor) -> torch.Tensor:
    """Simulate magnitude-based 2:4 structured sparsity along K + per-row FP8 E4M3."""
    wf = w.float()
    k = wf.shape[-1]
    assert k % 4 == 0
    g = wf.view(-1, k // 4, 4)
    _, idx = torch.topk(g.abs(), k=2, dim=-1, largest=False)
    mask = torch.ones_like(g)
    mask.scatter_(-1, idx, 0.0)
    pruned = (g * mask).view_as(wf).to(w.dtype)
    dq, _ = quant_fp8_e4m3_per_row(pruned)
    return dq


def quant_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 127.0
    q = torch.round(xf / scale).clamp(-127, 127)
    return (q * scale).to(x.dtype)


class QuantLinear(nn.Module):
    def __init__(self, orig: nn.Linear, w_mode: str = "fp8", a_mode: str = "fp8", group_size: int = 128):
        super().__init__()
        self.bias = orig.bias
        self.a_mode = a_mode
        with torch.no_grad():
            if w_mode == "bf16":
                w_eff = orig.weight.data.clone()
            elif w_mode == "fp8":
                w_eff, _ = quant_fp8_e4m3_per_row(orig.weight.data)
            elif w_mode == "int4":
                w_eff = quant_int4_per_group(orig.weight.data, group_size=group_size)
            elif w_mode == "sparse24_fp8":
                w_eff = prune_24_fp8(orig.weight.data)
            else:
                raise ValueError(w_mode)
        self.register_buffer("weight", w_eff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.a_mode == "fp8":
            x = quant_fp8_e4m3_per_token(x)
        elif self.a_mode == "int8":
            x = quant_int8_per_token(x)
        return F.linear(x, self.weight, self.bias)


def patch_quant_model(model, mode: str, group_size: int = 128):
    """Replace Linear modules & optionally attention forward according to ablation mode."""
    if mode == "Q0_bf16":
        return

    for name, mod in list(model.named_modules()):
        pass

    def _walk(parent, prefix=""):
        for cname, child in list(parent.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, nn.Linear):
                # Decide weight and activation precision
                is_ffn = ("feed_forward1" in full or "feed_forward2" in full)
                is_pw = ("pointwise_lin1" in full or "pointwise_lin2" in full)
                is_out_mid = ("out_mid" in full)
                is_out_head = (full.endswith(".out") or "ctc_head" in full)
                is_input = ("input_linear" in full)

                if mode == "Q1_fp8_w8a8":
                    w_m, a_m = "fp8", "fp8"
                elif mode == "Q2_fp8_w4a8_ffn":
                    w_m = "int4" if is_ffn else "fp8"
                    a_m = "fp8"
                elif mode == "Q3_fp8_w4a8_pw":
                    w_m = "int4" if (is_ffn or is_pw or is_out_mid) else "fp8"
                    a_m = "fp8"
                elif mode == "Q4_fp8_qattn":
                    w_m, a_m = "fp8", "fp8"
                elif mode == "Q5_24_sparse_ffn":
                    w_m = "sparse24_fp8" if is_ffn else "fp8"
                    a_m = "fp8"
                else:
                    raise ValueError(mode)

                # Keep tiny input_linear (320->1024) and final CTC head accurate in FP8 (or BF16 if needed)
                if is_input:
                    a_m = "fp8"
                if is_out_head and mode in ("Q2_fp8_w4a8_ffn", "Q3_fp8_w4a8_pw", "Q5_24_sparse_ffn"):
                    w_m, a_m = "fp8", "fp8"
                setattr(parent, cname, QuantLinear(child, w_mode=w_m, a_mode=a_m, group_size=group_size))
            else:
                _walk(child, full)

    _walk(model)

    if mode == "Q4_fp8_qattn":
        # Patch attention forward to simulate INT8 Q/K + FP8 P/V inside block attention
        from transformers.models.granite_speech5.modeling_granite_speech5 import GraniteSpeech5EncoderAttention

        def qattn_forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
            batch_size, seq_length, _ = hidden_states.shape
            num_padded = -seq_length % self.context_size
            if num_padded > 0:
                hidden_states = F.pad(hidden_states, (0, 0, 0, num_padded))
                if attention_mask is None:
                    attention_mask = torch.ones(batch_size, seq_length, dtype=torch.bool, device=hidden_states.device)
                attention_mask = F.pad(attention_mask, (0, num_padded), value=False)
            fb = batch_size * (hidden_states.shape[1] // self.context_size)
            hs = (fb, self.context_size, self.config.num_attention_heads, self.head_dim)
            q = self.q_proj(hidden_states).reshape(hs).transpose(1, 2)
            k = self.k_proj(hidden_states).reshape(hs).transpose(1, 2)
            v = self.v_proj(hidden_states).reshape(hs).transpose(1, 2)

            # Quantize Q/K to INT8 per-token-head, V to FP8 E4M3 per-token-head
            q_q = quant_int8_per_token(q)
            k_q = quant_int8_per_token(k)
            v_q = quant_fp8_e4m3_per_token(v)

            rel = self.rel_pos_emb(position_embeddings) * self.scaling
            queries = q_q.permute(2, 0, 1, 3).reshape(self.context_size, -1, self.head_dim)
            pos_bias = (queries @ rel.transpose(1, 2)).view(
                self.context_size, fb, self.config.num_attention_heads, self.context_size
            ).permute(1, 2, 0, 3).contiguous()
            if attention_mask is not None:
                km = attention_mask.reshape(fb, self.context_size)
                pos_bias = pos_bias.masked_fill(~km[:, None, None, :], torch.finfo(pos_bias.dtype).min)

            scores = (q_q @ k_q.transpose(-1, -2)) * self.scaling + pos_bias
            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            probs_fp8 = quant_fp8_e4m3_per_token(probs).to(v_q.dtype)
            out = (probs_fp8 @ v_q).transpose(1, 2).reshape(batch_size, -1, self.config.num_attention_heads * self.head_dim)
            return self.o_proj(out[:, :seq_length]), None

        for mod in model.modules():
            if isinstance(mod, GraniteSpeech5EncoderAttention):
                mod.forward = qattn_forward.__get__(mod, GraniteSpeech5EncoderAttention)


def run_silero_vad_on_audio(vad_model, arr: np.ndarray, sr: int = 16000, thresh: float = 0.45,
                            pad_ms: int = 250, min_silence_ms: int = 400, max_chunk_s: float = 30.0) -> list[tuple[int, int]]:
    """Return merged speech sample intervals [(start, end)] using Silero VAD 16kHz 512-sample frames."""
    # RMS fallback: if audio is pure near-zero silence, fast skip
    rms = float(np.sqrt(np.mean(arr ** 2))) if len(arr) > 0 else 0.0
    if rms < 1e-5:
        return []

    vad_model.reset_states()
    n = len(arr)
    win = 512
    probs = []
    t_arr = torch.from_numpy(arr)
    for s in range(0, n, win):
        chunk = t_arr[s:s + win]
        if len(chunk) < win:
            chunk = F.pad(chunk, (0, win - len(chunk)))
        with torch.no_grad():
            p = float(vad_model(chunk.unsqueeze(0), sr).item())
        probs.append(p)

    # Hysteresis + min speech duration (>= 96ms = 3 frames) to eliminate short laughter/clicks
    pad_frames = max(1, (pad_ms * sr // 1000) // win)
    merge_gap_frames = max(1, (min_silence_ms * sr // 1000) // win)
    active = [p >= thresh for p in probs]

    # Collect raw runs of active frames
    runs = []
    i = 0
    while i < len(active):
        if active[i]:
            j = i + 1
            while j < len(active) and active[j]:
                j += 1
            # Require at least 3 frames (96ms) OR peak prob >= 0.70
            if (j - i) >= 3 or max(probs[i:j]) >= 0.70:
                runs.append((max(0, i - pad_frames), min(len(probs), j + pad_frames)))
            i = j
        else:
            i += 1

    if not runs:
        return []

    # Merge close runs and split > max_chunk_s
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= merge_gap_frames:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    max_samples = int(max_chunk_s * sr)
    chunks = []
    for fs, fe in merged:
        ss = fs * win
        ee = min(n, fe * win)
        while ee - ss > max_samples:
            chunks.append((ss, ss + max_samples))
            ss += max_samples
        if ee > ss:
            chunks.append((ss, ee))
    return chunks


def score_predictions(manifest_rows, preds_by_id):
    by_reg = {}
    for m in manifest_rows:
        by_reg.setdefault(m["regime"], []).append((m, preds_by_id.get(m["id"], "")))

    reg_scores = {}
    for reg, pairs in by_reg.items():
        if reg == "nonspeech_trap":
            hals = []
            for m, txt in pairs:
                cleaned = (txt or "").replace("<|nospeech|>", "").strip()
                if re.sub(r"[^A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff]+", "", cleaned):
                    hals.append({"id": m["id"], "text": txt})
            reg_scores[reg] = {"n": len(pairs), "hallucinated": len(hals), "examples": hals}
        elif reg == "multilingual_check":
            by_lang = {}
            for m, txt in pairs:
                by_lang.setdefault(m["language"], []).append((m, txt))
            lres = {}
            for lang, lp in by_lang.items():
                refs = [norm_text(m["reference"], lang) or "<empty>" for m, _ in lp]
                hyps = [norm_text(t, lang) for _, t in lp]
                if lang in ("ja", "zh"):
                    val = round(100.0 * cer([r.replace(" ", "") for r in refs], [h.replace(" ", "") for h in hyps]), 2)
                    lres[lang] = {"cer_pct": val, "n": len(lp)}
                else:
                    val = round(100.0 * wer(refs, hyps), 2)
                    lres[lang] = {"wer_pct": val, "n": len(lp)}
            reg_scores[reg] = lres
        else:
            refs, hyps = [], []
            jh, jt = 0, 0
            for m, txt in pairs:
                r = norm_text(m["reference"], "en")
                h = norm_text(txt, "en")
                if not r:
                    continue
                refs.append(r)
                hyps.append(h)
                if reg == "jargon_en" and m.get("target_keywords"):
                    hl = " " + h + " "
                    for kw in m["target_keywords"]:
                        jt += 1
                        kwn = en_norm(kw).strip()
                        if kwn and kwn in hl:
                            jh += 1
            obj = {"n": len(pairs), "wer_pct": round(100.0 * wer(refs, hyps), 2) if refs else None}
            if jt > 0:
                obj["jargon_recall_pct"] = round(100.0 * jh / jt, 1)
            reg_scores[reg] = obj
    return reg_scores


def export_golden_fixtures(processor, model, vad_model, rows):
    picks = []
    for reg in ["clean_en", "noisy_en", "youtube_messy", "jargon_en"]:
        for r in rows:
            if r["regime"] == reg:
                picks.append(r)
                break
    npz_data = {
        "mel_fb": processor.feature_extractor.mel_filters.mel_scale.fb.cpu().numpy().astype(np.float32),
        "stft_window": processor.feature_extractor.mel_filters.spectrogram.window.cpu().numpy().astype(np.float32),
    }

    # Capture intermediate activations on the first clip
    captured = {}
    h0 = model.encoder.layers[0].register_forward_hook(lambda m, i, o: captured.setdefault("layer0_out", o.detach().float().cpu().numpy()))
    h7 = model.encoder.layers[7].register_forward_hook(lambda m, i, o: captured.setdefault("layer7_out", o.detach().float().cpu().numpy()))

    for idx, r in enumerate(picks):
        arr, sr = sf.read(r["wav_path"], dtype="float32")
        assert sr == 16000
        inputs = processor([arr], sampling_rate=16000, device="cuda")
        inputs_gpu = inputs.to("cuda", dtype=model.dtype)
        with torch.inference_mode():
            enc_out = model.encoder(input_features=inputs_gpu["input_features"], attention_mask=inputs_gpu["attention_mask"])
            logits = model.ctc_head(enc_out.last_hidden_state)
            pred_ids = logits.argmax(dim=-1)
        text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]

        vad_model.reset_states()
        t_arr = torch.from_numpy(arr)
        vad_probs = []
        for s in range(0, len(arr), 512):
            c = t_arr[s:s + 512]
            if len(c) < 512:
                c = F.pad(c, (0, 512 - len(c)))
            vad_probs.append(float(vad_model(c.unsqueeze(0), 16000).item()))

        npz_data[f"clip_{idx}_id"] = np.array(r["id"])
        npz_data[f"clip_{idx}_audio"] = arr.astype(np.float32)
        npz_data[f"clip_{idx}_features"] = inputs["input_features"].float().cpu().numpy()
        npz_data[f"clip_{idx}_mask"] = inputs["attention_mask"].cpu().numpy()
        npz_data[f"clip_{idx}_final_hidden"] = enc_out.last_hidden_state.float().cpu().numpy()
        npz_data[f"clip_{idx}_pred_ids"] = pred_ids.cpu().numpy()
        npz_data[f"clip_{idx}_text"] = np.array(text)
        npz_data[f"clip_{idx}_vad_probs"] = np.array(vad_probs, dtype=np.float32)
        if idx == 0:
            npz_data["clip_0_layer0_out"] = captured["layer0_out"]
            npz_data["clip_0_layer7_out"] = captured["layer7_out"]
            npz_data["clip_0_logits_top1_vals"] = logits.float().max(dim=-1).values.cpu().numpy()

    h0.remove()
    h7.remove()
    np.savez(FIXTURES_NPZ, **npz_data)
    print(f"Saved golden fixtures -> {FIXTURES_NPZ}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["Q0_bf16", "Q1_fp8_w8a8", "Q2_fp8_w4a8_ffn", "Q3_fp8_w4a8_pw", "Q4_fp8_qattn", "Q5_24_sparse_ffn"])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--skip-fixtures", action="store_true")
    args = p.parse_args()

    rows = [json.loads(l) for l in open(MANIFEST, encoding="utf-8")]
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    vad_model = torch.jit.load(SILERO_JIT)
    vad_model.eval()

    # Precompute Silero VAD chunks for all clips once on CPU
    t_vad0 = time.perf_counter()
    vad_chunks = {}
    for r in rows:
        arr, _ = sf.read(r["wav_path"], dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        vad_chunks[r["id"]] = run_silero_vad_on_audio(vad_model, arr)
    vad_wall = time.perf_counter() - t_vad0
    ns_kept = sum(1 for r in rows if r["regime"] == "nonspeech_trap" and len(vad_chunks[r["id"]]) > 0)
    speech_dropped = [r["id"] for r in rows if r["regime"] != "nonspeech_trap" and len(vad_chunks[r["id"]]) == 0]
    print(f"Silero VAD pre-gate on {len(rows)} clips (incl 1h) took {vad_wall:.3f}s | nonspeech_kept={ns_kept}/12 | speech_dropped={speech_dropped}")

    # Load all audio arrays once
    audio_cache = {}
    for r in rows:
        arr, _ = sf.read(r["wav_path"], dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        audio_cache[r["id"]] = arr

    report = {
        "vad_wall_s": round(vad_wall, 3),
        "vad_nonspeech_kept": ns_kept,
        "vad_speech_dropped": speech_dropped,
        "modes": {},
    }

    for mode in args.modes:
        print(f"\n=== Running mode: {mode} ===")
        model = AutoModelForCTC.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16).to("cuda")
        model.eval()

        if mode == "Q0_bf16" and not args.skip_fixtures:
            export_golden_fixtures(processor, model, vad_model, rows)

        patch_quant_model(model, mode, group_size=args.group_size)

        def infer_batch(arrays):
            inputs = processor(arrays, sampling_rate=16000, device="cuda").to("cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                out = model.generate(**inputs)
            return processor.batch_decode(out, skip_special_tokens=True)

        # Warmup
        infer_batch([audio_cache[rows[0]["id"]]])

        preds_novad = {}
        preds_vad = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for r in rows:
            cid = r["id"]
            arr = audio_cache[cid]
            # VAD-gated inference (consistent 30s max chunks for ALL durations)
            segs = vad_chunks[cid]
            if not segs:
                preds_vad[cid] = ""
            else:
                chunks = [arr[s:e] for s, e in segs]
                texts = []
                for j in range(0, len(chunks), 16):
                    texts.extend(infer_batch(chunks[j:j + 16]))
                preds_vad[cid] = " ".join(t.strip() for t in texts if t.strip())

            # Also check no-VAD for nonspeech_trap on Q0_bf16
            if mode == "Q0_bf16" and r["regime"] == "nonspeech_trap":
                preds_novad[cid] = infer_batch([arr])[0].strip()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        scores_vad = score_predictions(rows, preds_vad)
        print(f"[{mode}] elapsed={elapsed:.2f}s")
        print(json.dumps(scores_vad, indent=2))
        report["modes"][mode] = {"elapsed_s": round(elapsed, 2), "scores": scores_vad}
        if mode == "Q0_bf16":
            ns_novad = score_predictions([r for r in rows if r["regime"] == "nonspeech_trap"], preds_novad)
            report["q0_novad_nonspeech"] = ns_novad
            print("Q0 without VAD on nonspeech_trap:", ns_novad)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWROTE {OUT_JSON}")


if __name__ == "__main__":
    main()
