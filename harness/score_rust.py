#!/usr/bin/env python3
"""Score Rust granite-stt-l4 predictions against PyTorch Q0_bf16 & Q1_fp8_w8a8."""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, "/workspace/granite-stt-l4/harness")
from ref_verify import MANIFEST, score_predictions

PRED_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/granite-stt-l4/results/rust_fp8_w8a8.json")
OUT_PATH = Path(sys.argv[2] if len(sys.argv) > 2 else str(PRED_PATH).replace(".json", "_scored.json"))

manifest_rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
rust_data = json.loads(PRED_PATH.read_text())
preds_by_id = {c["id"]: c["text"] for c in rust_data["clips"]}
rust_scores = score_predictions(manifest_rows, preds_by_id)

lats = [float(c["latency_ms"]) for c in rust_data["clips"] if c["id"] != "longform_1h_000"]
lats_sorted = sorted(lats)
p50 = statistics.median(lats_sorted)
p95 = lats_sorted[min(len(lats_sorted) - 1, int(0.95 * len(lats_sorted)))]

ref = json.loads(Path("/workspace/granite-stt-l4/results/ref_ablation_report.json").read_text())
q0 = ref["modes"]["Q0_bf16"]["scores"]
q1 = ref["modes"]["Q1_fp8_w8a8"]["scores"]

print(f"\n=== SCORING {PRED_PATH.name} ===")
print(f"Backend: {rust_data.get('backend')}")
print(f"Weights VRAM: {rust_data.get('weights_vram_mib'):.1f} MiB | 1h wall: {rust_data.get('longform_1h_wall_s'):.3f}s ({rust_data.get('longform_1h_rtfx')}x RT)")
print(f"Short 216-clip end-to-end latency: p50={p50:.2f}ms, p95={p95:.2f}ms, max={max(lats_sorted):.2f}ms")
print(f"\n{'Regime/Lang':<16} {'PyTorch BF16':>12} {'PyTorch FP8':>12} {'Rust sm_89':>12} {'Delta(Rust-BF16)':>16}")
for reg in ["clean_en", "noisy_en", "ami_overlap", "youtube_messy", "jargon_en", "longform_1h"]:
    v0 = q0[reg]["wer_pct"]
    v1 = q1[reg]["wer_pct"]
    vr = rust_scores[reg]["wer_pct"]
    print(f"{reg:<16} {v0:>11.2f}% {v1:>11.2f}% {vr:>11.2f}% {vr - v0:>+15.2f}%")

print(f"{'jargon_recall':<16} {q0['jargon_en']['jargon_recall_pct']:>11.1f}% {q1['jargon_en']['jargon_recall_pct']:>11.1f}% {rust_scores['jargon_en']['jargon_recall_pct']:>11.1f}%")
print(f"{'nonspeech_trap':<16} {q0['nonspeech_trap']['hallucinated']:>9}/12 {q1['nonspeech_trap']['hallucinated']:>9}/12 {rust_scores['nonspeech_trap']['hallucinated']:>9}/12")
if rust_scores['nonspeech_trap']['hallucinated']:
    print("  nonspeech examples:", rust_scores['nonspeech_trap']['examples'])

for lang in ["en", "fr", "de", "es", "pt", "it", "ja", "zh"]:
    if lang == "en":
        continue
    k = "cer_pct" if lang in ("ja", "zh") else "wer_pct"
    v0 = q0["multilingual_check"][lang][k]
    v1 = q1["multilingual_check"][lang][k]
    vr = rust_scores["multilingual_check"][lang][k]
    print(f"{lang + (' (CER)' if k=='cer_pct' else ' (WER)'):<16} {v0:>11.2f}% {v1:>11.2f}% {vr:>11.2f}% {vr - v0:>+15.2f}%")

OUT_PATH.write_text(json.dumps({
    "summary": {
        "weights_vram_mib": rust_data.get("weights_vram_mib"),
        "longform_1h_wall_s": rust_data.get("longform_1h_wall_s"),
        "longform_1h_rtfx": rust_data.get("longform_1h_rtfx"),
        "short_p50_ms": round(p50, 2),
        "short_p95_ms": round(p95, 2),
    },
    "scores": rust_scores,
}, indent=2))
