import json, sys, torch, soundfile as sf
from transformers import AutoModelForCTC, AutoProcessor
sys.path.insert(0, "/workspace/granite-stt-l4/harness")
import ref_verify as rv

model_dir = rv.MODEL_DIR
proc = AutoProcessor.from_pretrained(model_dir)
manifest = [json.loads(l) for l in rv.MANIFEST.read_text().splitlines() if l.strip()]
vad_model = torch.jit.load(rv.SILERO_JIT, map_location="cpu").eval()

cached = []
for row in manifest:
    if row["regime"] not in ("clean_en", "noisy_en", "jargon_en", "multilingual_check", "longform_1h"):
        continue
    arr, _ = sf.read(row["wav_path"], dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if row["regime"] == "longform_1h":
        segs = [(i, min(len(arr), i + 30 * 16000)) for i in range(0, len(arr), 30 * 16000)]
    else:
        segs = rv.run_silero_vad_on_audio(vad_model, arr, 16000)
    chunks = [arr[s:e] for s, e in segs if e - s >= 640]
    cached.append((row, chunks))

for gs in [64, 32]:
    m = AutoModelForCTC.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    rv.patch_quant_model(m, "Q2_fp8_w4a8_ffn", group_size=gs)
    preds = {}
    for row, chunks in cached:
        if not chunks:
            preds[row["id"]] = ""
            continue
        outs = []
        for i in range(0, len(chunks), 8):
            inp = proc(chunks[i:i+8], sampling_rate=16000, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                logits = m(**inp).logits
                ids = logits.argmax(dim=-1).cpu()
            for j in range(ids.shape[0]):
                u = torch.unique_consecutive(ids[j])
                u = u[u != 0]
                outs.append(proc.tokenizer.decode(u, skip_special_tokens=True))
        preds[row["id"]] = " ".join(outs).strip()
    sc = rv.score_predictions([r for r, _ in cached], preds)
    print(f"=== W4A8_FFN_g{gs} ===")
    print(json.dumps(sc, indent=2))
    del m
    torch.cuda.empty_cache()
