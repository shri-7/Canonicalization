"""Kaggle Free-GPU Sidecar Worker for Knowledge Canon (Option A).

Serves:
  - GET  /health               -> GPU telemetry & loaded model info
  - POST /embed                -> CUDA-accelerated 384-d all-MiniLM-L6-v2 embeddings
  - POST /v1/chat/completions  -> Optional local GPU LLM (set CANON_ENABLE_LLM=1)
"""
import os
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

from flask import Flask, abort, jsonify, request
import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

EMBED_MODEL_ID = os.environ.get("CANON_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL_ID = os.environ.get("CANON_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
ENABLE_LLM = os.environ.get("CANON_ENABLE_LLM", "0") == "1"
API_TOKEN = os.environ.get("CANON_GPU_TOKEN", "").strip()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START_TIME = time.time()

print(f"[kaggle_worker] Loading embedder {EMBED_MODEL_ID} on {DEVICE}...")
_EMB_TOK = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
_EMB_MOD = AutoModel.from_pretrained(EMBED_MODEL_ID).to(DEVICE)
if DEVICE == "cuda":
    _EMB_MOD = _EMB_MOD.half()
_EMB_MOD.eval()

_LLM_TOK = None
_LLM_MOD = None
if ENABLE_LLM:
    print(f"[kaggle_worker] Loading GPU LLM {LLM_MODEL_ID}...")
    _LLM_TOK = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    _LLM_MOD = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_ID,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    _LLM_MOD.eval()

app = Flask(__name__)


def _check_auth():
    if not API_TOKEN:
        return
    auth = request.headers.get("Authorization", "")
    if auth != f"Bearer {API_TOKEN}":
        abort(401)


@app.get("/health")
def health():
    gpu_name = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    return jsonify({
        "status": "ok",
        "device": DEVICE,
        "gpu": gpu_name,
        "embed_model": EMBED_MODEL_ID,
        "dims": 384,
        "llm_enabled": ENABLE_LLM,
        "llm_model": LLM_MODEL_ID if ENABLE_LLM else None,
        "uptime_sec": round(time.time() - START_TIME, 1),
    })


@app.post("/embed")
def embed():
    _check_auth()
    payload = request.get_json(silent=True) or {}
    texts = payload.get("texts") or []
    if not isinstance(texts, list):
        abort(400)
    if not texts:
        return jsonify({"embeddings": [], "model": EMBED_MODEL_ID, "dims": 384, "device": DEVICE})

    clean_texts = [str(t) for t in texts]
    chunks = []
    batch_size = 256 if DEVICE == "cuda" else 32
    with torch.no_grad():
        for start in range(0, len(clean_texts), batch_size):
            batch = clean_texts[start:start + batch_size]
            enc = _EMB_TOK(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
                return_overflowing_tokens=True,
            ).to(DEVICE)
            owners = enc.pop("overflow_to_sample_mapping")
            pooled = torch.zeros((len(batch), 384), device=DEVICE)
            for offset in range(0, len(owners), batch_size):
                windows = {k: v[offset:offset+batch_size] for k,v in enc.items()}
                out = _EMB_MOD(**windows).last_hidden_state.float()
                mask = windows["attention_mask"].unsqueeze(-1).float()
                pooled.index_add_(0, owners[offset:offset+batch_size], (out * mask).sum(dim=1))
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            chunks.append(normed.cpu().numpy().astype(np.float32))
    mat = np.vstack(chunks)
    return jsonify({
        "embeddings": mat.tolist(),
        "revision": getattr(_EMB_MOD.config, "_commit_hash", None),
        "preprocessing": "heading-body-windows-v2",
        "model": EMBED_MODEL_ID,
        "dims": int(mat.shape[1]),
        "count": len(clean_texts),
        "device": DEVICE,
    })


@app.post("/v1/chat/completions")
def chat_completions():
    _check_auth()
    if not ENABLE_LLM or _LLM_MOD is None or _LLM_TOK is None:
        return jsonify({"error": "LLM disabled. Launch worker with CANON_ENABLE_LLM=1."}), 503

    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages") or []
    max_tokens = max(32, min(1024, int(payload.get("max_tokens", 360))))
    prompt = _LLM_TOK.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _LLM_TOK(prompt, return_tensors="pt").to(_LLM_MOD.device)
    with torch.no_grad():
        out = _LLM_MOD.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=_LLM_TOK.eos_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    reply = _LLM_TOK.decode(gen_ids, skip_special_tokens=True).strip()
    return jsonify({
        "model": LLM_MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    app.run(host="0.0.0.0", port=port, threaded=True)
