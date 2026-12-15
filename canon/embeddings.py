"""Local neural + fast-hash semantic embeddings backed by SQLite BLOBs and NumPy."""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from functools import lru_cache
from hashlib import blake2b
from threading import Lock

import numpy as np
from flask import current_app, has_app_context

from .db import save_vectors

MODEL_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_HASH = "hash-384"
DIMS = 384
TOKEN_RE = re.compile(r"[^\W_]{2,}")

_MODEL_LOCK = Lock()
_MINILM = None
_MINILM_FAILED = False
_PROJECT_CACHE = {}
_CACHE_LOCK = Lock()


def _requested_backend():
    override = os.environ.get("CANON_EMBEDDER", "").strip().lower()
    if override in {"minilm", "hash", "fast"}:
        return "hash" if override == "fast" else override
    if has_app_context() and current_app.config.get("TESTING"):
        return "hash"
    return "auto"


def remote_embed_url():
    """Return normalized remote /embed URL when CANON_EMBED_URL is set (and not in TESTING hash mode)."""
    if has_app_context() and current_app.config.get("TESTING"):
        return ""
    if os.environ.get("CANON_EMBEDDER", "").strip().lower() in {"hash", "fast"}:
        return ""
    raw = os.environ.get("CANON_EMBED_URL", "").strip()
    if not raw:
        return ""
    base = raw.rstrip("/")
    return base if base.endswith("/embed") else base + "/embed"


def _remote_embed(texts, url, model_name, token="", batch_size=256, timeout=30):
    """Send batched texts to a remote GPU /embed endpoint, returning float32 (N, DIMS) or None."""
    if not texts or not url:
        return None
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "ngrok-skip-browser-warning": "1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    chunks = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            body = json.dumps({"texts": batch, "model": model_name}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read(32 * 1024 * 1024).decode("utf-8"))
            arr = np.asarray(data.get("embeddings") or [], dtype=np.float32)
            if arr.shape != (len(batch), DIMS):
                return None
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = np.divide(arr, np.where(norms > 0, norms, 1.0), out=arr)
            chunks.append(arr)
        return np.vstack(chunks) if chunks else np.zeros((0, DIMS), dtype=np.float32)
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, ValueError, TypeError, KeyError):
        return None


def _load_minilm():
    global _MINILM, _MINILM_FAILED
    if _MINILM is not None:
        return _MINILM
    if _MINILM_FAILED:
        return None
    with _MODEL_LOCK:
        if _MINILM is not None:
            return _MINILM
        if _MINILM_FAILED:
            return None
        try:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_TORCH", "1")
            sys.modules.setdefault("tensorflow", None)
            sys.modules.setdefault("torchvision", None)
            import torch
            from transformers import AutoModel, AutoTokenizer

            allow_dl = os.environ.get("CANON_ALLOW_HF_DOWNLOAD") == "1"
            tok = AutoTokenizer.from_pretrained(MODEL_MINILM, local_files_only=not allow_dl)
            mod = AutoModel.from_pretrained(MODEL_MINILM, local_files_only=not allow_dl)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            mod.to(device)
            mod.eval()
            _MINILM = (torch, tok, mod, device)
            return _MINILM
        except Exception:
            _MINILM_FAILED = True
            return None


def active_model_name():
    backend = _requested_backend()
    if backend == "hash":
        return MODEL_HASH
    if remote_embed_url():
        return MODEL_MINILM
    if _load_minilm() is not None:
        return MODEL_MINILM
    return MODEL_HASH


def compute_backend_label():
    """Human-readable label describing active embedding execution device."""
    model = active_model_name()
    if model == MODEL_HASH:
        return "Local Hash Proxy"
    if remote_embed_url():
        return "Kaggle Remote GPU"
    bundle = _load_minilm()
    if bundle is not None and len(bundle) >= 4 and bundle[3] == "cuda":
        return "Local CUDA GPU"
    return "Local CPU (MiniLM)"


def _hash_embed(texts):
    """Fast deterministic 384-d signed feature-hashed semantic proxy (offline & zero-dependency)."""
    out = np.zeros((len(texts), DIMS), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = TOKEN_RE.findall(text.casefold())
        if not tokens:
            continue
        vec = out[row_idx]
        # Weight full words, adjacent bigrams, and character trigrams.
        for i, tok in enumerate(tokens):
            h = int.from_bytes(blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            vec[h % DIMS] += 3.0 if (h & 1) else -3.0
            if i + 1 < len(tokens):
                bg = f"{tok}_{tokens[i + 1]}"
                hb = int.from_bytes(blake2b(bg.encode("utf-8"), digest_size=8).digest(), "little")
                vec[hb % DIMS] += 2.0 if (hb & 1) else -2.0
            for k in range(max(0, len(tok) - 2)):
                tg = "#" + tok[k:k + 3]
                ht = int.from_bytes(blake2b(tg.encode("utf-8"), digest_size=8).digest(), "little")
                vec[ht % DIMS] += 1.0 if (ht & 1) else -1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
    return out


def embed_texts(texts, model_name=None):
    """Return L2-normalized float32 NumPy array of shape (len(texts), 384)."""
    if not texts:
        return np.zeros((0, DIMS), dtype=np.float32)
    target = model_name or active_model_name()
    if target == MODEL_MINILM:
        r_url = remote_embed_url()
        if r_url:
            token = os.environ.get("CANON_GPU_TOKEN", "").strip()
            r_mat = _remote_embed(texts, r_url, target, token=token)
            if r_mat is not None:
                return r_mat
        bundle = _load_minilm()
        if bundle is not None:
            torch, tok, mod = bundle[0], bundle[1], bundle[2]
            device = bundle[3] if len(bundle) >= 4 else "cpu"
            batch_size = 128 if device == "cuda" else 32
            chunks = []
            with torch.no_grad():
                for start in range(0, len(texts), batch_size):
                    batch = texts[start:start + batch_size]
                    enc = tok(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    )
                    if device != "cpu":
                        enc = {k: v.to(device) for k, v in enc.items()}
                    out = mod(**enc).last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    chunks.append(normed.cpu().numpy().astype(np.float32))
            return np.vstack(chunks)
    return _hash_embed(texts)


@lru_cache(maxsize=256)
def embed_query(query, model_name):
    return embed_texts([query], model_name=model_name)[0]


def ensure_project_vectors(conn, project_id, model_name=None, batch_limit=500):
    """Compute and store missing passage embeddings for a project."""
    model = model_name or active_model_name()
    rows = conn.execute(
        """SELECT p.id, p.heading, p.body
           FROM passages p
           JOIN sources s ON s.id = p.source_id
           LEFT JOIN passage_vectors pv ON pv.passage_id = p.id AND pv.model = ?
           WHERE s.project_id = ? AND pv.passage_id IS NULL
           ORDER BY p.id
           LIMIT ?""",
        (model, project_id, batch_limit),
    ).fetchall()
    if not rows:
        return 0
    texts = [f"{r['heading']}. {r['body'][:1400]}" for r in rows]
    mat = embed_texts(texts, model_name=model)
    payload = [(r["id"], mat.shape[1], mat[i].tobytes()) for i, r in enumerate(rows)]
    save_vectors(conn, model, payload)
    with _CACHE_LOCK:
        _PROJECT_CACHE.pop(project_id, None)
    return len(rows)


def _project_matrix(conn, project_id, model):
    db_path = conn.execute("PRAGMA database_list").fetchone()[2] or ""
    sig_row = conn.execute(
        """SELECT count(pv.passage_id) AS cnt, coalesce(max(pv.passage_id), 0) AS mx
           FROM passage_vectors pv
           JOIN passages p ON p.id = pv.passage_id
           JOIN sources s ON s.id = p.source_id
           WHERE s.project_id = ? AND pv.model = ?""",
        (project_id, model),
    ).fetchone()
    sig = (db_path, model, sig_row["cnt"], sig_row["mx"])
    with _CACHE_LOCK:
        cached = _PROJECT_CACHE.get(project_id)
        if cached and cached[0] == sig:
            return cached[1], cached[2]

    rows = conn.execute(
        """SELECT pv.passage_id, pv.vector, pv.dims
           FROM passage_vectors pv
           JOIN passages p ON p.id = pv.passage_id
           JOIN sources s ON s.id = p.source_id
           WHERE s.project_id = ? AND pv.model = ?
           ORDER BY pv.passage_id""",
        (project_id, model),
    ).fetchall()
    if not rows:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, DIMS), dtype=np.float32)
    ids = np.array([r["passage_id"] for r in rows], dtype=np.int64)
    dims = rows[0]["dims"]
    mat = np.frombuffer(b"".join(r["vector"] for r in rows), dtype=np.float32).reshape(len(rows), dims).copy()
    with _CACHE_LOCK:
        _PROJECT_CACHE[project_id] = (sig, ids, mat)
    return ids, mat


def semantic_search(conn, project_id, query, top_k=36, *, lesson_id=None, kind=None):
    """Return [(passage_id, cosine_similarity), ...] ordered descending."""
    if not query.strip() or top_k <= 0:
        return []
    model = active_model_name()
    # Ensure vectors exist; use an explicit transaction only if not already inside one.
    if conn.in_transaction:
        ensure_project_vectors(conn, project_id, model_name=model, batch_limit=256)
    else:
        with conn:
            ensure_project_vectors(conn, project_id, model_name=model, batch_limit=256)

    ids, mat = _project_matrix(conn, project_id, model)
    if len(ids) == 0:
        return []

    qvec = embed_query(query[:400], model)
    scores = mat @ qvec

    allowed = None
    if lesson_id is not None or kind in ("book", "sample", "web"):
        clauses = ["s.project_id = ?"]
        params = [project_id]
        if kind in ("book", "sample", "web"):
            if kind == "book":
                clauses.append("s.kind IN ('book','sample')")
            else:
                clauses.append("s.kind = ?")
                params.append(kind)
        if lesson_id is not None:
            clauses.append("EXISTS (SELECT 1 FROM evidence e JOIN lessons l ON e.lesson_id=l.id "
                           "WHERE e.passage_id=p.id AND l.id=? AND l.project_id=s.project_id)")
            params.append(lesson_id)
        rows = conn.execute(
            f"SELECT p.id FROM passages p JOIN sources s ON s.id=p.source_id WHERE {' AND '.join(clauses)}",
            params,
        ).fetchall()
        allowed = {r["id"] for r in rows}
        if not allowed:
            return []

    if allowed is not None:
        mask = np.fromiter((int(pid) in allowed for pid in ids), dtype=bool, count=len(ids))
        ids = ids[mask]
        scores = scores[mask]
        if len(ids) == 0:
            return []

    k = min(top_k, len(scores))
    if k == len(scores):
        order = np.argsort(-scores, kind="mergesort")
    else:
        part = np.argpartition(-scores, k - 1)[:k]
        order = part[np.argsort(-scores[part], kind="mergesort")]
    return [(int(ids[i]), float(scores[i])) for i in order]


def project_passage_vectors(conn, project_id):
    """Return {passage_id: float32_vector} for all passages in a project."""
    model = active_model_name()
    if conn.in_transaction:
        ensure_project_vectors(conn, project_id, model_name=model, batch_limit=1000)
    else:
        with conn:
            ensure_project_vectors(conn, project_id, model_name=model, batch_limit=1000)
    ids, mat = _project_matrix(conn, project_id, model)
    return {int(ids[i]): mat[i] for i in range(len(ids))}
