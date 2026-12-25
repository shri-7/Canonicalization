"""Local neural + fast-hash semantic embeddings backed by SQLite BLOBs and NumPy."""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from contextlib import nullcontext
from hashlib import blake2b
from threading import Lock

import numpy as np
from flask import current_app, g, has_app_context, has_request_context, request

from .db import save_vectors

MODEL_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_HASH = "hash-384"
DIMS = 384
TOKEN_RE = re.compile(r"[^\W_]{2,}")

_MODEL_LOCK = Lock()
_MINILM = None
_MINILM_FAILED = False
PREPROCESSING = "heading-body-windows-v2"


class Unavailable(RuntimeError):
    """The requested vector space cannot be produced."""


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
    # Only a configured search request can send text. Imports and books stay local.
    if not has_request_context() or (request.endpoint or "").split(".")[-1] not in {"find", "api_search"}:
        return ""
    if not os.getenv("CANON_EMBED_REVISION") or os.environ.get("CANON_ALLOW_REMOTE_INDEX") != "1":
        return ""
    raw = os.environ.get("CANON_EMBED_URL", "").strip()
    if not raw:
        return ""
    base = raw.rstrip("/")
    return base if base.endswith("/embed") else base + "/embed"


def _remote_embed(texts, url, model_name, token="", batch_size=256, timeout=30, revision=None):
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
            batch = texts[start : start + batch_size]
            body = json.dumps({"texts": batch, "model": model_name}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read(32 * 1024 * 1024).decode("utf-8"))
            if not isinstance(data, dict) or data.get("model", model_name) != model_name:
                return None
            if revision and (
                data.get("revision") != revision
                or data.get("model") != model_name
                or data.get("preprocessing") != PREPROCESSING
            ):
                return None
            arr = np.asarray(data.get("embeddings") or [], dtype=np.float32)
            if arr.shape != (len(batch), DIMS) or not np.isfinite(arr).all():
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
    if backend == "hash" or (has_app_context() and g.get("hash_fallback")):
        return MODEL_HASH
    if remote_embed_url():
        return MODEL_MINILM
    bundle = _load_minilm()
    if bundle is not None and getattr(getattr(bundle[2], "config", None), "_commit_hash", None):
        return MODEL_MINILM
    return MODEL_HASH


def compute_backend_label():
    """Human-readable label describing active embedding execution device."""
    model = active_model_name()
    if model == MODEL_HASH:
        return "Local Hash Proxy"
    if remote_embed_url():
        return "Remote MiniLM"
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
                tg = "#" + tok[k : k + 3]
                ht = int.from_bytes(blake2b(tg.encode("utf-8"), digest_size=8).digest(), "little")
                vec[ht % DIMS] += 1.0 if (ht & 1) else -1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
    return out


def model_revision(model):
    if model == MODEL_HASH:
        return "blake2b-ngrams-v1"
    if model != MODEL_MINILM:
        raise Unavailable("Unsupported embedding model")
    if remote_embed_url():
        revision = os.environ.get("CANON_EMBED_REVISION", "")
        if not revision:
            raise Unavailable("Missing remote revision")
        return "remote-" + revision
    bundle = _load_minilm()
    if bundle is None:
        raise Unavailable("MiniLM unavailable")
    revision = getattr(bundle[2].config, "_commit_hash", None)
    if not revision:
        raise Unavailable("Cannot verify local MiniLM revision")
    return "local-" + revision


def _batch_size():
    try:
        return max(1, min(256, int(os.getenv("CANON_BATCH_SIZE", "32"))))
    except ValueError:
        return 32


def embed_texts(texts, model_name=None):
    """Never substitute another vector space inside a batch."""
    target = model_name or active_model_name()
    if not texts or target == MODEL_HASH:
        return _hash_embed(texts)
    revision = model_revision(target)
    if url := remote_embed_url():
        result = _remote_embed(
            texts,
            url,
            target,
            token=os.getenv("CANON_GPU_TOKEN", ""),
            batch_size=_batch_size(),
            revision=revision.removeprefix("remote-"),
        )
        if result is None:
            raise Unavailable("Remote MiniLM failed verification")
        return result
    torch, tokenizer, encoder, device = _load_minilm()
    size = _batch_size()
    result = np.zeros((len(texts), DIMS), dtype=np.float32)
    try:
        with torch.no_grad():
            for start in range(0, len(texts), size):
                enc = tokenizer(
                    texts[start : start + size],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_overflowing_tokens=True,
                    return_tensors="pt",
                )
                owners = enc.pop("overflow_to_sample_mapping").numpy()
                for offset in range(0, len(owners), size):
                    batch = {k: v[offset : offset + size].to(device) for k, v in enc.items()}
                    states = encoder(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    sums = (states * mask).sum(dim=1).cpu().numpy()
                    np.add.at(result, start + owners[offset : offset + size], sums)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise Unavailable("Invalid neural output")
        return result / norms
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise Unavailable("MiniLM inference failed") from exc


def _index(conn, project_id, model, batch_limit):
    revision = model_revision(model)
    cursor = conn.execute(
        """SELECT p.id, p.heading, p.body FROM passages p
           JOIN sources s ON s.id=p.source_id
           LEFT JOIN passage_vectors v ON v.passage_id=p.id
           WHERE s.project_id=? AND (v.passage_id IS NULL OR v.model<>? OR v.dims<>?
             OR length(v.vector)<>? OR v.revision<>? OR v.preprocessing<>?)
           ORDER BY p.id""",
        (project_id, model, DIMS, DIMS * 4, revision, PREPROCESSING),
    )
    total = 0
    while rows := cursor.fetchmany(max(1, min(batch_limit, _batch_size()))):
        mat = embed_texts([r["heading"] + ". " + r["body"] for r in rows], model)
        if mat.shape != (len(rows), DIMS) or not np.isfinite(mat).all():
            raise Unavailable("Incompatible batch")
        save_vectors(
            conn,
            model,
            [(r["id"], DIMS, v.astype(np.float32).tobytes()) for r, v in zip(rows, mat)],
            revision,
            PREPROCESSING,
        )
        total += len(rows)
    return total


def _fallback():
    if has_app_context():
        g.hash_fallback = True
    return MODEL_HASH


def ensure_project_vectors(conn, project_id, model_name=None, batch_limit=500):
    """batch_limit bounds memory, never library coverage. Caller owns the transaction."""
    model = model_name or active_model_name()
    try:
        return _index(conn, project_id, model, batch_limit)
    except Unavailable:
        if model == MODEL_HASH:
            raise
        # Rebuild every incompatible row, including any earlier successful neural batches.
        return _index(conn, project_id, _fallback(), batch_limit)


def _matrix(conn, project_id, query=None):
    model = active_model_name()
    with nullcontext() if conn.in_transaction else conn:
        for attempt in range(2):
            try:
                q = embed_texts([query], model)[0] if query else None
                _index(conn, project_id, model, _batch_size())
                break
            except Unavailable:
                if attempt or model == MODEL_HASH:
                    raise
                model = _fallback()
        rows = conn.execute(
            """SELECT v.passage_id,v.vector FROM passage_vectors v
               JOIN passages p ON p.id=v.passage_id JOIN sources s ON s.id=p.source_id
               WHERE s.project_id=? AND v.model=? AND v.revision=? AND v.preprocessing=?
               ORDER BY v.passage_id""",
            (project_id, model, model_revision(model), PREPROCESSING),
        ).fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(-1, DIMS)
        if not np.isfinite(mat).all():
            conn.executemany(
                "DELETE FROM passage_vectors WHERE passage_id=?",
                [(int(i),) for i in ids[~np.isfinite(mat).all(axis=1)]],
            )
            return _matrix(conn, project_id, query)
        return ids, mat, q


def semantic_search(conn, project_id, query, top_k=36, *, lesson_id=None, kind=None):
    if not query.strip() or top_k <= 0:
        return []
    ids, mat, qvec = _matrix(conn, project_id, query)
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
            clauses.append(
                "EXISTS (SELECT 1 FROM evidence e JOIN lessons l ON e.lesson_id=l.id "
                "WHERE e.passage_id=p.id AND l.id=? AND l.project_id=s.project_id)"
            )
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

    order = np.argsort(-scores, kind="stable")[:top_k]
    return [(int(ids[i]), float(scores[i])) for i in order]


def project_passage_vectors(conn, project_id):
    ids, mat, _ = _matrix(conn, project_id)
    return {int(ids[i]): mat[i] for i in range(len(ids))}
