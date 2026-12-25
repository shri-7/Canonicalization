"""Shared storage contract. Mutations belong inside a caller-managed transaction."""
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from flask import current_app, g


@dataclass(frozen=True)
class Passage:
    page_no: int
    heading: str
    body: str


def db():
    if "conn" not in g:
        conn = sqlite3.connect(current_app.config["DATABASE"], timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        g.conn = conn
    return g.conn


def close(_error=None):
    if conn := g.pop("conn", None):
        conn.close()


def initialize():
    conn = db()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf8"))
    with conn:
        # Old vectors have no verifiable model identity. Rebuild lazily, never relabel.
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(passage_vectors)")}
        for column in ("revision", "preprocessing"):
            if column not in columns:
                conn.execute(f"ALTER TABLE passage_vectors ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
        if not conn.execute("SELECT 1 FROM projects LIMIT 1").fetchone():
            conn.execute("INSERT INTO projects(name) VALUES ('My library')")


def add_source(conn, project_id, *, kind, title, digest, page_count, passages, uri=None, visual_only=False):
    """Return False for identical content. Inserts, index and invalidation are atomic."""
    if not passages and not visual_only:
        raise ValueError("No readable passages found.")
    cur = conn.execute(
        """INSERT INTO sources(project_id,kind,title,digest,page_count,uri)
           VALUES(?,?,?,?,?,?) ON CONFLICT(project_id,digest) DO NOTHING""",
        (project_id, kind, title, digest, page_count, uri),
    )
    if not cur.rowcount:
        return False
    conn.executemany(
        "INSERT INTO passages(source_id,position,page_no,heading,body) VALUES(?,?,?,?,?)",
        ((cur.lastrowid, i, p.page_no, p.heading, p.body) for i, p in enumerate(passages)),
    )
    conn.execute("DELETE FROM lessons WHERE project_id=?", (project_id,))
    return True


def list_sources(conn, project_id):
    return conn.execute(
        """SELECT s.*,count(DISTINCT p.page_no) AS readable,
              (SELECT count(*) FROM document_pages d WHERE d.source_id=s.id AND d.status='visual') AS visual
           FROM sources s LEFT JOIN passages p ON p.source_id=s.id
           WHERE s.project_id=? GROUP BY s.id ORDER BY s.id DESC""", (project_id,)
    ).fetchall()


def delete_source(conn, project_id, source_id):
    cur = conn.execute("DELETE FROM sources WHERE id=? AND project_id=?", (source_id, project_id))
    if cur.rowcount:
        conn.execute("DELETE FROM lessons WHERE project_id=?", (project_id,))
        return True
    return False


def save_vectors(conn, model, rows, revision, preprocessing):
    """Persist L2-normalized float32 vector bytes for passages."""
    conn.executemany(
        "INSERT OR REPLACE INTO passage_vectors(passage_id,model,dims,vector,revision,preprocessing) VALUES(?,?,?,?,?,?)",
        ((pid, model, dims, blob, revision, preprocessing) for pid, dims, blob in rows),
    )


def project_stats(conn, project_id):
    row = conn.execute(
        """SELECT count(DISTINCT s.id) AS sources,
                  count(p.id) AS passages,
                  count(pv.passage_id) AS embedded,
                  coalesce(sum(length(p.body) - length(replace(p.body, ' ', '')) + 1), 0) AS words
           FROM sources s
           LEFT JOIN passages p ON p.source_id=s.id
           LEFT JOIN passage_vectors pv ON pv.passage_id=p.id
           WHERE s.project_id=?""",
        (project_id,),
    ).fetchone()
    lessons = conn.execute("SELECT count(*) FROM lessons WHERE project_id=?", (project_id,)).fetchone()[0]
    return {
        "sources": row["sources"],
        "passages": row["passages"],
        "embedded": row["embedded"],
        "words": row["words"],
        "lessons": lessons,
    }


def save_book_summary(conn, source_id, *, executive_summary, sections_text, key_concepts, grounding_score, word_count):
    conn.execute(
        """INSERT OR REPLACE INTO book_summaries
           (source_id, executive_summary, sections_text, key_concepts, grounding_score, word_count)
           VALUES (?,?,?,?,?,?)""",
        (source_id, executive_summary, sections_text, key_concepts, grounding_score, word_count),
    )


def get_book_summary(conn, project_id, source_id):
    return conn.execute(
        """SELECT bs.*, s.title, s.kind, s.uri, s.page_count
           FROM book_summaries bs
           JOIN sources s ON s.id = bs.source_id
           WHERE s.project_id = ? AND s.id = ?""",
        (project_id, source_id),
    ).fetchone()


def list_book_summaries(conn, project_id):
    return conn.execute(
        """SELECT bs.*, s.title, s.kind, s.uri, s.page_count
           FROM book_summaries bs
           JOIN sources s ON s.id = bs.source_id
           WHERE s.project_id = ?
           ORDER BY s.id""",
        (project_id,),
    ).fetchall()
