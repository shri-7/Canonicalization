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
        if not conn.execute("SELECT 1 FROM projects LIMIT 1").fetchone():
            conn.execute("INSERT INTO projects(name) VALUES ('My first project')")


def add_source(conn, project_id, *, kind, title, digest, page_count, passages, uri=None):
    """Return False for identical content. Inserts, index and invalidation are atomic."""
    if not passages:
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
        """SELECT s.*,count(p.id) AS chunks,count(DISTINCT p.page_no) AS readable
           FROM sources s JOIN passages p ON p.source_id=s.id
           WHERE s.project_id=? GROUP BY s.id ORDER BY s.id DESC""", (project_id,)
    ).fetchall()
