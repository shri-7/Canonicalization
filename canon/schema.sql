CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 80),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('book','sample','web')),
    title TEXT NOT NULL,
    uri TEXT,
    digest TEXT NOT NULL,
    page_count INTEGER NOT NULL CHECK (page_count > 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (project_id, digest),
    CHECK (kind <> 'web' OR uri LIKE 'https://%')
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    page_no INTEGER NOT NULL CHECK (page_no > 0),
    heading TEXT NOT NULL,
    body TEXT NOT NULL CHECK (length(trim(body)) > 0),
    UNIQUE(source_id, position)
);
CREATE VIRTUAL TABLE IF NOT EXISTS passage_index USING fts5(
    heading, body, content='passages', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS index_add AFTER INSERT ON passages BEGIN
    INSERT INTO passage_index(rowid, heading, body) VALUES(new.id, new.heading, new.body);
END;
CREATE TRIGGER IF NOT EXISTS index_delete AFTER DELETE ON passages BEGIN
    INSERT INTO passage_index(passage_index,rowid,heading,body)
        VALUES('delete',old.id,old.heading,old.body);
END;
CREATE TRIGGER IF NOT EXISTS index_edit AFTER UPDATE ON passages BEGIN
    INSERT INTO passage_index(passage_index,rowid,heading,body)
        VALUES('delete',old.id,old.heading,old.body);
    INSERT INTO passage_index(rowid, heading, body) VALUES(new.id, new.heading, new.body);
END;
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position > 0),
    title TEXT NOT NULL,
    UNIQUE(project_id, position)
);
CREATE TABLE IF NOT EXISTS evidence (
    lesson_id INTEGER NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    PRIMARY KEY(lesson_id, passage_id)
);
CREATE TRIGGER IF NOT EXISTS same_project BEFORE INSERT ON evidence
WHEN (SELECT project_id FROM lessons WHERE id=new.lesson_id) <>
     (SELECT s.project_id FROM sources s JOIN passages p ON p.source_id=s.id
      WHERE p.id=new.passage_id)
BEGIN
    SELECT raise(ABORT, 'Evidence must belong to the same project');
END;
CREATE INDEX IF NOT EXISTS evidence_passage ON evidence(passage_id);
CREATE INDEX IF NOT EXISTS sources_project_kind ON sources(project_id, kind);
CREATE INDEX IF NOT EXISTS passages_source_page ON passages(source_id, page_no);
CREATE TABLE IF NOT EXISTS passage_vectors (
    passage_id INTEGER PRIMARY KEY REFERENCES passages(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dims INTEGER NOT NULL CHECK (dims > 0),
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS lesson_meta (
    lesson_id INTEGER PRIMARY KEY REFERENCES lessons(id) ON DELETE CASCADE,
    summary TEXT NOT NULL DEFAULT '',
    keywords TEXT NOT NULL DEFAULT '',
    questions TEXT NOT NULL DEFAULT '',
    cluster_score REAL NOT NULL DEFAULT 1.0
);
CREATE TABLE IF NOT EXISTS book_summaries (
    source_id INTEGER PRIMARY KEY REFERENCES sources(id) ON DELETE CASCADE,
    executive_summary TEXT NOT NULL DEFAULT '',
    sections_text TEXT NOT NULL DEFAULT '',
    key_concepts TEXT NOT NULL DEFAULT '',
    grounding_score REAL NOT NULL DEFAULT 1.0,
    word_count INTEGER NOT NULL DEFAULT 0
);

-- A run pins its input sources and stores sentence offsets, never a copy of the book.
CREATE TABLE IF NOT EXISTS editions (
    id TEXT PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    mode TEXT NOT NULL CHECK(mode IN ('summary','book','experiment')),
    engine TEXT NOT NULL CHECK(engine IN ('local','kaggle')),
    state TEXT NOT NULL CHECK(state IN ('queued','running','ready','failed')),
    kernel TEXT,
    fingerprint TEXT NOT NULL,
    test_hits INTEGER,
    test_total INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS editions_project ON editions(project_id, created_at);
CREATE TABLE IF NOT EXISTS edition_sources (
    edition_id TEXT NOT NULL REFERENCES editions(id) ON DELETE CASCADE,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    PRIMARY KEY(edition_id,source_id)
);
CREATE INDEX IF NOT EXISTS edition_by_source ON edition_sources(source_id);
CREATE TRIGGER IF NOT EXISTS invalidate_edition BEFORE DELETE ON sources
BEGIN
    DELETE FROM editions WHERE id IN (SELECT edition_id FROM edition_sources WHERE source_id=OLD.id);
END;
CREATE TABLE IF NOT EXISTS edition_points (
    edition_id TEXT NOT NULL REFERENCES editions(id) ON DELETE CASCADE,
    chapter INTEGER NOT NULL,
    heading TEXT NOT NULL,
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    start_offset INTEGER NOT NULL CHECK(start_offset >= 0),
    end_offset INTEGER NOT NULL CHECK(end_offset > start_offset),
    PRIMARY KEY(edition_id,chapter,passage_id,start_offset)
);
