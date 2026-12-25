# Database guide

The app creates **instance/canon.sqlite3** on the first run. SQLite is an embedded relational DB with transactions, foreign keys, uniqueness constraints and full-text search. A student working locally needs no database server. GitHub handles team collaboration on code. Database contents do not sync across machines.

[DDL](../canon/schema.sql) · [Connection and writes](../canon/db.py)

The app creates a library automatically. The `projects` table keeps its original name so older libraries and saved links keep working. Each library has its own sources, lessons and saved books.

```mermaid
erDiagram
  projects ||--o{ sources : contains
  sources ||--o{ passages : contains
  projects ||--o{ lessons : organizes
  passages ||--o{ evidence : supports
  lessons ||--|{ evidence : cites
  passages ||--|| passage_index : indexes
  projects ||--o{ editions : stores
  editions ||--o{ edition_sources : includes
  sources ||--o{ edition_sources : supplies
  editions ||--o{ edition_points : selects
  passages ||--o{ edition_points : grounds
```

| Relation | Role and constraints |
|---|---|
| projects | Integer primary key, name, timestamp. Scope queries by project id. |
| sources | Project FK, type, title, digest, page count, optional URL. Unique digest per project. No PDF binaries. |
| passages | Source FK, position, physical page starting at 1, heading and text. Unique source and position. |
| passage_index | Derived FTS5 search index keyed by passage id. Triggers synchronize inserts, updates and deletes. |
| lessons | Project FK and sequence. Unique position in each project. |
| evidence | Many-to-many join. Composite primary key prevents repeated lesson/passage pairs. An insert trigger rejects links between projects. |
| editions | Tracks each saved book or summary and its processing state. |
| edition_sources | Records selected sources. Deleting a source removes any editions that use it. |
| edition_points | Identifies excerpts by passage and character offsets for each chapter. |

One connection per request. Foreign keys are enabled on every connection. WAL permits readers during writes. An upload writes the source and passages together in a transaction. New sources invalidate the project's derived lessons. Rebuild to refresh them. The application uses only relational records for persistence. The optional model request uses JSON on the wire.

**Privacy** — Text is stored in plaintext locally. Use trusted files and your own device. Copying only the main DB file during writes can lose data. Use SQLite backup or close the app before backup. Never push the DB, WAL or uploads.

## Unified textbook storage

The [textbook architecture](TEXTBOOK_ARCHITECTURE.md) describes page records, original and normalized blocks, rendered crops, chapter decisions and book jobs. These tables extend the original search and study schema. The original PDF file is not stored. The application retains local image fragments, recoverable scans and generated textbooks, including the text in them. Keep backups private.

## Inspect a local library

Import a file and build an outline. Open the database with DB Browser for SQLite or run `sqlite3 -readonly instance/canon.sqlite3` from the repository root. Replace `retrieval` with a term from your file.

```sql
SELECT p.id,p.name,s.title,s.page_count,count(b.id) AS passages
FROM projects p JOIN sources s ON s.project_id=p.id
JOIN passages b ON b.source_id=s.id GROUP BY p.id,s.id;

SELECT l.title,s.title,b.page_no
FROM lessons l JOIN evidence e ON e.lesson_id=l.id
JOIN passages b ON b.id=e.passage_id JOIN sources s ON s.id=b.source_id
ORDER BY l.id,s.id LIMIT 20;

SELECT s.title,p.page_no,bm25(passage_index) AS rank
FROM passage_index JOIN passages p ON p.id=passage_index.rowid
JOIN sources s ON s.id=p.source_id
WHERE passage_index MATCH 'retrieval' ORDER BY rank;

PRAGMA foreign_key_check;
PRAGMA integrity_check;
```

A healthy foreign key check returns no rows and the integrity check returns `ok`. Application queries must filter on the active library. These diagnostic queries inspect all local libraries.
