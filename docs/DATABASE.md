# Database guide

The app creates **instance/canon.sqlite3** on the first run. SQLite is an embedded relational DB with transactions, foreign keys, uniqueness constraints and full-text search. A student working locally needs no database server. GitHub handles team collaboration on code. Database contents do not sync across machines.

[DDL](../canon/schema.sql) · [Connection and writes](../canon/db.py)

```mermaid
erDiagram
  projects ||--o{ sources : contains
  sources ||--o{ passages : contains
  projects ||--o{ lessons : organizes
  passages ||--o{ evidence : supports
  lessons ||--|{ evidence : cites
  passages ||--|| passage_index : indexes
```

| Relation | Role and constraints |
|---|---|
| projects | Integer primary key, name, timestamp. Scope queries by project id. |
| sources | Project FK, type, title, digest, page count, optional URL. Unique digest per project. No PDF binaries. |
| passages | Source FK, position, physical page starting at 1, heading and text. Unique source and position. |
| passage_index | Derived FTS5 search index keyed by passage id. Triggers synchronize inserts, updates and deletes. |
| lessons | Project FK and sequence. Unique position in each project. |
| evidence | Many-to-many join. Composite primary key prevents repeated lesson/passage pairs. An insert trigger rejects links between projects. |

One connection per request. Foreign keys are enabled on every connection. WAL permits readers during writes. An upload writes the source and passages together in a transaction. New sources invalidate the project's derived lessons. Rebuild to refresh them. The application uses only relational records for persistence. The optional model request uses JSON on the wire.

**Privacy** — Text is stored in plaintext locally. Use trusted files and your own device. Copying only the main DB file during writes can lose data. Use SQLite backup or close the app before backup. Never push the DB, WAL or uploads.

## Show the examiner

Open the file with DB Browser for SQLite or run `sqlite3 -readonly instance/canon.sqlite3` from the repository root. Load the sample once. Run:

```sql
SELECT p.id,p.name,s.title,s.page_count,count(b.id) AS passages
FROM projects p JOIN sources s ON s.project_id=p.id
JOIN passages b ON b.source_id=s.id GROUP BY p.id,s.id;

SELECT l.title,s.title,b.page_no
FROM lessons l JOIN evidence e ON e.lesson_id=l.id
JOIN passages b ON b.id=e.passage_id JOIN sources s ON s.id=b.source_id
WHERE l.title='Retrieval practice' ORDER BY l.id,s.id;

SELECT s.title,p.page_no,bm25(passage_index) AS rank
FROM passage_index JOIN passages p ON p.id=passage_index.rowid
JOIN sources s ON s.id=p.source_id
WHERE passage_index MATCH 'retrieval' ORDER BY rank;

PRAGMA foreign_key_check;
PRAGMA integrity_check;
```

The sample's shared lesson cites two distinct sources. A healthy foreign key check returns no rows and integrity check returns ok. For application queries always filter on the active project. The examples above intentionally inspect all local projects.
