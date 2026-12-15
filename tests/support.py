from hashlib import sha256
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest import TestCase

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from canon import create_app, curriculum
from canon.db import Passage, add_source, db
from canon.embeddings import ensure_project_vectors


def make_pdf(*pages):
    """Return an in-memory test PDF. Use empty strings for blank pages."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=600, height=800)
        if not text:
            continue
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        commands = " ".join(f"<{line.encode('ascii').hex()}> Tj T*" for line in text.splitlines())
        stream.set_data(f"BT /F1 12 Tf 16 TL 40 750 Td {commands} ET".encode())
        page[NameObject("/Contents")] = stream
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


class Workspace(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = dict(DATABASE=folder.name + "/test.sqlite3", TESTING=True)
        self.app = create_app(self.config)
        self.client = self.app.test_client()

    def sample(self):
        books = {
            "Study strategies": [
                ("Retrieval practice", "Close the textbook and recall its main argument. Check the answer against the source."),
                ("Spacing", "Spread study sessions across several days. Return to difficult questions more often."),
            ],
            "Memory workshop": [
                ("Retrieval practice", "A short self-test reveals gaps in memory. Use feedback to correct mistakes."),
                ("Interleaving", "Alternate between different kinds of problems to practise choosing a method."),
            ],
        }
        with self.app.app_context(), db() as conn:
            pid = conn.execute("INSERT INTO projects(name) VALUES('Learning & memory')").lastrowid
            for title, items in books.items():
                add_source(conn, pid, kind="sample", title=title, digest=sha256(title.encode()).hexdigest(),
                           page_count=len(items), passages=[Passage(i,h,b) for i,(h,b) in enumerate(items,1)])
            ensure_project_vectors(conn, pid)
            curriculum.build(conn, pid)
        return f"/library/{pid}/"
