from io import BytesIO
from tempfile import TemporaryDirectory
from unittest import TestCase

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from canon import create_app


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
        self.client.post("/sample", follow_redirects=True)
        return "/projects/2/"
