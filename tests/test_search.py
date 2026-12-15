from unittest.mock import patch

from canon.db import db
from canon.search import retrieve
from tests.support import Workspace


class SearchTests(Workspace):
    def test_search_and_isolation(self):
        self.sample()
        with self.app.app_context():
            self.assertFalse(retrieve(db(), 1, "memory"))
            hits = retrieve(db(), 2, 'retrieval " *')
            self.assertGreaterEqual(len(hits), 2)
            self.assertFalse(retrieve(db(), 2, "!!"))

    @patch("canon.generation.http.client.HTTPConnection")
    def test_model_is_optional(self, client):
        path = self.sample() + "search"
        result = self.client.get(path + "?q=retrieval")
        self.assertIn(b"Study strategies", result.data)
        client.assert_not_called()
        client.return_value.request.side_effect = ConnectionRefusedError()
        result = self.client.post(path, data={"q": "retrieval", "generate": "1"})
        self.assertIn(b"Local model unavailable", result.data)
        self.assertIn(b"Memory workshop", result.data)
