from tests.support import Workspace


class CurriculumTests(Workspace):
    def test_outline_and_export(self):
        path = self.sample() + "curriculum"
        self.client.post(path)
        first = self.client.get(path + ".md").data
        self.assertIn(b"Retrieval practice", first)
        self.assertIn(b"Study strategies", first)
        self.assertIn(b"Memory workshop", first)
        self.assertIn(b"p. 1", first)
        self.client.post(path)
        self.assertEqual(first, self.client.get(path + ".md").data)
        self.assertNotIn(b"Memory workshop", self.client.get("/projects/1/curriculum.md").data)
