import json
import tempfile
import unittest
from pathlib import Path

from release import REQUIRED, build


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in REQUIRED:
            (self.root / name).write_bytes(b"sample")
        build(self.root, False)

    def test_inventory_tracks_new_files_and_content(self):
        worker = self.root / "offline.js"
        before = worker.read_bytes()
        module = self.root / "story.mjs"
        module.write_bytes(b"first")
        with self.assertRaisesRegex(ValueError, "stale"):
            build(self.root, True)
        self.assertEqual(worker.read_bytes(), before)
        build(self.root, False)
        manifest = json.loads((self.root / "release.json").read_bytes())
        self.assertIn(module.name, manifest["offline"])
        self.assertIn(module.name, worker.read_text())
        first = worker.read_bytes()
        module.write_bytes(b"second")
        build(self.root, False)
        self.assertNotEqual(first, worker.read_bytes())
        build(self.root, True)

    def test_missing_model_or_empty_module_blocks_release(self):
        (self.root / "model.litq8").unlink()
        with self.assertRaisesRegex(ValueError, "model.litq8"):
            build(self.root, False)
        (self.root / "model.litq8").touch()
        with self.assertRaisesRegex(ValueError, "empty"):
            build(self.root, False)

    def test_edited_worker_fails_without_writing(self):
        worker = self.root / "offline.js"
        worker.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "stale offline"):
            build(self.root, True)
        self.assertEqual(worker.read_bytes(), b"edited")


if __name__ == "__main__":
    unittest.main()
