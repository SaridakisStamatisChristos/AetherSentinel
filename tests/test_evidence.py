import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from sentinel.evidence import EXPECTED, verify_manifest, verify_seeds, require


class EvidenceTests(unittest.TestCase):
    def make(self, root):
        data = b'{"value":1}'
        manifest = {}
        for name in EXPECTED:
            (root/name).write_bytes(data)
            manifest[name]=hashlib.sha256(data).hexdigest()
        (root/"evidence-sha256.json").write_text(json.dumps(manifest),encoding="utf-8")
        return manifest

    def test_complete_manifest(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            self.make(root)
            self.assertEqual(len(verify_manifest(root)),13)

    def test_corruption(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            self.make(root)
            (root/"phase9.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                verify_manifest(root)

    def test_extra_or_missing_entry(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            m=self.make(root)
            m["../outside.json"]=m.pop("phase9.json")
            (root/"evidence-sha256.json").write_text(json.dumps(m),encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_manifest(root)

    def test_seed_ledger(self):
        d={"seeds":2,"seed_offset":10,"rows":[{"seed":10},{"seed":11}]}
        verify_seeds(d,2,10)
        d["rows"][1]["seed"]=10
        with self.assertRaises(ValueError):
            verify_seeds(d,2,10)

    def test_gate_not_assert(self):
        with self.assertRaises(ValueError):
            require(False,"failed invariant")
