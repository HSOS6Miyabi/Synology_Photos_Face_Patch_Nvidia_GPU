# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from image_bundle import IMAGE, PREFIX, ensure_image, read_manifest, verified_parts, validate_manifest

IDENTITY = "sha256:" + "a" * 64
INFO = {"Id": IDENTITY, "Os": "linux", "Architecture": "amd64"}


class ImageBundleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.manifest = self.directory / "image-manifest.json"
        parts = []
        for i, data in enumerate((b"first chunk", b"second chunk")):
            name = PREFIX + "%03d" % i
            (self.directory / name).write_bytes(data)
            parts.append(dict(name=name, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.doc = dict(schema=1, image_tag=IMAGE, image_id=IDENTITY,
                        platform="linux/amd64", parts=parts)
        self.manifest.write_text(json.dumps(self.doc))

    def test_offline_import(self):
        with patch("image_bundle.image_info", side_effect=[None, INFO]), patch("image_bundle.load_parts") as load:
            self.assertEqual(ensure_image(self.manifest, self.directory), IDENTITY)
            load.assert_called_once_with([self.directory / p["name"] for p in self.doc["parts"]])

    def test_existing_image_does_not_read_parts(self):
        with patch("image_bundle.image_info", return_value=INFO), patch("image_bundle.load_parts") as load:
            self.assertEqual(ensure_image(self.manifest, self.directory / "missing"), IDENTITY)
            load.assert_not_called()

    def test_corruption_refused_before_load(self):
        path = self.directory / self.doc["parts"][0]["name"]
        path.write_bytes(b"x" * self.doc["parts"][0]["size"])
        with patch("image_bundle.image_info", return_value=None), patch("image_bundle.load_parts") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                ensure_image(self.manifest, self.directory)
            load.assert_not_called()

    def test_missing_and_truncated_parts(self):
        path = self.directory / self.doc["parts"][1]["name"]
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing image bundle part"):
            verified_parts(read_manifest(self.manifest), self.directory)
        path.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            verified_parts(read_manifest(self.manifest), self.directory)

    def test_invalid_paths_and_platform(self):
        self.doc["parts"][0]["name"] = "../outside"
        with self.assertRaises(ValueError):
            validate_manifest(self.doc)
        self.doc["parts"][0]["name"] = PREFIX + "000"
        self.doc["platform"] = "linux/arm64"
        with self.assertRaises(ValueError):
            validate_manifest(self.doc)

    def test_wrong_loaded_image_refused(self):
        with patch("image_bundle.image_info", side_effect=[None, dict(INFO, Id="sha256:" + "b"*64)]), patch("image_bundle.load_parts"):
            with self.assertRaisesRegex(ValueError, "identity"):
                ensure_image(self.manifest, self.directory)


class RegistryImageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.manifest = Path(temp.name) / "image-manifest.json"
        self.reference = "docker.io/testuser/synophoto-cuda@sha256:" + "b" * 64
        self.doc = dict(schema=2, image_id=IDENTITY, platform="linux/amd64", reference=self.reference)
        self.manifest.write_text(json.dumps(self.doc))

    def test_pull_exact_digest(self):
        with patch("image_bundle.image_info", side_effect=[None, INFO]) as inspect, patch("image_bundle.subprocess.run") as pull:
            self.assertEqual(ensure_image(self.manifest), IDENTITY)
            pull.assert_called_once_with(["docker", "pull", "--platform", "linux/amd64", self.reference], timeout=1800, check=True)
            self.assertEqual([call.args for call in inspect.call_args_list], [(IDENTITY,), (self.reference,)])

    def test_cached_image_reused(self):
        with patch("image_bundle.image_info", return_value=INFO), patch("image_bundle.subprocess.run") as pull:
            self.assertEqual(ensure_image(self.manifest), IDENTITY)
            self.assertEqual(ensure_image(self.manifest, offline=True), IDENTITY)
            pull.assert_not_called()

    def test_offline_missing_image(self):
        with patch("image_bundle.image_info", return_value=None), patch("image_bundle.subprocess.run") as pull:
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                ensure_image(self.manifest, offline=True)
            pull.assert_not_called()

    def test_invalid_reference(self):
        for reference in ("docker.io/testuser/synophoto-cuda:latest", "example.org/testuser/synophoto-cuda@" + IDENTITY):
            self.manifest.write_text(json.dumps(dict(self.doc, reference=reference)))
            with patch("image_bundle.image_info") as inspect:
                with self.assertRaises(ValueError):
                    ensure_image(self.manifest)
                inspect.assert_not_called()

    def test_wrong_pulled_image(self):
        for info in (None, dict(INFO, Id="sha256:" + "c"*64), dict(INFO, Architecture="arm64")):
            with patch("image_bundle.image_info", side_effect=[None, info]), patch("image_bundle.subprocess.run"):
                with self.assertRaises(ValueError):
                    ensure_image(self.manifest)


if __name__ == "__main__":
    unittest.main()
