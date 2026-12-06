# SPDX-License-Identifier: GPL-3.0-only
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from compatibility import fingerprint, is_library_name, verify_compatibility
from probe import models


def write_ir(path, name="network"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<net name="' + name + '" version="10"><layers><layer id="0" type="Parameter" />'
                    '</layers><edges/></net>')
    path.with_suffix(".bin").write_bytes(b"original weights")
    return path


class PackageCompatibility(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "photos"
        self.lib = self.root / "usr/lib"
        self.lib.mkdir(parents=True)
        for name in ("libsynophoto-plugin-model.so.2.4", "libinference_engine.so",
                     "libinference_engine_c_api.so", "libcpu_backend.so.7"):
            (self.lib / name).write_bytes(b"original library")
        (self.lib / "plugins.xml").write_text('<ie><plugins><plugin name="CPU" location="libcpu_backend.so.7"/>'
                                             '</plugins></ie>')
        self.network = write_ir(self.root / "models/renamed/recognition.xml")

    def test_new_model_paths_and_optional_platform(self):
        metadata = self.root / "models/metadata.xml"
        metadata.write_text("<index/>")
        metadata.with_suffix(".bin").touch()
        intel = write_ir(self.root / "models/devices/PNet_gpu.xml")
        intel.with_suffix(".bin").unlink()
        self.assertEqual(models(self.root / "models"), [self.network])
        files = fingerprint(self.root)["files"]
        for name in ("models/renamed/recognition.xml", "models/renamed/recognition.bin",
                     "usr/lib/libsynophoto-plugin-model.so.2.4", "usr/lib/libcpu_backend.so.7"):
            self.assertIn(name, files)
        self.assertFalse(any("metadata" in name or "PNet_gpu" in name for name in files))

    def test_versioned_filenames_and_aliases(self):
        self.assertFalse(is_library_name("model.so.3.bak", "model.so"))
        self.assertFalse(is_library_name("model_so", "model.so"))
        alias = self.lib / "libsynophoto-plugin-model.so"
        alias.symlink_to("libsynophoto-plugin-model.so.2.4")
        platform = self.lib / "libsynophoto-plugin-platform.so.3"
        platform.write_bytes(b"platform")
        first = fingerprint(self.root)
        files = first["files"]
        self.assertIn("usr/lib/" + platform.name, files)
        self.assertEqual(files["usr/lib/" + alias.name]["target"],
                         "usr/lib/libsynophoto-plugin-model.so.2.4")
        (self.lib / "libsynophoto-plugin-model.so.3").write_bytes(b"original library")
        alias.unlink()
        alias.symlink_to("libsynophoto-plugin-model.so.3")
        self.assertNotEqual(first, fingerprint(self.root))

    def test_reference_changes_use_runtime_validation(self):
        original = fingerprint(self.root)
        manifest = self.root.parent / "reference.json"
        reports = io.StringIO()
        with contextlib.redirect_stdout(reports):
            legacy = dict(original, schema=1, package_version="1.9.1-10928")
            manifest.write_text(json.dumps(legacy))
            self.assertEqual(verify_compatibility(self.root, manifest), original)
            self.assertIn("match the release reference", reports.getvalue())
            self.network.with_suffix(".bin").write_bytes(b"updated weights")
            updated = verify_compatibility(self.root, manifest)
            self.assertNotEqual(updated, original)
            self.assertIn("differ from the release reference", reports.getvalue())
            self.assertEqual(verify_compatibility(self.root), updated)

    def test_partial_face_detector_or_missing_weights(self):
        folder = self.root / "models/face/detection/openvino"
        pnet = write_ir(folder / "detector_1.xml", "PNet")
        with self.assertRaisesRegex(ValueError, "incomplete Photos face detector"):
            models(self.root / "models")
        write_ir(folder / "detector_2.xml", "RNet")
        write_ir(folder / "detector_3.xml", "ONet")
        self.assertEqual(len(models(self.root / "models")), 4)
        pnet.with_suffix(".bin").unlink()
        with self.assertRaises(FileNotFoundError):
            models(self.root / "models")

    def test_invalid_or_removed_xml_rejected(self):
        path = write_ir(self.root / "models/future/openvino/object.xml")
        path.write_text(path.read_text() + "broken")
        with self.assertRaisesRegex(ValueError, "invalid Photos model XML"):
            fingerprint(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing OpenVINO network XML"):
            fingerprint(self.root)
        path.with_suffix(".bin").unlink()
        self.network.unlink()
        with self.assertRaisesRegex(ValueError, "no OpenVINO CPU models"):
            fingerprint(self.root)

    def test_model_files_must_be_inside_package(self):
        outside = self.root.parent / "outside.xml"
        write_ir(outside)
        self.network.unlink()
        self.network.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "invalid Photos model file"):
            fingerprint(self.root)

    def test_recognition_directories_with_missing_models(self):
        (self.root / "models/face/feature_extraction").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "missing OpenVINO CPU model"):
            fingerprint(self.root)
        old = write_ir(self.root / "models/shared/mobile_face_net.xml")
        self.assertIn(old, models(self.root / "models"))

    def test_configured_paths_include_new_model_names(self):
        directory = self.root / "models"
        network = write_ir(directory / "future/face.v2.xml")
        config = directory / "model_conf.json"
        config.write_text('{"notes":"//inside a string", /* old Photos JSON */'
                          '"face":{"ie":{"configs":[{"model":"future/face.v2"}]},'
                          '"dnn":{"model":"other/backend"}}}')
        self.assertIn(network, models(directory))
        self.assertIn("models/model_conf.json", fingerprint(self.root)["files"])
        network.rename(directory / "obsolete.xml")
        network.with_suffix(".bin").rename(directory / "obsolete.bin")
        with self.assertRaisesRegex(ValueError, "missing configured OpenVINO CPU model"):
            models(directory)

    def test_no_model_library_rejected(self):
        (self.lib / "libsynophoto-plugin-model.so.2.4").rename(self.lib / "libsynophoto-plugin-model.so.bak")
        with self.assertRaisesRegex(ValueError, "missing Photos model library"):
            fingerprint(self.root)
