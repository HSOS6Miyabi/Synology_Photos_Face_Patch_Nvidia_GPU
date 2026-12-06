import ctypes
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch
import install

from patch import ELF, IE_LOAD, CUDA_LOAD, PLATFORM, platform_patch, model_patch
from install import registry, prepare, atomic, digest, verify, restore

ROOT = Path(__file__).resolve().parents[1]


class PatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.engine = self.path / "libinference_engine.so"
        self.model = self.path / "libsynophoto-plugin-model.so"
        self.platform = self.path / "libsynophoto-plugin-platform.so"
        self.shim = self.path / "libspcuda.so"
        for source, target, extra in [
            ("mock_engine.cpp", self.engine, ["-Wl,-soname,libinference_engine.so"]),
            ("mock_model.cpp", self.model, ["-L" + str(self.path), "-linference_engine", "-Wl,-rpath,$ORIGIN"]),
            ("mock_platform.cpp", self.platform, ["-O0"]),
        ]:
            subprocess.run(["g++", "-shared", "-fPIC", "-std=c++14", str(ROOT / "tests" / source),
                            "-Wl,--hash-style=gnu", "-o", str(target)] + extra, check=True)
        shutil.copy2(ROOT / "build/libspcuda.so", self.shim)

    def test_sectionless_platform(self):
        data = bytearray(self.platform.read_bytes())
        struct.pack_into("<Q", data, 40, 0)
        struct.pack_into("<HHH", data, 58, 0, 0, 0)
        self.platform.write_bytes(platform_patch(data))
        lib = ctypes.CDLL(str(self.platform))
        for name, expected in PLATFORM.items():
            fn = getattr(lib, name.decode())
            fn.restype = ctypes.c_bool
            self.assertEqual(fn(), bool(expected))

    def test_redirect_and_cpu_fallback(self):
        self.model.write_bytes(model_patch(self.model.read_bytes()))
        elf = ELF(self.model.read_bytes())
        elf.symbol(CUDA_LOAD, False)
        self.assertNotIn(IE_LOAD, elf.symbols)
        self.assertIn(b"libspcuda.so", [elf.string(x) for x in elf.tags[1]])
        # A fresh process ensures each fixture uses its own engine DSO.
        program = """import ctypes, sys
lib=ctypes.CDLL(sys.argv[1])
lib.model.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_size_t]
buf=ctypes.create_string_buffer(100)
assert lib.model(sys.argv[2].encode(),buf,len(buf)) == 0
print(buf.value.decode())
"""
        for device, fail, expected in [("CPU", False, "CUDA"), ("GPU", False, "CUDA"),
                                       ("CPU", True, "CPU:config"), ("GPU", True, "CPU"),
                                       ("MYRIAD", False, "MYRIAD")]:
            env = os.environ.copy()
            if fail:
                env["MOCK_CUDA_FAIL"] = "1"
            else:
                env.pop("MOCK_CUDA_FAIL", None)
            out = subprocess.check_output([sys.executable, "-c", program, str(self.model), device], env=env)
            self.assertEqual(out.decode().strip(), expected)

    def test_reject_unknown(self):
        with self.assertRaises(ValueError):
            model_patch(self.platform.read_bytes())
        with self.assertRaises(ValueError):
            ELF(b"invalid")
        with self.assertRaises(ValueError):
            model_patch(model_patch(self.model.read_bytes()))

    def test_stage_versioned_libraries_and_aliases(self):
        # A package revision can change both the SONAME and the installed filenames.
        engine_name = "libinference_engine.so.8"
        engine = self.path / engine_name
        subprocess.run(["g++", "-shared", "-fPIC", "-std=c++14",
                        str(ROOT / "tests/mock_engine.cpp"), "-Wl,-soname," + engine_name,
                        "-o", engine], check=True)
        self.engine.unlink()
        self.engine.symlink_to(engine_name)
        versioned_model = self.model.with_name(self.model.name + ".8.2")
        subprocess.run(["g++", "-shared", "-fPIC", "-std=c++14",
                        str(ROOT / "tests/mock_model.cpp"), "-L" + str(self.path),
                        "-linference_engine", "-o", versioned_model], check=True)
        self.model.unlink()
        self.model.symlink_to(versioned_model.name)
        versioned_platform = self.platform.with_name(self.platform.name + ".4")
        self.platform.rename(versioned_platform)
        (self.path / "plugins.xml").write_bytes(
            b'<ie><plugins><plugin name="CPU" location="cpu.so"/></plugins></ie>')
        artifacts = self.path / "release"
        artifacts.mkdir()
        shim = artifacts / install.LIBRARY
        self.shim.rename(shim)
        plugin = artifacts / install.PLUGIN
        subprocess.run(["gcc", "-shared", "-fPIC", "-x", "c", "-", "-o", plugin],
                       input=b"void CreatePluginEngine(void) {}", check=True)
        before = versioned_model.read_bytes()
        snapshot = {}
        changes = prepare(self.path, plugin, shim, snapshot)
        stage = self.path / "stage"
        stage.mkdir()
        xml, models, platforms = install.stage_plan(stage, self.path, changes, snapshot)
        self.assertEqual(models, [stage / versioned_model.name])
        self.assertEqual(platforms, [stage / versioned_platform.name])
        self.assertEqual((stage / self.model.name).resolve(), models[0])
        self.assertEqual(versioned_model.read_bytes(), before)
        elf = ELF(models[0].read_bytes())
        self.assertIn(install.LIBRARY.encode(), [elf.string(i) for i in elf.tags[1]])
        self.assertEqual(ET.parse(xml).find(".//plugin[@name='CUDA']").get("location"),
                         str(stage / install.PLUGIN))
        self.assertFalse(install.is_patch_file("../" + versioned_model.name))
        self.assertFalse(install.is_patch_file(self.model.name + ".backup"))

    def test_registry_and_restore(self):
        xml = b'<ie><plugins><plugin name="CPU" location="cpu.so"/><plugin name="GPU" location="gpu.so"/></plugins></ie>'
        data = registry(xml, self.path, self.path / "cuda.so", True)
        items = ET.fromstring(data).findall("./plugins/plugin")
        self.assertEqual([p.attrib["name"] for p in items], ["CPU", "GPU", "CUDA"])
        self.assertEqual(items[0].attrib["location"], str(self.path / "cpu.so"))
        with self.assertRaises(ValueError):
            registry(data, self.path, self.path / "cuda.so")
        backup = self.path / "backup"
        backup.mkdir()
        orig, new = b"old", b"new"
        (backup / "file").write_bytes(orig)
        (self.path / "file").write_bytes(new)
        manifest = {"file": {"original": digest(orig), "installed": digest(new),
                             "owner": [os.getuid(), os.getgid()], "mode": 0o644}}
        verify(self.path, manifest, "installed")
        restore(self.path, backup, manifest)
        verify(self.path, manifest, "original")
        with self.assertRaises(ValueError):
            verify(self.path, manifest, "installed")


class ServiceTest(unittest.TestCase):
    @staticmethod
    def result(code=0, status=None, **extra):
        import json
        out = "" if status is None and not extra else json.dumps(dict(status=status, **extra))
        return subprocess.CompletedProcess([], code, stdout=out, stderr="")

    def test_package_states(self):
        for code, status, expected in (
            (0, "running", "running"),
            (17, "stop", "stopped"),
            (55, "starting", "transition"),
            (0, "stopping", "transition"),
            (0, "broken", "failed"),
            (150, "broken", "failed"),
            (3, None, "stopped"),
            (0, None, "running"),
        ):
            with patch.object(install.subprocess, "run", return_value=self.result(code, status)):
                self.assertEqual(install.package_state(), expected)

    def test_stop_failed_package(self):
        with patch.object(install.subprocess, "run", side_effect=[
            self.result(16, "start_failed"),
            self.result(0, "stop", success=True),
            self.result(17, "stop"),
        ]) as run:
            install.service("stop")
            self.assertEqual(run.call_args_list[1].args[0], [install.SYNOPKG, "stop", "SynologyPhotos"])

    def test_service_transition_and_false_success(self):
        with patch.object(install.subprocess, "run", side_effect=[
            self.result(55, "starting"),
            self.result(0, "running"),
            self.result(0, "stop", success=True),
            self.result(0, "stopping"),
            self.result(17, "stop"),
        ]), patch.object(install.time, "sleep"):
            install.service("stop")
        with patch.object(install.subprocess, "run", side_effect=[
            self.result(17, "stop"),
            self.result(0, "start_failed", success=False, error={"code": 272}),
        ]):
            with self.assertRaises(RuntimeError):
                install.service("start")


if __name__ == "__main__":
    unittest.main()
