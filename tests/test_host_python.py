# SPDX-License-Identifier: GPL-3.0-only
"""Exercise host entry points without requiring any third-party Python modules."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HostPythonTest(unittest.TestCase):
    def test_standard_library_only_entrypoints(self):
        scripts = ("install.py", "patch.py", "probe.py", "compatibility.py",
                   "backend/deploy.py", "backend/image_bundle.py")
        for name in scripts:
            with self.subTest(script=name):
                script = ROOT / name
                compile(script.read_bytes(), str(script), "exec")
                result = subprocess.run([sys.executable, "-E", "-S", str(script), "--help"],
                                        check=True, capture_output=True, text=True)
                self.assertIn("usage:", result.stdout)

    def test_launcher_interpreter_selection(self):
        with tempfile.TemporaryDirectory(prefix="spcuda-python-") as temp:
            root = Path(temp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            launcher = root / "start-worker.sh"
            shutil.copyfile(ROOT / "backend/start-worker.sh", launcher)
            (root / "deploy.py").write_text(
                "import sys\nprint(sys.version.split()[0])\nprint('|'.join(sys.argv[1:]))\n")
            (bin_dir / "dirname").symlink_to(shutil.which("dirname"))
            (bin_dir / "python").symlink_to(sys.executable)
            env = dict(os.environ, PATH=str(bin_dir))
            env.pop("SPCUDA_PYTHON", None)
            args = ["/bin/sh", str(launcher), "SynologyPhotos", "0", "--offline"]

            def successful_launch():
                result = subprocess.run(args, env=env, check=True, capture_output=True, text=True)
                self.assertEqual(result.stdout.splitlines(), [sys.version.split()[0],
                                                              "SynologyPhotos|0|--offline"])

            # Only the unversioned Python command exists.
            successful_launch()
            # An older python3 command must not hide a supported python.
            (bin_dir / "python3").write_text("#!/bin/sh\nexit 1\n")
            (bin_dir / "python3").chmod(0o755)
            successful_launch()
            # A specific interpreter can be selected regardless of PATH.
            (bin_dir / "python").unlink()
            env["SPCUDA_PYTHON"] = sys.executable
            successful_launch()
            env["SPCUDA_PYTHON"] = str(root / "missing")
            result = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Python 3.8", result.stderr)
            env.pop("SPCUDA_PYTHON")
            result = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Python 3.8", result.stderr)


if __name__ == "__main__":
    unittest.main()
