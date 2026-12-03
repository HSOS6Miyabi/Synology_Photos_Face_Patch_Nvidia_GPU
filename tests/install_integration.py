# SPDX-License-Identifier: GPL-3.0-only
"""Exercise installation and restoration without starting a real DSM service."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install


def main():
    root, shim, plugin = map(lambda p: Path(p).resolve(), sys.argv[1:4])
    lib = root / "usr/lib"
    originals = {p.name: p.read_bytes() for p in lib.iterdir()
                 if p.is_file() and not p.is_symlink()
                 and (p.name.startswith("libsynophoto-plugin-model.so")
                      or p.name.startswith("libsynophoto-plugin-platform.so")
                      or p.name == "plugins.xml")}
    links = {p.name: os.readlink(p) for p in lib.iterdir()
             if p.is_symlink() and (p.name.startswith("libsynophoto-plugin-model.so")
                                    or p.name.startswith("libsynophoto-plugin-platform.so"))}
    args = argparse.Namespace(plugin=plugin, shim=shim, service_user=None)
    with tempfile.TemporaryDirectory() as temp:
        backup = Path(temp) / "backup"
        with patch.object(install, "preflight"), patch.object(install, "service") as service:
            install.install(args, root, lib, backup)
            assert (lib / install.LIBRARY).is_file()
            assert (lib / install.PLUGIN).is_file()
            install.verify(lib, __import__("json").loads((backup / "manifest.json").read_text()), "installed")
            install.uninstall(lib, backup)
            assert [c.args[0] for c in service.call_args_list] == ["stop", "start", "stop", "start"]
        assert not backup.exists()
        for name, data in originals.items():
            assert (lib / name).read_bytes() == data
        for name, link in links.items():
            assert os.readlink(lib / name) == link
        for name in (install.LIBRARY, install.PLUGIN):
            assert not (lib / name).exists()
        with patch.object(install, "preflight"), patch.object(install, "service") as service:
            service.side_effect = [None, RuntimeError("restart failed"), None, None]
            try:
                install.install(args, root, lib, backup)
            except RuntimeError as exc:
                assert str(exc) == "restart failed"
            else:
                raise AssertionError("expected installation failure")
        assert not backup.exists()
        for name, data in originals.items():
            assert (lib / name).read_bytes() == data
        for name, link in links.items():
            assert os.readlink(lib / name) == link
        for name in (install.LIBRARY, install.PLUGIN):
            assert not (lib / name).exists()
    print("PASS official package install, uninstall and restart-failure rollback")


if __name__ == "__main__":
    main()
