# SPDX-License-Identifier: GPL-3.0-only
"""Exercise actual package file transactions with simulated DSM service control."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install
from compatibility import fingerprint
from probe import models
import json


def rejects(callback, error):
    try:
        callback()
    except error:
        return
    raise AssertionError("expected " + error.__name__)


def main():
    root, shim, plugin = map(lambda p: Path(p).resolve(), sys.argv[1:4])
    lib = (root / "usr/lib").resolve()
    originals = {p.name: p.read_bytes() for p in lib.iterdir()
                 if p.is_file() and not p.is_symlink()
                 and install.is_patch_file(p.name)}
    links = {p.name: os.readlink(p) for p in lib.iterdir()
             if p.is_symlink() and install.is_patch_file(p.name)}
    model = (lib / install.MODEL).resolve()
    # Exercise preservation of ordinary Linux extended attributes.
    os.setxattr(model, "user.spcuda_test", b"preserved")
    metadata = {name: install.metadata(lib / name) for name in originals}
    args = argparse.Namespace(plugin=plugin, shim=shim, service_user=None, compatibility=None)

    def restored():
        for name, data in originals.items():
            assert (lib / name).read_bytes() == data
            assert install.metadata(lib / name) == metadata[name]
        for name, link in links.items():
            assert os.readlink(lib / name) == link
        for name in (install.LIBRARY, install.PLUGIN):
            assert not (lib / name).exists()

    with tempfile.TemporaryDirectory() as temp:
        backup = Path(temp) / "backup"
        args.compatibility = Path(temp) / "compatibility.json"
        args.compatibility.write_text(json.dumps(fingerprint(root)))
        with patch.object(install, "preflight"), patch.object(install, "service_running", return_value=True), patch.object(install, "service") as service:
            install.install(args, root, lib, backup)
            manifest = install.load_manifest(lib, backup)
            install.verify(lib, manifest, "installed")
            assert os.getxattr(model, "user.spcuda_test") == b"preserved"
            install.uninstall(lib, backup)
            assert [c.args[0] for c in service.call_args_list] == ["stop", "start", "stop", "start"]
        assert not backup.exists()
        restored()
        print("PASS official package install, uninstall and metadata preservation")

        with patch.object(install, "preflight"), patch.object(install, "service_running", return_value=True), patch.object(install, "service") as service:
            service.side_effect = [None, RuntimeError("restart failed"), None, None]
            rejects(lambda: install.install(args, root, lib, backup), RuntimeError)
        assert not backup.exists()
        restored()
        print("PASS restart-failure rollback")

        def update_during_preflight(*args):
            model.write_bytes(originals[model.name] + b"changed")
        with patch.object(install, "preflight", side_effect=update_during_preflight), patch.object(install, "service_running", return_value=True), patch.object(install, "service") as service:
            rejects(lambda: install.install(args, root, lib, backup), ValueError)
            assert model.read_bytes() == originals[model.name] + b"changed"
            assert not (lib / install.LIBRARY).exists()
        model.write_bytes(originals[model.name])
        assert not backup.exists()
        restored()
        print("PASS reject package changes between preflight and install")

        # An interrupted process leaves a durable manifest and a mixture of
        # original and installed files. Recovery must validate all files first.
        snapshot = {}
        changes = install.prepare(lib, plugin, shim, snapshot)
        manifest = install.save_backup(lib, backup, snapshot, changes)
        first = model
        info = manifest[first.name]
        install.atomic(first, changes[first], info["mode"], tuple(info["owner"]), info["attrs"])
        install.verify(lib, manifest, "either")
        rejects(lambda: install.verify(lib, manifest, "installed"), ValueError)
        with patch.object(install, "service_running", return_value=True), patch.object(install, "service") as service:
            install.uninstall(lib, backup, recover=True)
            assert [c.args[0] for c in service.call_args_list] == ["stop", "start"]
        assert not backup.exists()
        restored()
        print("PASS recover interrupted file transaction")

        with patch.object(install, "preflight"), patch.object(install, "service_running", return_value=True), patch.object(install, "service"):
            install.install(args, root, lib, backup)
        manifest = install.load_manifest(lib, backup)
        backed = backup / model.name
        data = backed.read_bytes()
        backed.write_bytes(data + b"corruption")
        with patch.object(install, "service_running", return_value=True), patch.object(install, "service") as service:
            rejects(lambda: install.uninstall(lib, backup, recover=True), ValueError)
            service.assert_not_called()
            install.verify(lib, manifest, "installed")
        backed.write_bytes(data)
        installed = model.read_bytes()
        model.write_bytes(installed + b"external update")
        with patch.object(install, "service_running", return_value=True), patch.object(install, "service") as service:
            rejects(lambda: install.uninstall(lib, backup, recover=True), ValueError)
            service.assert_not_called()
            assert model.read_bytes() == installed + b"external update"
        model.write_bytes(installed)
        with patch.object(install, "service_running", return_value=True), patch.object(install, "service"):
            install.uninstall(lib, backup, recover=True)
        assert not backup.exists()
        restored()
        print("PASS reject corrupted backups and externally changed files")

        with patch.object(install, "preflight"), patch.object(install, "service_running", return_value=False), patch.object(install, "service") as service:
            install.install(args, root, lib, backup)
            install.uninstall(lib, backup)
            assert [c.args[0] for c in service.call_args_list] == ["stop", "stop"]
        restored()
        print("PASS preserve intentionally stopped Photos service")

        model_xml = models(root / "models")[0]
        old = model_xml.read_bytes()
        try:
            model_xml.write_bytes(old + b"\n")
            with patch.object(install, "preflight") as preflight, patch.object(install, "service_running", return_value=False), patch.object(install, "service"):
                install.install(args, root, lib, backup)
                preflight.assert_called_once()
                install.uninstall(lib, backup)
            assert model_xml.read_bytes() == old + b"\n"
            assert not backup.exists()
            restored()
            print("PASS install and restore a package with a different model fingerprint")

            with patch.object(install, "preflight", side_effect=RuntimeError("incompatible model")), patch.object(install, "service") as service:
                rejects(lambda: install.install(args, root, lib, backup), RuntimeError)
                service.assert_not_called()
            assert not backup.exists()
            restored()
            print("PASS failed model comparison leaves package files and service untouched")

            def replace_model(*args):
                model_xml.write_bytes(old + b"\n\n")

            with patch.object(install, "preflight", side_effect=replace_model), patch.object(install, "service_running", return_value=True), patch.object(install, "service"):
                rejects(lambda: install.install(args, root, lib, backup), ValueError)
            assert model_xml.read_bytes() == old + b"\n\n"
            assert not backup.exists()
            restored()
            print("PASS refuse installation after the validated model changes")
        finally:
            model_xml.write_bytes(old)


if __name__ == "__main__":
    main()
