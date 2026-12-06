# SPDX-License-Identifier: GPL-3.0-only
"""Run the installer's compatibility checks on an extracted official package."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from unittest.mock import patch

REPOSITORY = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("compatibility", type=Path)
    parser.add_argument("dsm_libraries", type=Path)
    parser.add_argument("--release", type=Path, help="use the installer and binaries from a release")
    parser.add_argument("--cuda", action="store_true", help="run on the NVIDIA worker")
    args = parser.parse_args()
    source = args.release.resolve() if args.release else REPOSITORY
    sys.path.insert(0, str(source))
    import install

    root = args.root.resolve(strict=True)
    lib = root / "usr/lib"
    dsm_libraries = args.dsm_libraries.resolve(strict=True)
    build = source if args.release else source / "build"
    args.plugin = build / install.PLUGIN
    args.shim = build / install.LIBRARY
    args.service_user = None
    host_libraries = Path("/usr/lib") / sysconfig.get_config_var("MULTIARCH")
    run = subprocess.run
    socket = os.environ["SPCUDA_SOCKET"]

    def run_on_test_worker(command, **kwargs):
        # Keep the release checks intact while selecting the test worker's socket
        # and the DSM libraries extracted for this runner.
        command = list(command)
        ld = next(i for i, arg in enumerate(command)
                  if str(arg).startswith("LD_LIBRARY_PATH="))
        command[ld] += os.pathsep + str(host_libraries) + os.pathsep + str(dsm_libraries)
        worker = ["SPCUDA_SOCKET=" + socket]
        if not args.cuda:
            worker.append("SPCUDA_TEST_CPU=1")
        command[ld + 1:ld + 1] = worker
        executable = ld + 1 + len(worker)
        if Path(command[executable]).name == "spcuda-verify":
            wrong_shim = Path(kwargs["cwd"]) / "independent-shim.so"
            shutil.copyfile(command[executable + 4], wrong_shim)
            wrong_command = command.copy()
            wrong_command[executable + 4] = wrong_shim
            failed = run(wrong_command, cwd=kwargs["cwd"], capture_output=True, text=True,
                         timeout=kwargs["timeout"])
            if not failed.returncode or "different library" not in failed.stderr:
                raise AssertionError("expected a dispatch binding failure: " + failed.stderr)
        return run(command, **kwargs)

    with patch.object(install.subprocess, "run", run_on_test_worker):
        if args.release:
            install.validated_plan(args, root, lib)
        else:
            shutil.copyfile(source / "probe.py", build / "probe.py")
            with patch.object(install, "BASE", build):
                install.validated_plan(args, root, lib)
    print("PASS compatibility checks on", root.name, flush=True)


if __name__ == "__main__":
    main()
