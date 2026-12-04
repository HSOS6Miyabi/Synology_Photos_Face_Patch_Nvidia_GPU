# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the deployment transaction with real Docker containers in CPU test mode."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from deploy import Docker, deploy, read_journal, NAME, PREVIOUS, IMAGE, TRANSACTION_LABEL
from image_bundle import image_info, verify_image


class TestDocker(Docker):
    def __init__(self, fail_after_create=False):
        self.fail_after_create = fail_after_create

    def call(self, *args, **kwargs):
        if args[0] == "build":
            raise AssertionError("offline deployment attempted to build an image")
        if args[0] in ("run", "create"):
            assert args[args.index("--pull") + 1] == "never"
            args = list(args)
            offset = args.index("--gpus")
            del args[offset:offset+2]
            args.append("--cpu-test")
            result = super().call(*args, **kwargs)
            if args[0] == "create" and self.fail_after_create:
                raise RuntimeError("simulated lost Docker create response")
            return result
        return super().call(*args, **kwargs)


def main():
    docker = TestDocker()
    identity = verify_image(image_info("spcuda-release-test"))
    if docker.inspect(NAME) or docker.inspect(PREVIOUS):
        raise RuntimeError("deployment test requires unused container names")
    with tempfile.TemporaryDirectory(prefix="spcuda-deploy-") as temp:
        state = Path(temp)
        (state / "run").mkdir(mode=0o750)
        try:
            deploy(docker, state, os.getgid(), 0, 6, 512, identity, provider="CPU")
            original = docker.inspect(NAME)
            assert original["State"]["Running"]
            token = original["Config"]["Labels"][TRANSACTION_LABEL]
            assert docker.ready(original["Id"], state / "run/worker.sock", token, "CPU")
            assert not docker.ready(original["Id"], state / "run/worker.sock", "incorrect", "CPU")
            try:
                deploy(TestDocker(fail_after_create=True), state, os.getgid(), 0, 6, 512, identity, provider="CPU")
            except RuntimeError as exc:
                assert "simulated lost Docker create response" in str(exc)
            else:
                raise AssertionError("deployment unexpectedly succeeded")
            restored = docker.inspect(NAME)
            assert restored["Id"] == original["Id"]
            assert not docker.inspect(PREVIOUS)
            assert read_journal(state) is None
            import time
            for _ in range(20):
                if docker.ready(restored["Id"], state / "run/worker.sock", token, "CPU"):
                    break
                time.sleep(1)
            else:
                raise AssertionError("previous worker did not become ready")
            deploy(docker, state, os.getgid(), 0, 6, 512, identity, provider="CPU")
            replacement = docker.inspect(NAME)
            assert replacement["Id"] != original["Id"]
            assert docker.ready(replacement["Id"], state / "run/worker.sock",
                                replacement["Config"]["Labels"][TRANSACTION_LABEL], "CPU")
            assert not docker.inspect(PREVIOUS)
            assert read_journal(state) is None
        finally:
            for name in (NAME, PREVIOUS):
                if docker.inspect(name):
                    docker.call("rm", "-f", name)
    print("PASS real Docker deployment, identity verification, failed replacement recovery and successful replacement")


if __name__ == "__main__":
    main()
