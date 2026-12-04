# SPDX-License-Identifier: GPL-3.0-only
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from deploy import deploy, recover, write_journal, read_journal, NAME, PREVIOUS, IMAGE, TRANSACTION_LABEL, WORKER_LABEL

IDENTITY = "sha256:" + "a" * 64


class FakeDocker:
    def __init__(self, old=True, running=True, fail=None):
        self.containers = {}
        self.calls = []
        self.fail = fail
        if old:
            self.containers[NAME] = {"Config": {"Image": IMAGE}, "State": {"Running": running}, "Id": "old"}

    def name(self, value):
        if value in self.containers:
            return value
        return next((k for k, v in self.containers.items() if v["Id"] == value), None)

    def inspect(self, value):
        return copy.deepcopy(self.containers.get(self.name(value)))

    def ready(self, container, path, token, provider="CUDA"):
        info = self.inspect(container)
        return self.fail != "ready" and info["Config"]["Labels"][TRANSACTION_LABEL] == token

    def call(self, *args, **kwargs):
        self.calls.append(args)
        command = args[0]
        if self.fail == command:
            raise RuntimeError("injected " + command + " failure")
        if command == "rename":
            self.containers[args[2]] = self.containers.pop(self.name(args[1]))
        elif command == "stop":
            self.containers[self.name(args[1])]["State"]["Running"] = False
        elif command == "create":
            label = args[args.index("--label") + 1].split("=", 1)[1]
            self.containers[NAME] = {"Config": {"Image": IDENTITY, "Labels": {
                TRANSACTION_LABEL: label, WORKER_LABEL: "1"}},
                "Image": IDENTITY, "State": {"Running": False}, "Id": "new"}
            if self.fail == "create_after":
                raise RuntimeError("lost create response")
            return "new"
        elif command == "start":
            self.containers[self.name(args[1])]["State"]["Running"] = True
        elif command == "rm":
            del self.containers[self.name(args[-1])]


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = Path(self.temp.name)
        (self.state / "run").mkdir(mode=0o750)

    def deploy(self, docker, timeout=1):
        with patch("deploy.time.sleep"):
            deploy(docker, self.state, os.getgid(), 0, 6, 512, IDENTITY, ready_timeout=timeout)

    def assert_restored(self, d, running=True):
        self.assertEqual(d.containers[NAME]["Id"], "old")
        self.assertEqual(d.containers[NAME]["State"]["Running"], running)
        self.assertNotIn(PREVIOUS, d.containers)
        self.assertIsNone(read_journal(self.state))

    def test_success_removes_old_only_after_start(self):
        d = FakeDocker()
        self.deploy(d)
        self.assertEqual(d.containers[NAME]["Id"], "new")
        self.assertNotIn(PREVIOUS, d.containers)
        self.assertLess(d.calls.index(("start", "new")), d.calls.index(("rm", "old")))
        self.assertIsNone(read_journal(self.state))
        self.assertFalse(any(c[0] == "build" for c in d.calls))
        for c in d.calls:
            if c[0] in ("run", "create"):
                self.assertEqual(c[c.index("--pull") + 1], "never")
                self.assertIn(IDENTITY, c)

    def test_preflight_failure_keeps_old(self):
        d = FakeDocker(fail="run")
        with self.assertRaises(RuntimeError):
            self.deploy(d)
        self.assert_restored(d)

    def test_create_failure_restores_old(self):
        for fail in ("create", "create_after"):
            d = FakeDocker(fail=fail)
            with self.assertRaises(RuntimeError):
                self.deploy(d)
            self.assert_restored(d)

    def test_readiness_failure_restores_old_stopped_state(self):
        d = FakeDocker(running=False, fail="ready")
        with self.assertRaises(RuntimeError):
            self.deploy(d, timeout=0)
        self.assert_restored(d, running=False)

    def test_fresh_install(self):
        d = FakeDocker(old=False)
        self.deploy(d)
        self.assertEqual(d.containers[NAME]["Id"], "new")
        self.assertIsNone(read_journal(self.state))

    def test_refuse_unrelated_container(self):
        d = FakeDocker()
        d.containers[NAME]["Config"]["Image"] = "unrelated"
        with self.assertRaises(RuntimeError):
            self.deploy(d)
        self.assertEqual(d.calls, [])

    def test_recover_interrupted_deployment(self):
        d = FakeDocker()
        token = "a" * 32
        doc = dict(version=1, token=token, phase="replacing", old_id="old",
                   old_running=True, old_gid=os.getgid(), old_mode=0o750)
        write_journal(self.state, doc)
        d.call("rename", "old", PREVIOUS)
        d.call("stop", "old")
        d.call("create", "--label", TRANSACTION_LABEL + "=" + token)
        recover(d, self.state)
        self.assert_restored(d)

    def test_recover_committed_deployment(self):
        d = FakeDocker()
        token = "b" * 32
        d.call("rename", "old", PREVIOUS)
        d.call("stop", "old")
        d.call("create", "--label", TRANSACTION_LABEL + "=" + token)
        d.call("start", "new")
        write_journal(self.state, dict(version=1, token=token, phase="committed",
                      old_id="old", old_running=True, old_gid=os.getgid(), old_mode=0o750,
                      candidate_id="new"))
        recover(d, self.state)
        self.assertEqual(d.containers[NAME]["Id"], "new")
        self.assertNotIn(PREVIOUS, d.containers)
        self.assertIsNone(read_journal(self.state))


    def test_recover_unhealthy_committed_deployment(self):
        d = FakeDocker(fail="ready")
        token = "c" * 32
        d.call("rename", "old", PREVIOUS)
        d.call("stop", "old")
        d.call("create", "--label", TRANSACTION_LABEL + "=" + token)
        d.call("start", "new")
        write_journal(self.state, dict(version=1, token=token, phase="committed",
                      old_id="old", old_running=True, old_gid=os.getgid(), old_mode=0o750,
                      candidate_id="new"))
        recover(d, self.state)
        self.assert_restored(d)


if __name__ == "__main__":
    unittest.main()
