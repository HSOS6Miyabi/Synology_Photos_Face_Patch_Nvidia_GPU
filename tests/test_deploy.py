# SPDX-License-Identifier: GPL-3.0-only
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from deploy import deploy, NAME, PREVIOUS, IMAGE


class FakeDocker:
    def __init__(self, old=True, running=True, fail=None):
        self.containers = {}
        self.calls = []
        self.fail = fail
        if old:
            self.containers[NAME] = {"Config": {"Image": IMAGE}, "State": {"Running": running}, "Id": "old"}

    def inspect(self, name):
        return copy.deepcopy(self.containers.get(name))

    def ready(self, container, socket):
        return self.fail != "ready"

    def call(self, *args, **kwargs):
        self.calls.append(args)
        command = args[0]
        if self.fail == command:
            raise RuntimeError("injected " + command + " failure")
        if command == "rename":
            self.containers[args[2]] = self.containers.pop(args[1])
        elif command == "stop":
            self.containers[args[1]]["State"]["Running"] = False
        elif command == "create":
            self.containers[NAME] = {"Config": {"Image": IMAGE}, "State": {"Running": False}, "Id": "new"}
            return "new"
        elif command == "start":
            name = NAME if args[1] == "new" else args[1]
            self.containers[name]["State"]["Running"] = True
        elif command == "rm":
            name = NAME if args[-1] == "new" else args[-1]
            del self.containers[name]


class DeploymentTest(unittest.TestCase):
    def deploy(self, docker, timeout=1):
        with patch("deploy.time.sleep"):
            deploy(docker, Path("/unused"), 123, 0, 6, 512, ready_timeout=timeout)

    def test_success_removes_old_only_after_start(self):
        d = FakeDocker()
        self.deploy(d)
        self.assertEqual(d.containers[NAME]["Id"], "new")
        self.assertNotIn(PREVIOUS, d.containers)
        self.assertLess(d.calls.index(("start", "new")), d.calls.index(("rm", PREVIOUS)))

    def test_preflight_failure_keeps_old(self):
        d = FakeDocker(fail="run")
        with self.assertRaises(RuntimeError):
            self.deploy(d)
        self.assertEqual(d.containers[NAME]["Id"], "old")
        self.assertTrue(d.containers[NAME]["State"]["Running"])

    def test_create_failure_restores_old(self):
        d = FakeDocker(fail="create")
        with self.assertRaises(RuntimeError):
            self.deploy(d)
        self.assertEqual(d.containers[NAME]["Id"], "old")
        self.assertTrue(d.containers[NAME]["State"]["Running"])
        self.assertNotIn(PREVIOUS, d.containers)

    def test_readiness_failure_restores_old_stopped_state(self):
        d = FakeDocker(running=False, fail="ready")
        with self.assertRaises(RuntimeError):
            self.deploy(d, timeout=0)
        self.assertEqual(d.containers[NAME]["Id"], "old")
        self.assertFalse(d.containers[NAME]["State"]["Running"])

    def test_fresh_install(self):
        d = FakeDocker(old=False)
        self.deploy(d)
        self.assertEqual(d.containers[NAME]["Id"], "new")

    def test_refuse_unrelated_container(self):
        d = FakeDocker()
        d.containers[NAME]["Config"]["Image"] = "unrelated"
        with self.assertRaises(RuntimeError):
            self.deploy(d)
        self.assertEqual(d.calls, [])


if __name__ == "__main__":
    unittest.main()
