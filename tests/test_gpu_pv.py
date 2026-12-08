import os
from pathlib import Path
import stat
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from deploy import gpu_arguments


class GpuPvTests(unittest.TestCase):
    def test_native_unchanged(self):
        self.assertEqual(gpu_arguments('native'), ['--gpus', 'all'])

    def test_gpu_pv_isolated_device_and_readonly_mounts(self):
        with patch('deploy.os.stat', return_value=os.stat_result((stat.S_IFCHR, 0, 0, 1, 0, 0, 0, 0, 0, 0))), patch.object(Path, 'is_dir', return_value=True), patch.object(Path, 'is_file', return_value=True):
            args = gpu_arguments('gpu-pv')
        self.assertNotIn('--gpus', args)
        self.assertNotIn('--privileged', args)
        self.assertIn('/dev/dxg:/dev/dxg', args)
        self.assertEqual(sum(value.endswith(',readonly') for value in args), 2)

    def test_reject_regular_device(self):
        with patch('deploy.os.stat', return_value=os.stat_result((stat.S_IFREG, 0, 0, 1, 0, 0, 0, 0, 0, 0))):
            with self.assertRaises(ValueError):
                gpu_arguments('gpu-pv')
