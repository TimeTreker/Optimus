"""CPU-only tests for the shared GPU monitor's idle-window handling."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import monitor_metis_joint as monitor


class WindowTests(unittest.TestCase):
    def idle(self, *, process='/usr/bin/nautilus', exe='/usr/bin/nautilus', size=26,
             kind='C+G', sm='-', pid=421, fb=26):
        sample = f'0 {pid} {kind} {sm} - - - - - {fb} 0 nautilus'
        with patch.object(Path, 'resolve', return_value=Path(exe)), \
             patch.object(monitor.subprocess, 'check_output', return_value=sample):
            return monitor.idle_desktop_pid(421, process, size)

    @patch.dict(os.environ, {'ACS131_RUN':'/job'}, clear=True)
    def test_low_use_verified_window_only(self):
        self.assertTrue(self.idle())
        self.assertTrue(self.idle(process='/usr/bin/papers',exe='/usr/bin/papers',size=34,fb=34))
        self.assertFalse(self.idle(process='/usr/bin/papers',exe='/usr/bin/papers',kind='C'))
        for condition in (dict(size=256), dict(fb=128), dict(sm='12'), dict(kind='C'),
                          dict(process='python3'), dict(pid=999), dict(exe='/opt/nautilus')):
            self.assertFalse(self.idle(**condition))

    @patch.dict(os.environ, {'ACS130_RUN':'/job'}, clear=True)
    def test_scope(self):
        self.assertFalse(self.idle())

    @patch.dict(os.environ, {'ACS131_RUN':'/job'}, clear=True)
    def test_no_other_compute(self):
        card = ['32607','700','31100','2']
        clients = [('421','/usr/bin/nautilus','26'),('598','python','12')]
        with patch.object(monitor, 'query', side_effect=[[card],clients]), \
             patch.object(monitor, 'idle_desktop_pid', side_effect=[True,False]):
            p=monitor.probe()
        self.assertFalse(p['allowed'])
        self.assertEqual(p['foreign'], [598])


if __name__=='__main__':
    unittest.main()
