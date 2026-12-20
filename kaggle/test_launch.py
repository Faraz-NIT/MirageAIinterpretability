"""Offline checks. Block network and use a temporary home before loading Kaggle."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, MagicMock

import launch


class PackagingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / 'build'

    def test_request(self):
        script = self.root / 'test.py'
        script.write_text('print(1)\n')
        (self.root / '.env').write_text('EXAMPLE=unrelated\n')
        ref = launch.prepare(script, 'mockowner', self.dest)
        self.assertEqual({f.name for f in self.dest.iterdir()}, {'study.py', 'kernel-metadata.json'})
        with patch.dict(os.environ, {'HOME': str(self.root)}, clear=True), \
                patch('socket.socket.connect', side_effect=AssertionError('unexpected network')):
            with redirect_stdout(StringIO()):
                from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            client = MagicMock()
            api.build_kaggle_client = lambda: nullcontext(client)
            api.kernels_push(str(self.dest), timeout='900', acc=launch.MACHINE)
            args = client.kernels.kernels_api_client.save_kernel.call_args.args[0]
            self.assertEqual(args.slug, ref)
            self.assertIs(args.is_private, True)
            self.assertIs(args.enable_gpu, True)
            self.assertIs(args.enable_internet, False)
            self.assertEqual(args.session_timeout_seconds, 900)
            self.assertEqual(args.machine_shape, 'NvidiaTeslaT4')
            self.assertEqual(args.text, script.read_text())

    def test_notebook(self):
        src = self.root / 'test.ipynb'
        src.write_text(json.dumps({'cells': [
            dict(cell_type='code', source=['a=1'], outputs=['hidden'], metadata={'name':'hidden'})
        ]}))
        launch.prepare(src, 'mockowner', self.dest, internet=True)
        self.assertNotIn('hidden', (self.dest / 'study.ipynb').read_text())
        self.assertTrue(json.loads((self.dest/'kernel-metadata.json').read_text())['enable_internet'])

    def test_refuse_possible_secret(self):
        src = self.root / 'test.py'
        src.write_text('KAGGLE_API_TOKEN="dummy"')
        with self.assertRaises(SystemExit):
            launch.prepare(src, 'mockowner', self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
