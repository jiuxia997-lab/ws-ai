"""No updates, not even with an apparently accepted episode."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arena


class LockTests(unittest.TestCase):
    def test_direct(self):
        for rows in (None, [(1, [])], [{"status":"candidate_only","training_eligible":True}]):
            for imitation in (True, False):
                with self.assertRaisesRegex(PermissionError, "parameter updates disabled"):
                    arena.update(None, None, rows, imitation, 0)

    def test_run(self):
        for init, resume in ((None,None), ("file",None), (None,"file")):
            args = SimpleNamespace(evaluate=None, init=init, resume=resume)
            with self.assertRaisesRegex(PermissionError,"parameter updates disabled"):
                arena.run_arena(args, None, None, None, None, None, None)

    def test_cli(self):
        for opts in ([], ["--init","file"], ["--resume","file"]):
            with patch("sys.argv", ["arena","--game-root","."]+opts), patch("sys.stderr") as err:
                with self.assertRaises(SystemExit):
                    arena.main()
                self.assertIn("parameter updates disabled", str(err.write.call_args_list))
