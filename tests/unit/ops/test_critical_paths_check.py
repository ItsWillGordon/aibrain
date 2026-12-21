"""ops/gate/critical_paths_check.py: the filter names critical changed paths and always exits 0; --verify
fails when a listed pattern matches no file. Temp trees only, so the result does not depend on this repo."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CHECK = os.path.join(REPO, "ops", "gate", "critical_paths_check.py")
LIST = """# comment line
src/pkg/body/**        # everything under body
src/pkg/core/{governor,events}.py
src/pkg/mind/rout?r.py
docs/phase-[0-6]/*.md
"""


class CriticalPathsBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="critpaths-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.list = os.path.join(self.tmp, "CRITICAL_PATHS.txt")
        with open(self.list, "w") as f:
            f.write(LIST)

    def touch(self, rel):
        p = os.path.join(self.tmp, "tree", rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("x\n")

    def run_check(self, *args, **kw):
        r = subprocess.run([sys.executable, CHECK] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, input=kw.get("stdin"), cwd=self.tmp,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        return r.returncode, r.stdout, r.stderr


class TestFilter(CriticalPathsBase):
    def test_critical_paths_are_printed_and_the_rest_is_not(self):
        rc, out, err = self.run_check("--list", self.list, "src/pkg/body/a/b/port.py", "./src/pkg/core/events.py",
                                      "src/pkg/core/bus.py", "src/pkg/mind/router.py", "docs/phase-3/plan.md",
                                      "docs/phase-7/plan.md", "README.md")
        self.assertEqual(rc, 0)
        self.assertEqual(out.split(), ["src/pkg/body/a/b/port.py", "./src/pkg/core/events.py",
                                       "src/pkg/mind/router.py", "docs/phase-3/plan.md"])
        self.assertIn("4 critical path(s)", err)

    def test_a_star_does_not_cross_a_directory(self):
        rc, out, _ = self.run_check("--list", self.list, "docs/phase-1/sub/plan.md", "src/pkg/core/governor.pyc")
        self.assertEqual((rc, out), (0, ""))

    def test_paths_come_from_stdin_when_no_argument_is_given(self):
        rc, out, _ = self.run_check("--list", self.list, stdin="src/pkg/core/governor.py\nother.txt\n\n")
        self.assertEqual((rc, out.split()), (0, ["src/pkg/core/governor.py"]))

    def test_a_missing_list_means_nothing_is_critical(self):
        rc, out, err = self.run_check("--list", os.path.join(self.tmp, "absent.txt"), "src/pkg/body/x.py")
        self.assertEqual((rc, out), (0, ""))
        self.assertIn("not found", err)

    def test_a_dotfile_keeps_its_dot(self):
        with open(self.list, "w") as f:
            f.write(".github/workflows/*.yml\n")
        rc, out, _ = self.run_check("--list", self.list, ".github/workflows/ci.yml", "github/workflows/ci.yml")
        self.assertEqual((rc, out.split()), (0, [".github/workflows/ci.yml"]))


class TestVerify(CriticalPathsBase):
    def test_every_pattern_with_a_file_passes(self):
        for rel in ("src/pkg/body/port.py", "src/pkg/core/governor.py", "src/pkg/core/events.py",
                    "src/pkg/mind/router.py", "docs/phase-0/a.md"):
            self.touch(rel)
        rc, out, _ = self.run_check("--list", self.list, "--verify", os.path.join(self.tmp, "tree"))
        self.assertEqual(rc, 0, out)
        self.assertIn("5 pattern(s), 0 dead", out)

    def test_a_renamed_module_is_named_and_fails(self):
        for rel in ("src/pkg/body/port.py", "src/pkg/core/governor.py", "src/pkg/mind/router.py",
                    "docs/phase-0/a.md", ".git/src/pkg/core/events.py"):
            self.touch(rel)
        rc, out, _ = self.run_check("--list", self.list, "--verify", os.path.join(self.tmp, "tree"))
        self.assertEqual(rc, 1, out)
        self.assertIn("pattern matches no file: src/pkg/core/events.py", out)
        self.assertIn("5 pattern(s), 1 dead", out)

    def test_an_empty_list_fails(self):
        with open(self.list, "w") as f:
            f.write("# nothing\n")
        rc, _, err = self.run_check("--list", self.list, "--verify", self.tmp)
        self.assertEqual(rc, 1)
        self.assertIn("no patterns", err)


if __name__ == "__main__":
    unittest.main()
