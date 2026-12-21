"""ops/gate/secrets_scan.py: 12 planted canaries (8 content + 4 path) in temp dirs, 12/12 detected, and the
scanner output never contains the canary text. Canary values are assembled at runtime, never literal."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCAN = os.path.join(REPO, "ops", "gate", "secrets_scan.py")
PY = sys.executable
DENY_LITERAL = "zorblax" + "-quuxington-7"
KEY_PREFIX = "service_" + "token: "  # a key-like field name, so a blob after it is a finding
DENYLIST_NAME = "git-denylist.txt"

HEX64 = hashlib.sha256(b"aibrain canary").hexdigest()

# (rule id, file name, line text): the file lives only in a temp dir
CONTENT = [
    ("SK-ANT", "c01.txt", "key = " + "sk-" + "ant-api03-" + "Zq8" + "Lm2Xr9Tv4Wn6Bc1Dd"),
    ("PEM-KEY", "c02.txt", "-----" + "BEGIN OPENSSH " + "PRIVATE KEY" + "-----"),
    ("ROBOT-CRED", "c03.env", "ROBOT_" + "TOKEN=" + "r7Kd92LmQx41"),
    ("E164-PHONE", "c04.txt", "call " + "+" + "1415" + "2223344" + " now"),
    ("EMAIL", "c05.txt", "contact " + "someone.real" + "@" + "corp-mail" + ".io" + " please"),
    ("DENYLIST", "c06.txt", "notes about " + DENY_LITERAL + " here"),
    ("ANTHROPIC-ASSIGN", "c07.sh", "export ANTHROPIC_" + "API_KEY=" + "abcd1234efgh5678"),
    ("BLOB-NEAR-KEY", "c08.txt", KEY_PREFIX + HEX64),
]
PATHS = [
    ("PATH-RUNTIME", "state/arm.json"),
    ("PATH-RUNTIME", "build/libexample.so"),
    ("PATH-RUNTIME", "data/memory.db"),
    ("PATH-RUNTIME", "creds/example.env"),
]
CANARY_TEXTS = [c[2].split("=")[-1].strip() for c in CONTENT if c[0] != "DENYLIST"] + [DENY_LITERAL, HEX64,
                                                                                          "someone.real", "2223344"]


class ScanBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="secscan-")
        self.home = os.path.join(self.tmp, "home")
        self.root = os.path.join(self.tmp, "repo")
        os.makedirs(self.root)
        deny = os.path.join(self.home, "Library", "Application Support", "Aibrain", "secrets")
        os.makedirs(deny)
        with open(os.path.join(deny, DENYLIST_NAME), "w") as f:
            f.write("# owner literals\n" + DENY_LITERAL + "\n")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        # the path rules come from the scanned tree's own .gitignore
        self.write(".gitignore", "state/\n*.so\n*.db\ncreds/\nraw/\n*.log")

    def run_scan(self, *args, **kw):
        env = dict(os.environ, HOME=kw.get("home", self.home), PYTHONDONTWRITEBYTECODE="1")
        env.pop("AIBRAIN_DENYLIST", None)
        env.update(kw.get("env", {}))
        r = subprocess.run([PY, SCAN, "--root", self.root] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, env=env, cwd=kw.get("cwd", self.tmp))
        return r.returncode, r.stdout, r.stderr

    def write(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text + "\n")


class TestCanaries(ScanBase):
    def test_twelve_of_twelve(self):
        for _rule, name, text in CONTENT:
            self.write(name, text)
        rc, out, err = self.run_scan("--tree")
        self.assertEqual(rc, 1, out)
        detected = 0
        for rule, name, _ in CONTENT:
            if ("%s:1: %s" % (name, rule)) in out:
                detected += 1
            else:
                self.fail("canary %s (%s) not detected:\n%s" % (name, rule, out))
        rc2, out2, _ = self.run_scan("--paths-only", *[p for _, p in PATHS])
        self.assertEqual(rc2, 1, out2)
        for rule, path in PATHS:
            self.assertIn("%s:0: %s" % (path, rule), out2, "path canary missed: " + path)
            detected += 1
        self.assertEqual(detected, 12)
        for text in CANARY_TEXTS:
            self.assertNotIn(text, out + err + out2, "scanner printed canary text")

    def test_private_ips_and_placeholders_are_clean(self):
        lan = ".".join(("192", "168", "0", "10")) + " and " + ".".join(("10", "0", "0", "5"))
        self.write("ops.md", "device at " + lan + "\n"
                   "mail noreply@github.com build@localhost x@example.com\n"
                   "ROBOT_TOKEN=<redacted> and ROBOT_SECRET=$SECRET_VALUE; icon@2x.png; python@3.12\n"
                   "sha 3f2a9c1d8e7b6a5f4e3d2c1b0a9f8e7d6c5b4a39 in a commit line\n")
        rc, out, _ = self.run_scan("--tree")
        self.assertEqual(rc, 0, out)

    def test_ignored_and_binary_files_skipped(self):
        self.write(".gitignore", "secret_dir/\n")  # replaces the default written by setUp
        self.write("secret_dir/x.txt", CONTENT[0][2])
        with open(os.path.join(self.root, "b.bin"), "wb") as f:
            f.write(b"\0\0" + CONTENT[0][2].encode())
        rc, out, _ = self.run_scan("--tree")
        self.assertEqual(rc, 0, out)

    def test_max_lines(self):
        self.write("big.py", "x = 1\n" * 11 + "x = 1")
        rc, out, _ = self.run_scan("--max-lines", "10", "--tree")
        self.assertEqual(rc, 1)
        self.assertIn("big.py:12: MAX-LINES", out)

    def test_docs_md_is_not_a_runtime_path(self):
        rc, out, _ = self.run_scan("--paths-only", "docs/evidence/notes.md", "fixtures/synthetic/a.json")
        self.assertEqual(rc, 0, out)
        rc, out, _ = self.run_scan("--paths-only", "docs/evidence/raw/notes.md", "docs/evidence/run.log")
        self.assertEqual(out.count(":0: PATH-RUNTIME"), 2, out)

    def test_sha256_manifest_lines_are_clean_but_only_there(self):
        # digest of a file named secret_*.txt inside a *.sha256 manifest: names a file, not a key
        line = HEX64 + "  ops/secret_file_list.txt"
        self.write("files.sha256", "# header\n" + line)
        rc, out, _ = self.run_scan("--tree")
        self.assertEqual(rc, 0, out)
        # the same line in a non-manifest file, or with a key-like prefix, is still a finding
        self.write("notes.txt", line)
        self.write("other.sha256", KEY_PREFIX + HEX64)
        rc, out, _ = self.run_scan("--tree")
        self.assertEqual(rc, 1, out)
        self.assertIn("notes.txt:1: BLOB-NEAR-KEY", out)
        self.assertIn("other.sha256:1: BLOB-NEAR-KEY", out)

    def test_denylist_path_can_come_from_the_environment(self):
        other = os.path.join(self.tmp, "elsewhere.txt")
        with open(other, "w") as f:
            f.write("plugh" + "-xyzzy-42\n")
        self.write("a.txt", "notes on " + "PLUGH" + "-Xyzzy-42 here")
        rc, out, err = self.run_scan("--tree", env={"AIBRAIN_DENYLIST": other})
        self.assertEqual(rc, 1, out)
        self.assertIn("a.txt:1: DENYLIST", out)
        self.assertNotIn("xyzzy", (out + err).lower())

    def test_no_denylist_is_fine(self):
        self.write("a.txt", "hello " + DENY_LITERAL)
        rc, out, _ = self.run_scan("--tree", home=self.tmp)  # HOME without the denylist file
        self.assertEqual(rc, 0, out)


@unittest.skipUnless(shutil.which("git") and subprocess.run(["git", "--version"], stdout=subprocess.DEVNULL,
                                                            stderr=subprocess.DEVNULL).returncode == 0, "git missing")
class TestGitModes(ScanBase):
    def git(self, *a):
        subprocess.run(["git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@localhost"] + list(a),
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def test_staged_and_history(self):
        self.git("init", "-q")
        self.write("ok.txt", "nothing here")
        self.git("add", "ok.txt")
        rc, out, _ = self.run_scan("--staged")
        self.assertEqual(rc, 0, out)
        self.write("leak.txt", CONTENT[0][2])
        self.git("add", "leak.txt")
        rc, out, err = self.run_scan("--staged")
        self.assertEqual(rc, 1)
        self.assertIn("leak.txt:1: SK-ANT", out)
        self.assertNotIn("Zq8", out + err)
        self.git("commit", "-q", "-m", "x", "--no-verify")
        os.remove(os.path.join(self.root, "leak.txt"))
        self.git("rm", "-q", "--cached", "leak.txt")
        self.git("commit", "-q", "-m", "y", "--no-verify")
        rc, out, _ = self.run_scan("--history")
        self.assertEqual(rc, 1, out)
        self.assertIn("leak.txt@", out)
        self.assertNotIn("Zq8", out)

    def test_history_scans_an_added_line_that_looks_like_a_diff_header(self):
        # a content line "++ ..." shows in the patch as "+++ ...": it must not reset the file name
        self.git("init", "-q")
        self.write("notes.txt", "++ b/other.txt\n" + CONTENT[0][2])
        self.git("add", "notes.txt")
        self.git("commit", "-q", "-m", "x", "--no-verify")
        rc, out, _ = self.run_scan("--history")
        self.assertEqual(rc, 1, out)
        self.assertIn("notes.txt@", out)
        self.assertIn(": SK-ANT", out)
        self.assertNotIn("Zq8", out)

    def test_history_scans_a_file_whose_name_git_would_quote(self):
        self.git("init", "-q")
        names = ["a name with spaces.txt", "caf" + chr(0xE9) + ".txt", "tab" + chr(9) + "bed.txt"]
        for name in names:
            self.write(name, CONTENT[0][2])
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x", "--no-verify")
        rc, out, _ = self.run_scan("--history")
        self.assertEqual(rc, 1, out)
        for name in names:
            self.assertIn(name + "@", out)
        self.assertEqual(out.count(": SK-ANT"), len(names), out)

    def test_history_checks_the_path_of_an_empty_or_renamed_file(self):
        self.git("init", "-q")
        os.makedirs(os.path.join(self.root, "creds"))
        open(os.path.join(self.root, "creds", "empty.env"), "w").close()
        self.write("plain.txt", "nothing here\nat all\n")
        self.git("add", "-f", "-A")
        self.git("commit", "-q", "-m", "x", "--no-verify")
        self.git("mv", "plain.txt", "moved.db")
        self.git("commit", "-q", "-m", "y", "--no-verify")
        rc, out, _ = self.run_scan("--history")
        self.assertEqual(rc, 1, out)
        self.assertIn("creds/empty.env", out)
        self.assertIn("moved.db", out)

    def test_sha256_at_name_is_not_a_manifest_outside_history(self):
        # the path@commit strip applies to history names only
        self.git("init", "-q")
        self.write("keys.sha256@a.txt", HEX64 + "  api_key")
        self.git("add", "keys.sha256@a.txt")
        rc, out, _ = self.run_scan("--staged")
        self.assertEqual(rc, 1, out)
        self.assertIn("keys.sha256@a.txt:1: BLOB-NEAR-KEY", out)

    def test_unscanned_text_is_reported_in_staged_and_tree(self):
        # a text file hidden behind a NUL byte is a finding; known binary types are not
        self.git("init", "-q")
        for name, data in (("notes.txt", b"\0plain text\n"), ("pic.png", b"\x89PNG\0\0"), ("blob.dat", b"\0\1\2")):
            with open(os.path.join(self.root, name), "wb") as f:
                f.write(data)
        self.write(".gitattributes", "*.dat binary")
        self.git("add", "notes.txt", "pic.png", "blob.dat", ".gitattributes")
        for mode in ("--staged", "--tree"):
            rc, out, _ = self.run_scan(mode)
            self.assertEqual(rc, 1, mode + out)
            self.assertIn("notes.txt:0: SKIPPED-BINARY", out)
            self.assertNotIn("pic.png", out)
            self.assertNotIn("blob.dat", out)

    def test_history_keeps_the_sha256_manifest_exemption(self):
        # regression: history findings are named path@commit, and the manifest exemption must still apply
        # there (a committed checksum manifest once failed the history scan).
        self.git("init", "-q")
        self.write("files.sha256", "# header\n" + HEX64 + "  ops/secret_file_list.txt\n")
        self.git("add", "files.sha256")
        self.git("commit", "-q", "-m", "m", "--no-verify")
        rc, out, _ = self.run_scan("--history")
        self.assertEqual(rc, 0, out)
        self.write("other.sha256", KEY_PREFIX + HEX64 + "\n")
        self.git("add", "other.sha256")
        self.git("commit", "-q", "-m", "n", "--no-verify")
        rc, out, _ = self.run_scan("--history")
        self.assertEqual(rc, 1, out)
        self.assertIn("other.sha256@", out)
        self.assertNotIn("files.sha256@", out)


if __name__ == "__main__":
    unittest.main()
