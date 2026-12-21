#!/usr/bin/python3
"""Secrets, PII and runtime-data scan (stdlib only, Python 3.9).

Modes: --staged (git index), --tree (walk the repo, works without git), --history (git log -p),
--paths-only [PATH ...] (path rules only), --max-lines N (file-size rule, combinable).
Output is `file:line: RULE-ID` ONLY. The matched text is never printed.
Exit 0 = clean, 1 = findings, 2 = usage or environment error.

Allow-list: ops/gate/secrets_allow.txt, one `RULE path-glob  # reason` per line.
Owner denylist: a file outside the repository ($AIBRAIN_DENYLIST, else
$HOME/Library/Application Support/Aibrain/secrets/git-denylist.txt), read at runtime only. Each
non-empty, non-# line is a case-insensitive fixed-string literal (a name, an address, a device id).
It is never printed, so the words that must stay private are not themselves in the repository.
"""
from __future__ import annotations

import argparse
import fnmatch
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SELF_REL = "ops/gate/secrets_scan.py"  # exempt from the content detectors (its own regex source)
ALLOW_FILE = os.path.join(HERE, "secrets_allow.txt")
MAX_BYTES = 4 * 1024 * 1024
LINE_CAP = 20000  # characters examined per line
SIZE_EXT = (".py", ".sh", ".zsh", ".js", ".swift")  # --max-lines applies to code only

EMAIL_OK_ADDRS = {"noreply@github.com"}
EMAIL_OK_DOMAINS = ("example.com", "example.invalid", "localhost", "users.noreply.github.com")
FILE_EXT_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "heic", "js", "py", "sh", "md", "json",
                 "txt", "css", "html", "swift", "yml", "yaml", "toml", "plist"}

KEYNAME = re.compile(r"(?i)(api[_-]?key|apikey|secret|token|passw(?:or)?d|passwd|auth[_-]?key|credential|"
                     r"private[_-]?key|licen[sc]e[_-]?key)")
BLOB = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9+/_=-])")
HEX_BLOB = re.compile(r"^[0-9a-fA-F]{40,}$")
PLACEHOLDER = re.compile(r"^(?:[$<{%\[.*]|x+$|y+$|todo|none|null|changeme|redacted|your[_-]|example|placeholder)", re.I)

# (rule id, regex, validator(match, line) -> bool or None)
def _robot_ok(m, line):
    v = m.group("val")
    return bool(v) and not PLACEHOLDER.match(v)


def _anth_ok(m, line):
    v = m.group("val")
    return bool(v) and len(v) >= 8 and not PLACEHOLDER.match(v)


def _email_ok(m, line):
    addr = m.group(0).lower()
    if addr in EMAIL_OK_ADDRS:
        return False
    dom = addr.split("@", 1)[1]
    if dom.rsplit(".", 1)[-1] in FILE_EXT_TLDS:
        return False  # e.g. icon@2x.png
    for d in EMAIL_OK_DOMAINS:
        if dom == d or dom.endswith("." + d):
            return False
    return True


def _entropy(s):
    n = float(len(s))
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    return -sum((c / n) * math.log(c / n, 2) for c in freq.values())


RULES = [
    ("SK-ANT", re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"), None),
    ("SK-TOKEN", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9]{20,}"), None),
    # device credentials: a field with a real-looking value, never a placeholder
    ("ROBOT-CRED", re.compile(r"\bROBOT_(?:SECRET|TOKEN)\b[ \t]*[=:][ \t]*['\"]?(?P<val>[^\s'\"]*)"),
     _robot_ok),
    ("ANTHROPIC-ASSIGN", re.compile(r"\bANTHROPIC_[A-Z0-9_]+[ \t]*[=:][ \t]*['\"]?(?P<val>[^\s'\"]*)"), _anth_ok),
    ("PEM-KEY", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"), None),
    ("E164-PHONE", re.compile(r"(?<![\w.+])\+[1-9][0-9]{9,14}(?![0-9])"), None),
    ("US-PHONE", re.compile(r"(?<![\w.+])\+1[ .-]?\(?[0-9]{3}\)?[ .-]?[0-9]{3}[ .-]?[0-9]{4}(?![0-9])"), None),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9-])"), _email_ok),
    # a message-service handle, a message URL or a group chat id
    ("MESSAGE-HANDLE", re.compile(r"(?i)(?:\b(?:[a-z]*Message|SMS);[-+];(?:\+?[0-9]{6,}|[\w.+-]+@|chat[0-9]+)|\b[a-z]*message://[\w+]\S*|\bchat[0-9]{15,}\b)"), None),
    ("KEYCHAIN-DUMP", re.compile(r"(?:^\s*keychain:\s*\"[^\"]*\.keychain|\"(?:svce|acct|labl|gena)\"<blob>=|"
                                 r"class:\s*\"(?:genp|inet)\")"), None),
]


def blob_near_key(line):
    """40+ char hex / high-entropy base64 blob on a line that also names a key-like field."""
    if not KEYNAME.search(line):
        return False
    for m in BLOB.finditer(line):
        b = m.group(0)
        if HEX_BLOB.match(b) and _entropy(b) >= 3.0:
            return True
        if (re.search(r"[0-9]", b) and re.search(r"[a-z]", b) and re.search(r"[A-Z]", b)
                and b.count("/") <= 1 and _entropy(b) >= 4.2):
            return True
    return False


CHECKSUM_LINE = re.compile(r"^[0-9a-f]{64}  [^\s]+$")


def checksum_manifest_line(rel, line, history=False):
    """A `<sha256>  <path>` line inside a *.sha256 manifest names files, not keys; the digest of a file
    called secret_*.txt is not a secret. Only this exact shape is exempt, and only there."""
    base = rel.rsplit("@", 1)[0] if history else rel  # only history findings are named path@commit
    return base.endswith(".sha256") and CHECKSUM_LINE.match(line) is not None


# ------------------------------------------------------------------ gitignore matching
def _glob_to_regex(pat):
    i, n, out = 0, len(pat), []
    while i < n:
        c = pat[i]
        if c == "*":
            if pat[i:i + 2] == "**":
                if pat[i:i + 3] == "**/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pat.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
            else:
                out.append("[" + pat[i + 1:j].replace("\\", "\\\\") + "]")
                i = j
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(pat[i]))
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


class Ignore:
    def __init__(self, lines):
        self.rules = []  # (negate, dir_only, compiled)
        for raw in lines:
            line = raw.rstrip("\n").rstrip()
            if not line or line.startswith("#"):
                continue
            neg = line.startswith("!")
            if neg:
                line = line[1:]
            dir_only = line.endswith("/")
            line = line.rstrip("/")
            anchored = "/" in line
            line = line.lstrip("/")
            rx = _glob_to_regex(line)
            rx = ("^" if anchored else "^(?:.*/)?") + rx + "$"
            self.rules.append((neg, dir_only, re.compile(rx)))

    def _verdict(self, rel, is_dir):
        v = False
        for neg, dir_only, rx in self.rules:
            if dir_only and not is_dir:
                continue
            if rx.match(rel):
                v = not neg
        return v

    def ignored(self, rel, is_dir=False):
        parts = rel.split("/")
        for k in range(1, len(parts)):
            if self._verdict("/".join(parts[:k]), True):
                return True
        return self._verdict(rel, is_dir)


def load_ignore(root):
    for base in (root, REPO):
        p = os.path.join(base, ".gitignore")
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                return Ignore(f.readlines())
    return Ignore([])


# ------------------------------------------------------------------ allowlist and denylist
def load_allow(path=ALLOW_FILE):
    """Lines: `RULE path-glob   # reason`. RULE may be *. Missing file = empty."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                s = raw.split("#", 1)[0].strip()
                parts = s.split()
                if len(parts) == 2:
                    out.append((parts[0], parts[1]))
    except OSError:
        pass
    return out


def allowed(allow, rule, rel, history=False):
    base = rel.rsplit("@", 1)[0] if history else rel  # only history findings are reported as path@commit
    for r, g in allow:
        if r in ("*", rule) and (fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(base, g)):
            return True
    return False


def denylist_path():
    override = os.environ.get("AIBRAIN_DENYLIST")
    if override:
        return override
    home = os.environ.get("HOME", "")
    return os.path.join(home, "Library", "Application Support", "Aibrain", "secrets", "git-denylist.txt")


def load_denylist():
    p = denylist_path()
    lits = []
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if len(s) >= 3 and not s.startswith("#"):
                    lits.append(s.lower())
    except OSError:
        pass
    return lits


# ------------------------------------------------------------------ scanning
class Scanner:
    def __init__(self, root, max_lines=None):
        self.root = root
        self.ignore = load_ignore(root)
        self.allow = load_allow()
        self.deny = load_denylist()
        self.max_lines = max_lines
        self.findings = []  # (file, line, rule)
        self.history = False       # set by mode_history: names are path@commit
        self.report_skips = False  # set by --staged/--tree: unscanned non-binary files are findings
        self.binattrs = load_binary_attrs(root)

    def add(self, rel, line, rule):
        if not allowed(self.allow, rule, rel, self.history):
            self.findings.append((rel, line, rule))

    def check_path(self, rel):
        if self.ignore.ignored(rel, False):
            self.add(rel, 0, "PATH-RUNTIME")
        low = rel.lower()
        for lit in self.deny:
            if lit in low:
                self.add(rel, 0, "DENYLIST")
                break

    def scan_text(self, rel, text, base_line=1):
        exempt = rel == SELF_REL
        for i, line in enumerate(text.splitlines(), base_line):
            self.scan_line(rel, i, line, exempt)

    def scan_line(self, rel, lineno, line, exempt=False):
        line = line[:LINE_CAP]
        if self.deny:
            low = line.lower()
            for lit in self.deny:
                if lit in low:
                    self.add(rel, lineno, "DENYLIST")
                    break
        if exempt:
            return
        for rid, rx, ok in RULES:
            for m in rx.finditer(line):
                if ok is None or ok(m, line):
                    self.add(rel, lineno, rid)
                    break
        if blob_near_key(line) and not checksum_manifest_line(rel, line, self.history):
            self.add(rel, lineno, "BLOB-NEAR-KEY")

    def binary_ok(self, rel):
        """A skipped blob is expected for a known binary extension or a .gitattributes binary/-text pattern."""
        low = rel.lower()
        if low.endswith(BINARY_EXT):
            return True
        name = rel.rsplit("/", 1)[-1]
        for pat in self.binattrs:
            p = pat.lstrip("/")
            if fnmatch.fnmatchcase(rel if "/" in pat else name, p):
                return True
        return False

    def scan_bytes(self, rel, data):
        if len(data) > MAX_BYTES or b"\0" in data[:8192]:
            if self.report_skips and not self.binary_ok(rel):
                self.add(rel, 0, "SKIPPED-BINARY")
            return
        text = data.decode("utf-8", errors="replace")
        self.scan_text(rel, text)
        if self.max_lines is not None and rel.endswith(SIZE_EXT):
            n = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
            if n > self.max_lines:
                self.add(rel, n, "MAX-LINES")


BINARY_EXT = (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".tgz", ".onnx", ".gguf", ".bin", ".pyc", ".so",
              ".dylib", ".wasm")


def load_binary_attrs(root):
    """Patterns that .gitattributes marks `binary` or `-text` (a skipped blob there is not a finding)."""
    pats = []
    try:
        with open(os.path.join(root, ".gitattributes")) as f:
            for ln in f:
                parts = ln.split()
                if len(parts) >= 2 and not parts[0].startswith("#") and ("binary" in parts[1:] or "-text" in parts[1:]):
                    pats.append(parts[0])
    except OSError:
        pass
    return pats


def git(root, *args):
    return subprocess.run(["git", "-C", root] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def in_git(root):
    try:
        return git(root, "rev-parse", "--git-dir").returncode == 0
    except OSError:
        return False


def mode_staged(sc):
    sc.report_skips = True
    r = git(sc.root, "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    if r.returncode != 0:
        print("secrets_scan: not a git repository (use --tree)", file=sys.stderr)
        return False
    for rel in [p for p in r.stdout.decode("utf-8", "replace").split("\0") if p]:
        sc.check_path(rel)
        blob = git(sc.root, "show", ":" + rel)
        if blob.returncode == 0:
            sc.scan_bytes(rel, blob.stdout)
    return True


def walk_files(root, ignore=None):
    """Yield (relpath, fullpath) of non-ignored regular files (shared by the other gate scripts)."""
    ignore = ignore or load_ignore(root)
    for dirpath, dirnames, filenames in os.walk(root):
        reldir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        reldir = "" if reldir == "." else reldir
        dirnames[:] = sorted(d for d in dirnames if d != ".git" and not os.path.islink(os.path.join(dirpath, d))
                             and not ignore.ignored((reldir + "/" + d) if reldir else d, True))
        for fn in sorted(filenames):
            rel = (reldir + "/" + fn) if reldir else fn
            full = os.path.join(dirpath, fn)
            if not os.path.islink(full) and not ignore.ignored(rel, False):
                yield rel, full


def mode_tree(sc):
    sc.report_skips = True
    root = sc.root
    for dirpath, dirnames, filenames in os.walk(root):
        reldir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        reldir = "" if reldir == "." else reldir
        keep = []
        for d in sorted(dirnames):
            rel = (reldir + "/" + d) if reldir else d
            if d == ".git" or os.path.islink(os.path.join(dirpath, d)) or sc.ignore.ignored(rel, True):
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in sorted(filenames):
            rel = (reldir + "/" + fn) if reldir else fn
            full = os.path.join(dirpath, fn)
            if os.path.islink(full) or sc.ignore.ignored(rel, False):
                continue
            try:
                with open(full, "rb") as f:
                    data = f.read(MAX_BYTES + 1)
            except OSError:
                continue
            for lit in sc.deny:
                if lit in rel.lower():
                    sc.add(rel, 0, "DENYLIST")
                    break
            sc.scan_bytes(rel, data)
    return True


def mode_paths(sc, paths):
    if not paths:
        r = git(sc.root, "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
        if r.returncode != 0:
            print("secrets_scan: no paths given and not a git repository", file=sys.stderr)
            return False
        paths = [p for p in r.stdout.decode("utf-8", "replace").split("\0") if p]
    for p in paths:
        rel = os.path.relpath(p, sc.root).replace(os.sep, "/") if os.path.isabs(p) else p
        while rel.startswith("./"):
            rel = rel[2:]
        sc.check_path(rel)
    return True


_HUNK = re.compile(r"^@@ -[0-9]+(?:,([0-9]+))? \+([0-9]+)(?:,([0-9]+))? @@")
_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "a": "\a", "b": "\b", "f": "\f", "r": "\r", "v": "\v"}


def _unquote(name):
    """A path as git prints it in a diff header: plain, or C-quoted in double quotes."""
    if name.endswith("\t"):
        name = name[:-1]  # git ends a header path that holds a space with a tab
    if not (len(name) >= 2 and name.startswith('"') and name.endswith('"')):
        return name
    out, i, body = bytearray(), 0, name[1:-1]
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "01234567":
                out.append(int(body[i + 1:i + 4], 8) & 0xFF)
                i += 4
                continue
            out.extend(_ESCAPES.get(nxt, nxt).encode("utf-8"))
            i += 2
            continue
        out.extend(c.encode("utf-8"))
        i += 1
    return out.decode("utf-8", "replace")


def _header_path(line, prefix):
    """The path of a `+++ b/...` or `rename to ...` header line; None for /dev/null."""
    name = _unquote(line[len(prefix):])
    if prefix == "+++ ":
        if not name.startswith("b/"):
            return None
        name = name[2:]
    return name or None


def _same_name(line):
    """The path of `diff --git a/P b/P` when both sides name the same plain path, else None."""
    rest = line[len("diff --git "):]
    half = (len(rest) - 5) // 2
    if half > 0 and rest == "a/" + rest[2:2 + half] + " b/" + rest[2:2 + half]:
        return rest[2:2 + half]
    return None


def mode_history(sc):
    """Scan every added line of every commit. The parser follows git's own structure: a
    `diff --git` line opens a file header, a `@@` line opens a hunk whose length it states, and
    inside a hunk every line is content whatever it starts with, so an added line that looks like
    a header (`++ ...`, `+++ b/...`) is scanned like any other."""
    sc.history = True
    if not in_git(sc.root):
        print("secrets_scan: not a git repository, no history", file=sys.stderr)
        return True
    p = subprocess.Popen(["git", "-C", sc.root, "-c", "core.quotepath=off", "log", "--all", "-p", "--no-color",
                          "--no-ext-diff", "--format=@@COMMIT %h"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    commit, rel, lineno = "", None, 0
    old_left = new_left = 0  # lines of the current hunk still to come
    in_header = False
    seen_paths = set()

    def note_path(name):
        if name and name not in seen_paths:
            seen_paths.add(name)
            sc.check_path(name)

    for raw in p.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if old_left > 0 or new_left > 0:  # hunk content: never a header
            if line.startswith("+"):
                if rel:
                    sc.scan_line(rel + "@" + commit, lineno, line[1:], rel == SELF_REL)
                lineno += 1
                new_left -= 1
            elif line.startswith("-"):
                old_left -= 1
            elif line.startswith("\\"):
                pass  # "\ No newline at end of file"
            else:
                lineno += 1
                old_left -= 1
                new_left -= 1
            continue
        if line.startswith("@@COMMIT "):
            commit, rel, in_header = line[9:], None, False
            continue
        if line.startswith("diff --git "):
            rel, in_header = _same_name(line), True
            note_path(rel)
            continue
        m = _HUNK.match(line)
        if m and (in_header or rel):
            in_header = False
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            lineno = int(m.group(2))
            new_left = int(m.group(3)) if m.group(3) is not None else 1
            continue
        if in_header:
            if line.startswith("+++ "):
                rel = _header_path(line, "+++ ")
                note_path(rel)
            elif line.startswith("rename to "):
                rel = _header_path(line, "rename to ")
                note_path(rel)
    p.wait()
    if p.returncode not in (0, None):
        err = p.stderr.read().decode("utf-8", "replace")
        if "does not have any commits" in err or "bad default revision" in err:
            return True
        print("secrets_scan: git log failed", file=sys.stderr)
        return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--tree", action="store_true")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--paths-only", action="store_true")
    ap.add_argument("--max-lines", type=int, default=None, metavar="N")
    ap.add_argument("--root", default=REPO, help="repository root (default: this repo)")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args(argv)
    if not (a.staged or a.tree or a.history or a.paths_only):
        if a.max_lines is None:
            ap.error("choose one of --staged --tree --history --paths-only")
        a.tree = True
    root = os.path.abspath(a.root)
    sc = Scanner(root, a.max_lines)
    ok = True
    if a.staged:
        ok = mode_staged(sc) and ok
    if a.tree:
        ok = mode_tree(sc) and ok
    if a.history:
        ok = mode_history(sc) and ok
    if a.paths_only:
        ok = mode_paths(sc, a.paths) and ok
    if not ok:
        return 2
    for rel, line, rule in sorted(set(sc.findings)):
        print("%s:%d: %s" % (rel, line, rule))
    counts = {}
    for _, _, rule in set(sc.findings):
        counts[rule] = counts.get(rule, 0) + 1
    summary = ", ".join("%s=%d" % kv for kv in sorted(counts.items()))
    print("secrets_scan: %d finding(s)%s" % (len(set(sc.findings)), (" [" + summary + "]") if summary else ""))
    return 1 if sc.findings else 0


if __name__ == "__main__":
    sys.exit(main())
