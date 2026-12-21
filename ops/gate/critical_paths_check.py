#!/usr/bin/python3
"""Critical-path filter (stdlib, Python 3.9). Reads ops/gate/CRITICAL_PATHS.txt (format: ONE glob per line,
`#` starts a comment, blank lines ignored; {a,b} braces, *, ** and [0-6] classes).

Filter mode prints those of the given changed paths (argv, else stdin) that are critical: a diff that
touches one needs a second, focused review before it merges. It is informational and always exits 0.
Verify mode checks the list itself: every pattern must match at least one file under the root, so a
renamed or deleted safety module cannot silently fall off the list. Exit 1 names each dead pattern.

Usage: critical_paths_check.py [--list FILE] [PATH ...]
       critical_paths_check.py [--list FILE] --verify [ROOT]
"""
from __future__ import annotations

import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_LIST = os.path.join(REPO, "ops", "gate", "CRITICAL_PATHS.txt")


def expand_braces(p):
    m = re.search(r"\{([^{}]*)\}", p)
    if not m:
        return [p]
    out = []
    for alt in m.group(1).split(","):
        out.extend(expand_braces(p[:m.start()] + alt + p[m.end():]))
    return out


def to_regex(pat):
    i, out = 0, []
    while i < len(pat):
        c = pat[i]
        if pat[i:i + 3] == "**/":
            out.append("(?:.*/)?")
            i += 3
            continue
        if pat[i:i + 2] == "**":
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[" and pat.find("]", i + 1) != -1:
            j = pat.find("]", i + 1)
            out.append("[" + pat[i + 1:j] + "]")
            i = j
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("^" + "".join(out) + "$")


def load_patterns(path):
    return [rx for _, rx in load_named_patterns(path)]


def load_named_patterns(path):
    """[(pattern text, compiled regex)] for every expanded pattern of the list file."""
    pats = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                for e in expand_braces(line):   # the whole line is one glob (it may not contain a space)
                    pats.append((e, to_regex(_strip(e))))
    except OSError:
        print("critical_paths_check: %s not found (nothing is critical yet)" % path, file=sys.stderr)
    return pats


def _strip(p):
    """Drop leading "./" segments only (lstrip("./") would also eat the dot of a dotfile)."""
    while p.startswith("./"):
        p = p[2:]
    return p


def tree_files(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", ".venv", "__pycache__"))
        for fn in filenames:
            out.append(os.path.relpath(os.path.join(dirpath, fn), root).replace(os.sep, "/"))
    return out


def verify(list_path, root):
    named = load_named_patterns(list_path)
    if not named:
        print("critical_paths_check: no patterns in %s" % list_path, file=sys.stderr)
        return 1
    files = tree_files(root)
    dead = [text for text, rx in named if not any(rx.match(f) for f in files)]
    for text in dead:
        print("critical_paths_check: pattern matches no file: %s" % text)
    print("critical_paths_check: %d pattern(s), %d dead" % (len(named), len(dead)))
    return 1 if dead else 0


def main(argv):
    list_path = DEFAULT_LIST
    args = list(argv[1:])
    if args[:1] == ["--list"] and len(args) >= 2:
        list_path, args = args[1], args[2:]
    if args[:1] == ["--verify"]:
        return verify(list_path, os.path.abspath(args[1]) if len(args) > 1 else REPO)
    paths = args or ([ln.strip() for ln in sys.stdin] if not sys.stdin.isatty() else [])
    pats = load_patterns(list_path)
    hits = [p for p in paths if p and any(rx.match(_strip(p)) for rx in pats)]
    for p in hits:
        print(p)
    if hits:
        print("critical_paths_check: %d critical path(s): a second review is required" % len(hits), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
