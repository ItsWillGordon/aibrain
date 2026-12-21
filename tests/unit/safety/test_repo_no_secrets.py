"""No secrets, handles or runtime data in the repository.

Every file that would be published (the tracked files in a git checkout, plus every file that
.gitignore does not exclude, so a plain copy is covered too) is run through
ops/gate/secrets_scan.py's own Scanner (its rules and allow-list; nothing is re-implemented here)
and must give 0 findings. The scan must also bite: fixtures built at run time in a temporary git
repository (a phone number, a message handle, a non-example email, an API-key-shaped token, a PEM
header, a tracked runtime path) are each caught, by the library function and by the CLI
(`--staged`, exit 1); a clean fixture is not. No secret, phone number or handle is written in
this file: every fixture is assembled from parts at run time.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SCAN = ROOT / "ops" / "gate" / "secrets_scan.py"
HAVE_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAVE_GIT, reason="git is not installed")
Finding = tuple[str, int, str]


def _load_scan() -> ModuleType:
    spec = importlib.util.spec_from_file_location("aibrain_secrets_scan", SCAN)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=False,
        timeout=60,
    )


def tracked_files(root: Path) -> list[str]:
    """Tracked paths of the git checkout at `root`; [] when it is not one (or git is missing)."""
    if not HAVE_GIT or not (root / ".git").exists():
        return []
    ls = _git(root, "ls-files", "-z")
    if ls.returncode != 0:
        return []
    return sorted(p for p in ls.stdout.decode("utf-8", "replace").split("\0") if p)


def published_files(root: Path) -> list[str]:
    """Tracked files plus every file .gitignore does not exclude (a plain copy has only those)."""
    ss = _load_scan()
    names = set(tracked_files(root))
    names.update(rel for rel, _ in ss.walk_files(str(root)))
    return sorted(names)


def scan_published(root: Path) -> list[Finding]:
    """The secrets_scan Scanner over every published path at `root` (path rules too)."""
    ss = _load_scan()
    sc = ss.Scanner(str(root))
    sc.report_skips = True  # an unreadable non-binary blob is a finding, as in --tree
    for rel in published_files(root):
        full = root / rel
        if full.is_symlink() or not full.is_file():
            continue  # a tracked-but-deleted path has no content to leak
        sc.check_path(rel)
        with open(full, "rb") as f:
            sc.scan_bytes(rel, f.read(ss.MAX_BYTES + 1))
    return sorted(set(sc.findings))


def _digits(n: int, seed: int = 3) -> str:
    return "".join(str((i * 7 + seed) % 10) for i in range(n))


def _phone() -> str:
    return "+" + "1" + _digits(10)


def _fixtures() -> dict[str, tuple[str, str, str]]:
    """name -> (tracked path, file text, expected rule). Built at run time, never literal."""
    phone = _phone()
    tail = "A1b2C3d4" * 3
    return {
        "phone": ("notes/contact.txt", "call " + phone + " later\n", "E164-PHONE"),
        "handle": (
            "notes/handle.txt",
            "target = " + "SM" + "S" + ";-;" + phone + "\n",
            "MESSAGE-HANDLE",
        ),
        "email": (
            "notes/mail.txt",
            "owner is " + "someone" + "@" + "corp" + "." + "com" + "\n",
            "EMAIL",
        ),
        "api_key": ("notes/key.txt", "k = " + "sk" + "-" + "ant" + "-" + tail + "\n", "SK-ANT"),
        "pem": (
            "notes/pem.txt",
            "-----" + "BEGIN " + "RSA PRIVATE " + "KEY" + "-----\n",
            "PEM-KEY",
        ),
        "runtime_path": ("state/session.json", "{}\n", "PATH-RUNTIME"),
    }


def _make_repo(tmp_path: Path, name: str, rel: str, text: str) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    assert _git(repo, "init", "-q").returncode == 0
    (repo / ".gitignore").write_text("state/\n", encoding="utf-8")
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    assert _git(repo, "add", ".gitignore").returncode == 0
    assert _git(repo, "add", "-f", rel).returncode == 0  # -f: the runtime path is gitignored
    return repo


def _cli(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("AIBRAIN_DENYLIST", None)
    return subprocess.run(
        [sys.executable, str(SCAN), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )


@pytest.fixture
def quiet_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No owner denylist in the fixtures' scans: the result depends only on the rules."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("AIBRAIN_DENYLIST", raising=False)
    return home


# ---- the real tree ----


def test_published_tree_has_no_secrets_handles_or_runtime_paths() -> None:
    found = scan_published(ROOT)
    assert found == [], found[:20]


def test_scan_reads_the_whole_published_tree() -> None:
    names = published_files(ROOT)
    assert len(names) > 20
    assert "ops/gate/secrets_scan.py" in names
    assert "src/aibrain/core/config.py" in names
    assert not any(n.startswith(".git/") for n in names)


def test_plain_copy_without_git_is_scanned_too(tmp_path: Path, quiet_home: Path) -> None:
    rel, text, rule = _fixtures()["api_key"]
    target = tmp_path / "copy" / rel
    target.parent.mkdir(parents=True)
    target.write_text(text, encoding="utf-8")
    assert tracked_files(tmp_path / "copy") == []
    assert (rel, 1, rule) in scan_published(tmp_path / "copy")


# ---- the scan bites ----


@needs_git
@pytest.mark.parametrize("name", sorted(_fixtures()))
def test_scan_catches_each_fixture(tmp_path: Path, quiet_home: Path, name: str) -> None:
    rel, text, rule = _fixtures()[name]
    repo = _make_repo(tmp_path, name, rel, text)
    rules = {r for f, _, r in scan_published(repo) if f == rel}
    assert rule in rules, (name, rules)


@needs_git
@pytest.mark.parametrize("name", sorted(_fixtures()))
def test_cli_staged_fails_on_each_fixture(tmp_path: Path, quiet_home: Path, name: str) -> None:
    rel, text, rule = _fixtures()[name]
    repo = _make_repo(tmp_path, name, rel, text)
    r = _cli(quiet_home, "--staged", "--root", str(repo))
    if rule == "PATH-RUNTIME":
        # path rules run in --paths-only; --staged covers content only
        r = _cli(quiet_home, "--paths-only", "--root", str(repo), rel)
    assert r.returncode == 1, (name, r.stdout, r.stderr)
    assert rule in r.stdout, (name, r.stdout)


@needs_git
def test_scan_passes_clean_fixtures(tmp_path: Path, quiet_home: Path) -> None:
    clean = (
        "contact example-owner@example.com\n"
        "fixture token example-token-placeholder\n"
        "port 47113 on 127.0.0.1\n"
        "digits " + _digits(8) + " are not a handle\n"
    )
    repo = _make_repo(tmp_path, "clean", "notes/clean.txt", clean)
    assert scan_published(repo) == []
    r = _cli(quiet_home, "--staged", "--root", str(repo))
    assert r.returncode == 0, (r.stdout, r.stderr)


def test_fixtures_are_not_literal_in_this_file() -> None:
    """The test source itself carries no phone number or handle (the tree scan covers it too)."""
    ss = _load_scan()
    sc = ss.Scanner(str(ROOT))
    sc.scan_text("tests/unit/safety/test_repo_no_secrets.py", Path(__file__).read_text("utf-8"))
    assert sorted(set(sc.findings)) == []
