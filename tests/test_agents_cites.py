"""Every file, test and record ``AGENTS.md`` cites is there.

``AGENTS.md`` is what an agent reads before it works here, so a rule that points at a file that moved, a test that
was renamed or a record that does not exist sends it the wrong way (aisland rules → "Every Name An `AGENTS.md` Cites
Exists"). Three kinds of citation are checked, the ones that can be read without guessing:

* a path in backticks with a folder and a source extension (``tests/test_x.py``, ``setup/init.py``): a file of this
  project, at that path or below a folder of it, or a file of another project of the workspace;
* a pin on such a path (``tests/test_x.py::TestA::test_b``): every name of the pin is in that file;
* a record number (``§12``): a numbered heading of a page under ``docs/``.

A bare name, a bare file name and a path with a placeholder are not checked. The check needs the other projects
beside this one, so a checkout outside a workspace skips it.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set

import pytest

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
#: Citations that must stay though nothing answers them (a file a rule says must not exist, a file a run writes),
#: each with why. The key is the text between the backticks, or ``§N``.
ALLOWED: Dict[str, str] = {}

_SOURCE = "py|md|yaml|yml|toml|js|ts|tsx|rs|sh|jinja|ipynb"
_PATH = re.compile(rf"^(?P<path>[\w.\-]+(?:/[\w.\-]+)+\.(?:{_SOURCE}))(?:::(?P<pin>[\w:.\[\]\-]+))?$")
_TICK = re.compile(r"`([^`\n]+)`")
#: ``§12`` or ``§8b``; a clause of a standard (``§5.4``) is not a record.
_RECORD = re.compile(r"§(\d+[a-z]?)(?![\w.]*\.\d)")
_HEADING = re.compile(r"^#{1,4} §?(\d+[a-z]?)[. :—-]", re.MULTILINE)
_DECISION = re.compile(r"^0*(\d+)-")


def _in_a_workspace() -> bool:
    return any(WORKSPACE.glob("*/workspace.toml"))


def _project_files() -> List[str]:
    """Every file git tracks in the project, and every new one it does not ignore, as posix paths."""
    return subprocess.run(
        ["git", "-C", str(PROJECT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()


def _find(path: str, files: List[str]) -> Optional[Path]:
    """The file a cited path names: here, below a folder of this project, or in another project."""
    if (PROJECT / path).is_file():
        return PROJECT / path
    for name in files:
        if name.endswith("/" + path):
            return PROJECT / name
    if (WORKSPACE / path).is_file():
        return WORKSPACE / path
    return next((found for found in sorted(WORKSPACE.glob("*/" + path)) if found.is_file()), None)


def _records() -> Set[str]:
    """The record numbers the pages under ``docs/`` head a section with."""
    numbers: Set[str] = set()
    for page in sorted((PROJECT / "docs").rglob("*.md")):
        numbers.update(_HEADING.findall(page.read_text(encoding="utf-8", errors="ignore")))
        named = _DECISION.match(page.name)
        if named:
            numbers.add(named.group(1))
    return numbers


def _missing() -> List[str]:
    files = _project_files()
    records = _records()
    missing: List[str] = []
    text = (PROJECT / "AGENTS.md").read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        where = f"AGENTS.md:{number}"
        for tick in _TICK.findall(line):
            cited = _PATH.match(tick.strip())
            if cited is None or tick.strip() in ALLOWED:
                continue
            found = _find(cited["path"], files)
            if found is None:
                missing.append(f"{where}: `{tick}` — no such file here or in another project")
                continue
            if cited["pin"]:
                source = found.read_text(encoding="utf-8", errors="ignore")
                names = re.split(r"::|\.", cited["pin"].split("[")[0])
                gone = [name for name in names if name and name not in source]
                if gone:
                    missing.append(f"{where}: `{tick}` — {found.name} holds no {', '.join(gone)}")
        if records:
            for record in _RECORD.findall(line):
                if record not in records and f"§{record}" not in ALLOWED:
                    missing.append(f"{where}: §{record} — no page under docs/ has a heading numbered {record}")
    return missing


def test_every_file_test_and_record_the_rulebook_cites_is_there() -> None:
    if not (PROJECT / "AGENTS.md").is_file():
        pytest.skip("the project has no AGENTS.md")
    if not _in_a_workspace():
        pytest.skip("the check reads the other projects of the workspace, and none is beside this checkout")
    missing = _missing()
    assert (
        not missing
    ), "AGENTS.md cites what is not there — fix the citation, or delete the rule if it no longer holds:\n" + "\n".join(
        missing
    )
