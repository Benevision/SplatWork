"""Stand-ins for command-line programs that run on every platform."""
import os
import sys
from pathlib import Path


def fake_program(folder: Path, name: str, script: Path, pythonpath: str = "") -> Path:
    """A program ``name`` in ``folder`` that runs the Python file ``script`` with this interpreter. Windows can't
    start a file by its ``#!`` line, so there it is a ``.cmd`` file."""
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        exe = folder / f"{name}.cmd"
        exe.write_text(f'@set "PYTHONPATH={pythonpath}"\n@"{sys.executable}" "{script}" %*\n')
    else:
        exe = folder / name
        exe.write_text(f'#!/bin/sh\nPYTHONPATH="{pythonpath}" exec "{sys.executable}" "{script}" "$@"\n')
        exe.chmod(0o755)
    assert os.access(exe, os.X_OK)
    return exe
