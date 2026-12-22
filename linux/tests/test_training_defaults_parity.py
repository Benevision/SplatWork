"""Parity tests between shared/training_defaults.json and all three trainers (Python, C++, Swift)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from splatworker.config import TrainingConfig
from splatworker.studio.presets import MAC_DEFAULTS, PRESETS

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "shared" / "training_defaults.json"


def _load_schema() -> dict:
    if not SCHEMA_PATH.is_file():
        pytest.skip("shared/training_defaults.json not present")
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-12)
    return a == b


def test_python_worker_defaults_match_schema():
    schema = _load_schema()
    cfg = TrainingConfig()
    expected = {**schema["shared"], **schema["workerDefaults"]}
    mismatches = []
    for key, want in expected.items():
        got = getattr(cfg, key)
        if not _values_equal(got, want):
            mismatches.append(f"{key}: python={got!r} != schema={want!r}")
    assert not mismatches, "Python TrainingConfig diverged from shared/training_defaults.json:\n" + "\n".join(mismatches)


def test_linux_studio_presets_match_schema():
    schema = _load_schema()
    assert MAC_DEFAULTS == schema["clientOverrides"]
    for name, want_cfg in schema["presets"].items():
        assert name in PRESETS, f"missing preset {name!r}"
        assert PRESETS[name]["config"] == want_cfg, f"preset {name!r} diverged: {PRESETS[name]['config']} != {want_cfg}"


def _parse_cpp_defaults(header: Path) -> dict:
    text = header.read_text(encoding="utf-8")
    m = re.search(r"struct TrainConfig\s*\{(.*?)\n\};", text, re.S)
    assert m, "could not locate struct TrainConfig in config.h"
    body = m.group(1)
    out = {}
    pat = re.compile(r"^\s*(?:int64_t|double|bool|std::string)\s+(\w+)\s*=\s*([^;]+);", re.M)
    for name, raw in pat.findall(body):
        val = raw.strip()
        if val == "true":
            out[name] = True
        elif val == "false":
            out[name] = False
        elif val.startswith('"') and val.endswith('"'):
            out[name] = val[1:-1]
        else:
            num = val.replace("'", "")
            out[name] = float(num) if ("." in num or "e" in num.lower()) else int(num)
    return out


def test_vulkan_cpp_defaults_match_schema():
    header = ROOT / "linux" / "vktrain" / "src" / "config.h"
    if not header.is_file():
        pytest.skip("linux/vktrain/src/config.h not present")
    schema = _load_schema()
    cpp = _parse_cpp_defaults(header)
    expected = {**schema["shared"], **schema["workerDefaults"]}
    mismatches = []
    for key, want in expected.items():
        if key not in cpp:
            mismatches.append(f"{key}: missing in config.h")
        elif not _values_equal(cpp[key], want):
            mismatches.append(f"{key}: cpp={cpp[key]!r} != schema={want!r}")
    assert not mismatches, "Vulkan TrainConfig diverged from shared/training_defaults.json:\n" + "\n".join(mismatches)
