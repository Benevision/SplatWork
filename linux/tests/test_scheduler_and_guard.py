"""Unit tests for extracted JobManager scheduler rules and DivergenceGuard (no torch required)."""
from __future__ import annotations

import math
from types import SimpleNamespace

from splatworker import scheduler as sched
from splatworker.slots import Slot
from splatworker.trainer import DivergenceGuard


def _job(jid: str, priority: int = 0, **spec):
    return SimpleNamespace(id=jid, spec=spec, status={"priority": priority})


def test_pick_next_queued_priority_and_fifo_ties():
    jobs = {
        "a": _job("a", priority=0, kind="train"),
        "b": _job("b", priority=5, kind="train"),
        "c": _job("c", priority=5, kind="train"),
        "d": _job("d", priority=10, kind="process"),
    }
    assert sched.pick_next_queued(["a", "b", "c", "d"], jobs, lambda j: j.spec["kind"] == "train") == "b"
    assert sched.pick_next_queued(["a", "c", "b"], jobs, lambda j: j.spec["kind"] == "train") == "c"
    assert sched.pick_next_queued(["a", "b", "c", "d"], jobs, lambda j: True) == "d"
    assert sched.pick_next_queued(["a"], jobs, lambda j: j.spec["kind"] == "process") is None


def test_slot_accepts_job_slow_slot_pin_and_gsplat_cuda_only():
    fast = Slot(key=0, cuda=0, vulkan=0, slow=False, slower=False)
    slow = Slot(key="vk:0", cuda=None, vulkan=1, slow=True, slower=True)
    slots = [fast, slow]

    # Slow slot stays idle while fast slot is free, and only accepts train once fast is busy.
    assert not sched.slot_accepts_job(
        slow, "j1", {"kind": "train"}, lease_mode=False, reserved={}, slots=slots, running={}, leases={}, fits_fn=lambda _: True
    )
    assert sched.slot_accepts_job(
        slow, "j1", {"kind": "train"}, lease_mode=False, reserved={}, slots=slots, running={0: "j0"}, leases={}, fits_fn=lambda _: True
    )
    # Slow slot refuses gsplat (needs CUDA) and refuses jobs that don't fit its memory.
    assert not sched.slot_accepts_job(
        slow, "j1", {"kind": "train", "trainer": "gsplat"}, lease_mode=False, reserved={}, slots=slots, running={0: "j0"}, leases={}, fits_fn=lambda _: True
    )
    assert not sched.slot_accepts_job(
        slow, "j1", {"kind": "train"}, lease_mode=False, reserved={}, slots=slots, running={0: "j0"}, leases={}, fits_fn=lambda _: False
    )
    # Pinned migration job only accepted by target slot.
    assert sched.slot_accepts_job(
        fast, "j1", {"kind": "train", "pin": fast.id}, lease_mode=False, reserved={0: "j1"}, slots=slots, running={}, leases={}, fits_fn=lambda _: True
    )
    assert not sched.slot_accepts_job(
        fast, "j2", {"kind": "train"}, lease_mode=False, reserved={0: "j1"}, slots=slots, running={}, leases={}, fits_fn=lambda _: True
    )
    # Lease mode routes process jobs to CPU pool, not GPU worker loops.
    assert not sched.slot_accepts_job(
        fast, "p1", {"kind": "process"}, lease_mode=True, reserved={}, slots=slots, running={}, leases={}, fits_fn=lambda _: True
    )


def test_why_job_never_runs_and_home_slot_balancing():
    vk_only = Slot(key="vk:0", cuda=None, vulkan=0, slow=False)
    cuda0 = Slot(key=0, cuda=0, vulkan=0, slow=False)
    cuda1 = Slot(key=1, cuda=1, vulkan=1, slow=False)

    assert "NVIDIA" in (sched.why_job_never_runs({"kind": "train", "trainer": "gsplat"}, lease_mode=False, slots=[vk_only]) or "")
    assert "GPU missing" in (sched.why_job_never_runs({"kind": "train", "slot": "missing"}, lease_mode=False, slots=[cuda0]) or "")
    assert sched.why_job_never_runs({"kind": "train", "trainer": "gsplat"}, lease_mode=False, slots=[cuda0]) is None
    assert sched.why_job_never_runs({"kind": "process"}, lease_mode=True, slots=[vk_only]) is None

    assert sched.select_home_slot([cuda0, cuda1], [0, 0, 1]).key == 1
    assert sched.select_home_slot([cuda0, cuda1], [0, 1]).key == 0
    assert sched.select_home_slot([vk_only], []).key is None
    assert sched.is_quick_job({"request": {"task": "maskpreview"}})
    assert not sched.is_quick_job({"request": {"task": "sfm"}})


def test_divergence_guard_triggers_and_escape_hatch():
    g = DivergenceGuard(enabled=True)
    # Non-finite loss triggers immediately even before step 2000.
    assert "non-finite" in (g.check(50, float("nan"), 10.0, 10.0) or "")
    assert "non-finite" in (g.check(50, 0.1, math.inf, 10.0) or "")

    # Healthy checks establish best_psnr = 22.0; one drop strike resets if recovered.
    g = DivergenceGuard(enabled=True)
    assert g.check(2000, 0.1, 22.0, 22.0, outside_frac_fn=lambda: 0.01) is None
    assert g.check(2500, 0.2, 17.0, 17.5, outside_frac_fn=lambda: 0.01) is None  # strike 1 (>4 dB drop)
    assert g.check(3000, 0.1, 21.0, 20.5, outside_frac_fn=lambda: 0.01) is None  # recovered -> strikes reset
    assert g.check(3500, 0.2, 16.0, 17.0, outside_frac_fn=lambda: 0.01) is None  # strike 1 again
    err = g.check(4000, 0.3, 15.0, 16.0, outside_frac_fn=lambda: 0.01)           # strike 2 -> abort
    assert err is not None and "fell" in err

    # Out-of-bounds splat drift (> 50%) triggers abort.
    g2 = DivergenceGuard(enabled=True)
    err2 = g2.check(2000, 0.1, 20.0, 20.0, outside_frac_fn=lambda: 0.65)
    assert err2 is not None and "left the scene bounds" in err2

    # Disabled guard never aborts.
    off = DivergenceGuard(enabled=False)
    assert off.check(50, float("nan"), float("nan"), float("nan"), outside_frac_fn=lambda: 1.0) is None
