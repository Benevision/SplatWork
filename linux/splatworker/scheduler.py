"""Pure queue and slot scheduling rules extracted from JobManager (ROADMAP milestone 2).

Kept stateless and free of threading / filesystem / FastAPI dependencies so scheduling,
slot eligibility, priority ordering, and home-slot balancing can be unit-tested in isolation.
"""
from __future__ import annotations

import collections
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .slots import Slot


def is_quick_job(spec: Dict[str, Any]) -> bool:
    """Short interactive processing (e.g. mask preview): its own lane, never behind a camera solve."""
    return (spec.get("request") or {}).get("task") == "maskpreview"


def slot_accepts_job(
    slot: Slot,
    job_id: Optional[str],
    spec: Dict[str, Any],
    *,
    lease_mode: bool,
    reserved: Dict[Any, str],
    slots: Sequence[Slot],
    running: Dict[Any, str],
    leases: Dict[Any, Any],
    fits_fn: Callable[[Slot], bool],
) -> bool:
    """Whether ``slot`` may start the queued job described by ``(job_id, spec)`` right now."""
    kind = spec.get("kind")
    if lease_mode and kind == "process":
        return False                 # the CPU pool runs it (gpulease.py)
    pin = spec.get("pin")            # moving to a faster slot (migration)
    if pin:
        return pin == slot.id
    res = reserved.get(slot.key)
    if res and res != job_id:
        return False                 # held for a job moving here
    named = spec.get("slot")
    if named:
        return named == slot.id
    if not slot.takes_kind(kind):
        return False
    if kind == "train" and slot.slower and not fits_fn(slot):
        return False
    if kind == "train" and spec.get("trainer") == "gsplat" and slot.cuda is None and slot.key is not None:
        return False                 # a GPU only the Vulkan trainer can use
    if slot.slow:
        # A slower GPU starts a waiting train job only while every faster GPU is busy; the job
        # moves to a faster one when it frees up.
        if kind != "train":
            return False
        fast = [s for s in slots if not s.slow and s.takes_kind("train")]
        return all(s.key in running or s.key in reserved or s.key in leases for s in fast)
    return True


def why_job_never_runs(spec: Dict[str, Any], *, lease_mode: bool, slots: Sequence[Slot]) -> Optional[str]:
    """Why no slot here could ever start this queued job, or None (it only waits for a busy GPU)."""
    kind = spec.get("kind")
    if kind == "pipeline" or (lease_mode and kind == "process"):
        return None
    want = spec.get("pin") or spec.get("slot")
    cands = [s for s in slots if (not want or s.id == want) and s.takes_kind(kind)]
    if kind == "train" and spec.get("trainer") == "gsplat":
        cands = [s for s in cands if s.cuda is not None or s.key is None]
    if cands:
        return None
    if want and not any(s.id == want for s in slots):
        return f"waiting: GPU {want} isn't one of this worker's GPUs"
    return f"waiting: no GPU here can run a {kind} job" + (
        " with gsplat (it needs an NVIDIA GPU)" if spec.get("trainer") == "gsplat" else ""
    )


def pick_next_queued(
    live_ids: Sequence[str],
    jobs: Dict[str, Any],
    eligible: Callable[[Any], bool],
) -> Optional[str]:
    """Pick the highest-priority eligible queued job id (ties: oldest first in ``live_ids``)."""
    mine = [jid for jid in live_ids if eligible(jobs[jid])]
    if not mine:
        return None
    index = {jid: idx for idx, jid in enumerate(live_ids)}
    return max(mine, key=lambda jid: (int(jobs[jid].status.get("priority") or 0), -index[jid]))


def select_home_slot(slots: Sequence[Slot], cpu_running_slot_keys: Iterable[Any]) -> Slot:
    """Processing-capable slot with the fewest active processing jobs (ties: slot order)."""
    able = [s for s in slots if s.cuda is not None or s.key is None]
    if not able:
        return Slot(key=None)
    load = collections.Counter(cpu_running_slot_keys)
    return min(able, key=lambda s: (load[s.key], slots.index(s)))
