"""Independent pure-Python stdlib HEFT baseline matching the JSON v1 contract."""

from __future__ import annotations

import bisect
import heapq
import json
import sys
from typing import Any

RANK_SCALE = 1_000_000


def _mean_scaled(total: int, count: int) -> int:
    if count <= 0:
        raise ValueError("cannot average over zero elements")
    return (total * RANK_SCALE + count // 2) // count


def _count_common(left: list[str], right: list[str]) -> int:
    i = 0
    j = 0
    common = 0
    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            i += 1
        elif left[i] > right[j]:
            j += 1
        else:
            common += 1
            i += 1
            j += 1
    return common


def _earliest_slot(
    intervals: list[tuple[int, int]],
    available_us: int,
    ready_us: int,
    duration_us: int,
) -> int:
    cursor = ready_us if ready_us > available_us else available_us
    for start, finish in intervals:
        if finish <= cursor:
            continue
        if cursor + duration_us <= start:
            return cursor
        cursor = finish
    return cursor


def _insert_interval(intervals: list[tuple[int, int]], start: int, finish: int) -> None:
    idx = bisect.bisect_left(intervals, (start, finish))
    if idx > 0 and intervals[idx - 1][1] > start:
        raise RuntimeError("interval overlap with previous task")
    if idx < len(intervals) and finish > intervals[idx][0]:
        raise RuntimeError("interval overlap with next task")
    intervals.insert(idx, (start, finish))


def verify_schedule(request: dict[str, Any], assignments: list[dict[str, Any]], makespan_us: int) -> None:
    devices = {d["id"]: d for d in request["devices"]}
    tasks = {t["id"]: t for t in request["tasks"]}
    if len(assignments) != len(tasks):
        raise RuntimeError("assignment count mismatch")

    by_task: dict[str, dict[str, Any]] = {}
    by_device: dict[str, list[tuple[int, int, str]]] = {}
    max_finish = 0
    for a in assignments:
        tid = a["task_id"]
        did = a["device_id"]
        start = a["start_us"]
        finish = a["finish_us"]
        if tid in by_task:
            raise RuntimeError(f"duplicate task assignment: {tid}")
        task = tasks[tid]
        dev = devices[did]
        if did not in task["eligible"] or dev["memory_bytes"] < task["memory_bytes"]:
            raise RuntimeError(f"ineligible or undersized device {did} for {tid}")
        if start < task["arrival_us"] or start < dev["available_us"]:
            raise RuntimeError(f"start time violation for {tid}")
        if finish != start + task["est_duration_us"][did]:
            raise RuntimeError(f"duration mismatch for {tid}")
        by_task[tid] = a
        by_device.setdefault(did, []).append((start, finish, tid))
        if finish > max_finish:
            max_finish = finish

    parents: dict[str, dict[str, int]] = {tid: {} for tid in tasks}
    for e in request["edges"]:
        parents[e["child"]][e["parent"]] = e["transfer_us"]
    for tid, task in tasks.items():
        for pid in task["parents"]:
            parents[tid].setdefault(pid, 0)

    for child_id, pmap in parents.items():
        c = by_task[child_id]
        for pid, xfer in pmap.items():
            p = by_task[pid]
            cost = xfer if p["device_id"] != c["device_id"] else 0
            if c["start_us"] < p["finish_us"] + cost:
                raise RuntimeError(f"precedence violation {pid} -> {child_id}")

    for items in by_device.values():
        items.sort()
        for prev, nxt in zip(items, items[1:]):
            if prev[1] > nxt[0]:
                raise RuntimeError("device interval overlap")

    if makespan_us != max_finish:
        raise RuntimeError("makespan mismatch")


def schedule_heft(request: dict[str, Any]) -> dict[str, Any]:
    """Compute exact HEFT schedule matching fixed-point rank and tie-breaking rules."""
    if request.get("version") != 1:
        raise ValueError("unsupported version")
    if request.get("policy") != "heft":
        raise ValueError("baseline supports only policy 'heft'")

    devices = {d["id"]: d for d in request["devices"]}
    tasks = {t["id"]: t for t in request["tasks"]}
    parents: dict[str, dict[str, int]] = {tid: {} for tid in tasks}
    children: dict[str, dict[str, int]] = {tid: {} for tid in tasks}

    for e in request["edges"]:
        parents[e["child"]][e["parent"]] = e["transfer_us"]
        children[e["parent"]][e["child"]] = e["transfer_us"]
    for tid, task in tasks.items():
        for pid in task["parents"]:
            parents[tid].setdefault(pid, 0)
            children[pid].setdefault(tid, 0)

    feasible: dict[str, list[str]] = {}
    for tid, task in tasks.items():
        elig = sorted(
            did for did in set(task["eligible"]) if devices[did]["memory_bytes"] >= task["memory_bytes"]
        )
        if not elig:
            raise ValueError(f"infeasible task {tid}")
        feasible[tid] = elig

    indeg = {tid: len(ps) for tid, ps in parents.items()}
    topo_heap = [tid for tid, deg in indeg.items() if deg == 0]
    heapq.heapify(topo_heap)
    order: list[str] = []
    while topo_heap:
        node = heapq.heappop(topo_heap)
        order.append(node)
        for ch in children[node]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(topo_heap, ch)
    if len(order) != len(tasks):
        raise ValueError("cycle detected")

    ranks: dict[str, int] = {}
    for tid in reversed(order):
        task = tasks[tid]
        feas = feasible[tid]
        dur_sum = sum(task["est_duration_us"][did] for did in feas)
        w_bar = _mean_scaled(dur_sum, len(feas))
        best_succ = 0
        for ch, xfer in children[tid].items():
            if xfer > 0:
                c_feas = feasible[ch]
                total_pairs = len(feas) * len(c_feas)
                diff_pairs = total_pairs - _count_common(feas, c_feas)
                c_bar = _mean_scaled(xfer * diff_pairs, total_pairs) if diff_pairs > 0 else 0
            else:
                c_bar = 0
            cand = c_bar + ranks[ch]
            if cand > best_succ:
                best_succ = cand
        ranks[tid] = w_bar + best_succ

    calendars: dict[str, list[tuple[int, int]]] = {did: [] for did in devices}
    rem = {tid: len(ps) for tid, ps in parents.items()}
    ready: list[tuple[int, str]] = []
    for tid, deg in rem.items():
        if deg == 0:
            heapq.heappush(ready, (-ranks[tid], tid))

    scheduled: dict[str, dict[str, Any]] = {}
    while ready:
        _, tid = heapq.heappop(ready)
        task = tasks[tid]
        best: tuple[int, int, str] | None = None
        for did in feasible[tid]:
            ready_us = task["arrival_us"]
            for pid, xfer in parents[tid].items():
                p = scheduled[pid]
                cost = xfer if p["device_id"] != did else 0
                arr = p["finish_us"] + cost
                if arr > ready_us:
                    ready_us = arr
            dur = task["est_duration_us"][did]
            start = _earliest_slot(calendars[did], devices[did]["available_us"], ready_us, dur)
            cand = (start + dur, start, did)
            if best is None or cand < best:
                best = cand
        assert best is not None
        finish_us, start_us, dev_id = best
        _insert_interval(calendars[dev_id], start_us, finish_us)
        scheduled[tid] = {
            "task_id": tid,
            "device_id": dev_id,
            "start_us": start_us,
            "finish_us": finish_us,
        }
        for ch in children[tid]:
            rem[ch] -= 1
            if rem[ch] == 0:
                heapq.heappush(ready, (-ranks[ch], ch))

    assignments = sorted(
        scheduled.values(),
        key=lambda a: (a["start_us"], a["finish_us"], a["task_id"]),
    )
    makespan_us = max((a["finish_us"] for a in assignments), default=0)
    verify_schedule(request, assignments, makespan_us)
    return {
        "version": 1,
        "status": "ok",
        "mode": request["mode"],
        "policy": "heft",
        "seed": request["seed"],
        "makespan_us": makespan_us,
        "assignments": assignments,
        "metrics": {
            "task_count": len(tasks),
            "device_count": len(devices),
            "edge_count": len(request["edges"]),
            "schedule_verified": True,
        },
    }


def main() -> int:
    try:
        req = json.loads(sys.stdin.read())
        resp = schedule_heft(req)
        sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
        return 0
    except Exception as exc:  # noqa: BLE001
        err = {
            "version": 1,
            "status": "error",
            "error": {"code": "invalid_input", "message": str(exc)},
        }
        sys.stdout.write(json.dumps(err, separators=(",", ":")) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
