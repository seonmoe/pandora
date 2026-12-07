"""Summarize Pandora diagnostic frame samples without printing raw log lines."""

import argparse
from bisect import bisect_left
from datetime import datetime
import json
import re
from statistics import median

FRAME = re.compile(
    r"\b(\d+(?:\.\d+)?) fps, (\d+(?:\.\d+)?) ms/frame"
    r" \((\d+(?:\.\d+)?) preparing:.*?\),\s*(\d+) draws/frame,"
    r" dropped \d+ (?:draws or dispatches|without a host pipeline) \((\d+) being made\)"
)
PRESENT = re.compile(
    r"present budget: window=(\d+)\b.*?\baccepted=(\d+) status=(\d+) failed=(\d+)"
    r"(?: occluded=(\d+))?"
)
ROOM = re.compile(
    r"the texture queue's room:.*?\+ (\d+) MB kept for render targets"
    r" = \d+ MB against a line of \d+ MB.*?: (.+)"
)
UPLOADS = re.compile(r"texture uploads: (\d+) recorded, (\d+) left out")
TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")
MAX_OFFSET_SECONDS = 0.5


def read_samples(lines):
    frames, budgets, uploads, presents = [], [], [], []
    for line in lines:
        match = FRAME.search(line)
        present = PRESENT.search(line)
        budget = ROOM.search(line)
        upload = UPLOADS.search(line) if "frame account per frame:" in line else None
        if not (match or budget or upload or present):
            continue
        stamp = TIMESTAMP.match(line)
        if not stamp:
            continue
        try:
            time = datetime.fromisoformat(stamp[0]).timestamp()
        except ValueError:
            continue
        if present:
            presents.append((time, tuple(int(v) if v is not None else None for v in present.groups())))
        if match:
            # The meter emits the outcome counts just before the FPS line.
            # Keep both in the same window when a sample is on a boundary.
            if presents and 0 <= time - presents[-1][0] <= MAX_OFFSET_SECONDS:
                presents[-1] = (time, presents[-1][1])
            fps, milliseconds, preparing, draws, building = match.groups()
            frames.append((time, float(fps), float(milliseconds), float(preparing),
                           int(draws), int(building)))
        if budget:
            budgets.append((time, (int(budget[1]), budget[2].startswith("no room"))))
        if upload:
            uploads.append((time, tuple(map(int, upload.groups()))))
    return frames, budgets, uploads, presents


def present_summary(records):
    """Retry outcomes are final. An old status count cannot identify occlusion."""
    accepted = sum(row[1] for row in records)
    status = sum(row[2] for row in records)
    failed = sum(row[3] for row in records)
    occluded = (sum(row[4] for row in records)
                if records and all(row[4] is not None for row in records) else None)
    gap = any(right[0] != left[0] + 1 for left, right in zip(records, records[1:]))
    if status or failed or occluded:
        state = "invalid"
    elif not accepted or gap:
        state = "missing"
    else:
        state = "ok"
    return dict(state=state, reports=len(records), accepted=accepted, status=status,
                failed=failed, occluded=occluded)


def correlate(frames, records):
    """Return at most one diagnostic record per frame window."""
    records = sorted(records)
    stamps = [record[0] for record in records]
    matched = []
    for frame in frames:
        time = frame[0]
        index = bisect_left(stamps, time)
        nearest = min(records[max(0, index - 1):index + 1],
                      key=lambda record: abs(record[0] - time), default=None)
        if nearest is not None and abs(nearest[0] - time) <= MAX_OFFSET_SECONDS:
            matched.append(nearest[1])
    return matched


def summarize(lines, min_draws=1000, slow_ms=200, start=0, end=None):
    frames, budgets, uploads, presents = read_samples(lines)
    origin = frames[0][0] if frames else 0
    world = [frame for frame in frames
             if frame[4] >= min_draws and frame[0] - origin >= start
             and (end is None or frame[0] - origin < end)]
    if not world:
        return {"samples": 0, "benchmark_valid": False, "present": present_summary([])}
    first_world = next(frame[0] for frame in frames if frame[4] >= min_draws)
    selected = [(time, row) for time, row in presents
                if time >= first_world and time - origin >= start
                and (end is None or time - origin < end)]
    present = present_summary([row for _, row in selected])
    covered = {time for time, _ in selected}
    if present["state"] == "ok" and any(frame[0] not in covered for frame in world):
        present["state"] = "missing"
    slow = [frame for frame in world if frame[2] >= slow_ms]
    room = correlate(world, budgets)
    slow_room = correlate(slow, budgets)
    slow_uploads = correlate(slow, uploads)

    return {
        "samples": len(world),
        "benchmark_valid": present["state"] == "ok",
        "present": present,
        "median_fps": round(median(frame[1] for frame in world), 2),
        "median_frame_ms": round(median(frame[2] for frame in world), 2),
        "median_prepare_ms": round(median(frame[3] for frame in world), 2),
        "slow_threshold_ms": slow_ms,
        "slow_samples": len(slow),
        "slow_samples_with_zero_pipelines_building": sum(frame[5] == 0 for frame in slow),
        "budget_samples": len(room),
        "median_target_reserve_mb": median(reserved for reserved, _ in room) if room else None,
        "slow_samples_with_budget": len(slow_room),
        "slow_samples_with_texture_queue_blocked": sum(blocked for _, blocked in slow_room),
        "slow_samples_with_upload_counts": len(slow_uploads),
        "median_slow_uploads_left_out": median(skipped for _, skipped in slow_uploads)
        if slow_uploads else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--min-draws", type=int, default=1000)
    parser.add_argument("--slow-ms", type=float, default=200)
    parser.add_argument("--start", type=float, default=0, help="seconds after the first FPS sample")
    parser.add_argument("--end", type=float, help="exclusive seconds after the first FPS sample")
    args = parser.parse_args()
    if args.min_draws < 0 or args.slow_ms <= 0 or args.start < 0:
        parser.error("min-draws and start must be nonnegative, and slow-ms positive")
    if args.end is not None and args.end <= args.start:
        parser.error("end must be greater than start")
    try:
        with open(args.log, encoding="utf-8-sig", errors="replace") as log:
            report = summarize(log, args.min_draws, args.slow_ms, args.start, args.end)
    except OSError:
        parser.exit(1, "Could not read the log.\n")
    print(json.dumps(report, indent=2))
    if not report["benchmark_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
