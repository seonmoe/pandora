#!/usr/bin/env python3
"""Join diagnostic frame, packet and list checkout records to the DXGI clock."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from enum import IntEnum
from itertools import accumulate
import json
from pathlib import Path
import struct
import sys


class Kind(IntEnum):
    FRAME = 1
    ORIGIN_SENT = 2
    ORIGIN = 3
    PRESENT_SENT = 4
    PRESENT = 5
    RECORD_BEGIN = 6
    RECORD_END = 7
    PACKET_LIST = 8
    SUBMIT_LIST = 9
    SUBMIT = 10
    EXECUTE = 11
    CLOSE = 12
    COMMAND = 13
    DESCRIPTOR = 14
    RESOURCE = 15
    LOCK = 16
    GPU_WAIT = 17
    FLIP = 18
    DXGI = 19
    WALKER = 20
    THREAD_CPU = 21
    FREQUENCY = 22
    PACKET = 23
    READY = 24
    FIFO = 25
    FRAME_LIST = 26
    TEXTURE_COMPARE = 27
    JOB_SENT = 28
    JOB_BEGIN = 29
    JOB_END = 30
    JOB_WAIT_BEGIN = 31
    JOB_WAIT_END = 32


UNKNOWN = (1 << 64) - 1
RECORD = struct.Struct('<5Q')


@dataclass(frozen=True, slots=True)
class Event:
    kind: Kind
    start: int
    end: int
    a: int
    b: int
    tid: int


class TraceError(ValueError):
    pass


class Trace:
    def __init__(self, events, hot=None):
        self.by_id = defaultdict(list)
        self.by_kind = defaultdict(list)
        self.packet_lists = defaultdict(list)
        self.lanes = defaultdict(list)
        self.previous_job = {}
        last_job = {}
        for event in sorted(events, key=lambda e: (e.start, e.end)):
            self.by_id[event.kind, event.a].append(event)
            self.by_kind[event.kind].append(event)
            self.lanes[event.tid].append(event)
            if event.kind == Kind.PACKET_LIST:
                self.packet_lists[event.b].append(event.a)
            if event.kind == Kind.JOB_BEGIN:
                previous = last_job.get(event.tid)
                if previous is not None and previous.b == event.b:
                    self.previous_job[event.a] = previous
            if event.kind == Kind.JOB_END:
                last_job[event.tid] = event
        self.starts = {tid: [event.start for event in lane] for tid, lane in self.lanes.items()}
        self.ends = {tid: list(accumulate((event.end for event in lane), max)) for tid, lane in self.lanes.items()}
        self.hot = hot or {}
        self.hot_starts = {tid: list(reversed(list(accumulate((p[0] for p in reversed(chunks)), min))))
                           for tid, chunks in self.hot.items()}
        self.hot_ends = {tid: list(accumulate((p[1] for p in chunks), max)) for tid, chunks in self.hot.items()}

    def between(self, tid, start, end):
        times = self.starts[tid]
        return self.lanes[tid][bisect_left(times, start):bisect_left(times, end)]

    def overlapping(self, tid, start, end):
        first = bisect_right(self.ends[tid], start)
        last = bisect_left(self.starts[tid], end)
        yield from (event for event in self.lanes[tid][first:last] if event.end > start)

    def hot_slices(self, tid, start, end):
        first = bisect_right(self.hot_ends.get(tid, ()), start)
        last = bisect_left(self.hot_starts.get(tid, ()), end)
        for before, after, data in self.hot.get(tid, ())[first:last]:
            if before < end and start < after:
                choose = self.hot_mask(data) & (data[:, 1] < end) & (data[:, 2] > start)
                if choose.any():
                    yield data[choose, :3]

    @staticmethod
    def hot_mask(data):
        kind = data[:, 0]
        return (kind == Kind.COMMAND) | (kind == Kind.DESCRIPTOR) | (kind == Kind.LOCK)

    @staticmethod
    def events(data, tid):
        return (Event(Kind(int(k)), int(a), int(b), int(x), int(y), tid) for k, a, b, x, y in data)


def load(trace_dir, start_seconds, end_seconds, present_csv):
    import numpy as np

    files = sorted(path for path in trace_dir.glob('*.qpc') if path.stat().st_size)
    if not files:
        raise TraceError('Trace directory contains no thread records')
    with files[0].open('rb') as file:
        kind, _, _, hz, _ = RECORD.unpack(file.read(RECORD.size))
    if kind != Kind.FREQUENCY or not hz:
        raise TraceError('Missing QPC calibration')
    with present_csv.open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise TraceError('DXGI capture has no Present intervals')
    anchor = rows[0]
    origin = round(int(anchor['start_qpc']) - float(anchor['sec']) * hz)
    lo, hi = origin + round(start_seconds * hz), origin + round(end_seconds * hz)
    successful = sorted(int(row['start_qpc']) for row in rows if row['hresult'] == '0')
    events = []
    hot = defaultdict(list)
    for path in files:
        size = path.stat().st_size
        if size % RECORD.size:
            raise TraceError(f'Partial record in {path.name}')
        with path.open('rb') as file:
            header, _, _, frequency, thread = RECORD.unpack(file.read(RECORD.size))
        if header != Kind.FREQUENCY or frequency != hz or thread != int(path.stem):
            raise TraceError(f'Inconsistent QPC header in {path.name}')
        if size == RECORD.size:
            continue
        records = np.memmap(path, mode='r', dtype='<u8', offset=RECORD.size, shape=(size // RECORD.size - 1, 5))
        # Hot scopes are read only for the selected lane intervals. Keeping
        # Python objects for every command in a long trace exhausts memory.
        for first in range(0, len(records), 65536):
            chunk = records[first:first + 65536]
            before, after = int(chunk[:, 1].min()), int(chunk[:, 2].max())
            if after < lo - hz or before >= hi + hz:
                continue
            measured = Trace.hot_mask(chunk)
            choose = ~measured & (chunk[:, 2] >= lo - hz) & (chunk[:, 1] < hi + hz)
            events.extend(Trace.events(chunk[choose], thread))
            if measured.any():
                hot[thread].append((before, after, chunk))
    return Trace(events, hot), lo, hi, hz, successful


PRIORITY = {
    Kind.COMMAND: (1, 'recording'),
    Kind.SUBMIT: (2, 'close_and_submit'),
    Kind.EXECUTE: (3, 'close_and_submit'),
    Kind.CLOSE: (3, 'close_and_submit'),
    Kind.PRESENT: (4, 'present'),
    Kind.DXGI: (5, 'dxgi_opaque'),
    Kind.DESCRIPTOR: (6, 'descriptors'),
    Kind.RESOURCE: (7, 'resource_checks'),
    Kind.TEXTURE_COMPARE: (8, 'texture_compare'),
    Kind.FIFO: (8, 'fifo'),
    Kind.LOCK: (9, 'lock_acquisition'),
    Kind.GPU_WAIT: (10, 'gpu_wait'),
    Kind.FLIP: (10, 'gpu_wait'),
}


def apportion(start, end, events, default='unattributed'):
    """Sweep nested scopes and subtract the union of overlapping GPU waits."""
    boundaries = [(start, 0, default, 1), (end, 0, default, -1)]
    for event in events:
        first, last = max(event.start, start), min(event.end, end)
        if first < last and event.kind in PRIORITY:
            rank, name = PRIORITY[event.kind]
            boundaries.extend(((first, rank, name, 1), (last, rank, name, -1)))
    active = Counter()
    totals = Counter()
    previous = start
    for at, rank, name, delta in sorted(boundaries):
        if at > previous:
            totals[max(active)[1]] += at - previous
        active[rank, name] += delta
        if active[rank, name] == 0:
            del active[rank, name]
        previous = at
    return totals


def one(events, name):
    if len(events) != 1:
        raise TraceError(f'{name} has {len(events)} matches')
    return events[0]


def slice_lane(trace, tid, start, end, default):
    if start >= end:
        return Counter()
    hot = list(trace.hot_slices(tid, start, end))
    cold = trace.overlapping(tid, start, end)
    if not hot:
        return apportion(start, end, cold, default)

    # Apply the same nested-scope priority without expanding the hot path
    # into Python objects. Its trace can have millions of scopes per second.
    import numpy as np

    other = [(event.kind, event.start, event.end) for event in cold if event.kind in PRIORITY]
    if other:
        hot.append(np.asarray(other, dtype='<u8'))
    spans = np.concatenate(hot)
    left = np.maximum(spans[:, 1], start)
    right = np.minimum(spans[:, 2], end)
    points = np.unique(np.concatenate((np.asarray([start, end], dtype='<u8'), left, right)))
    lengths = np.diff(points)
    starts = np.searchsorted(points, left)
    ends = np.searchsorted(points, right)
    assigned = np.zeros(len(lengths), dtype='uint8')
    ordered = sorted(set(PRIORITY.values()))
    for label, priority in enumerate(ordered, 1):
        kinds = [kind for kind, value in PRIORITY.items() if value == priority]
        chosen = np.isin(spans[:, 0], kinds) & (left < right)
        if chosen.any():
            opens = np.bincount(starts[chosen], minlength=len(points))
            closes = np.bincount(ends[chosen], minlength=len(points))
            assigned[np.cumsum(opens - closes)[:-1] > 0] = label
    totals = Counter()
    for label, name in enumerate([default, *(name for _, name in ordered)]):
        elapsed = int(lengths[assigned == label].sum())
        if elapsed:
            totals[name] += elapsed
    return totals


def slice_producer(trace, tid, start, end, frame):
    """Join renderer and subrender lanes after subtracting each lane's waits."""
    if start >= end:
        return Counter()

    def weight(path):
        return sum(path.values()) - path['gpu_wait']

    prefixes, worker_paths = {}, {}

    def worker_path(job):
        if job in worker_paths:
            return worker_paths[job]
        sent = one(trace.by_id[Kind.JOB_SENT, job], 'subrender producer')
        begin = one(trace.by_id[Kind.JOB_BEGIN, job], 'subrender start')
        done = one(trace.by_id[Kind.JOB_END, job], 'subrender completion')
        if sent.b != frame or begin.tid != done.tid or not sent.start <= begin.start <= done.start:
            raise TraceError('Subrender job crosses its recorded boundaries')
        prefix = prefixes.get(job)
        if prefix is None:
            raise TraceError('Subrender publication is outside the producer chain')
        ready = sent.start
        previous = trace.previous_job.get(job)
        if previous is not None and previous.a in prefixes and previous.start <= begin.start:
            prior, _ = worker_path(previous.a)
            prefix = max((prefix, prior), key=weight)
            ready = max(ready, previous.start)
        totals = prefix.copy()
        totals['unattributed'] += begin.start - ready
        totals.update(slice_lane(trace, begin.tid, begin.start, done.start, 'title_or_uninstrumented'))
        worker_paths[job] = totals, done.start
        return worker_paths[job]

    totals = Counter()
    at = start
    for event in trace.between(tid, start, end):
        if event.kind not in (Kind.JOB_SENT, Kind.JOB_WAIT_BEGIN) or event.b != frame or event.start < at:
            continue
        totals.update(slice_lane(trace, tid, at, event.start, 'title_or_uninstrumented'))
        at = event.start
        if event.kind == Kind.JOB_SENT:
            prefixes[event.a] = totals.copy()
            continue
        joined = one(trace.by_id[Kind.JOB_WAIT_END, event.a], 'subrender join')
        done = one(trace.by_id[Kind.JOB_END, event.a], 'subrender completion')
        ready = done.start
        if not max(at, ready) <= joined.start <= end:
            raise TraceError('Subrender join is outside the producer chain')
        # A dependency cannot have more CPU time than its entire elapsed
        # envelope. Decode its hot scopes only if that edge can win the join.
        if ready - start > weight(totals):
            worker, _ = worker_path(event.a)
            totals = max((totals, worker), key=weight).copy()
        at = max(at, ready)
    totals.update(slice_lane(trace, tid, at, end, 'title_or_uninstrumented'))
    return totals


def reconstruct(trace, present):
    """Follow the observed submit worker back through the last input to its tail.

    The producer lane starts at the engine frame begin. For a late packet from
    a recording worker, switch at the final list close and use that list's
    checkout start. Scheduler edges upstream of a checkout remain unattributed.
    """
    sent = one([e for e in trace.by_id[Kind.PRESENT_SENT, present.a]
                if e.b != UNKNOWN and e.start <= present.start], 'Present packet')
    frame = one(trace.by_id[Kind.FRAME, sent.b], 'render frame')
    if frame.start > sent.start:
        raise TraceError('Present packet predates frame begin')
    worker = trace.between(present.tid, frame.start, present.start)
    origin = one([e for e in worker if e.kind == Kind.ORIGIN and e.a == present.a], 'worker origin')
    one([e for e in trace.by_id[Kind.ORIGIN_SENT, present.a]
         if e.b == frame.a and frame.start <= e.start <= origin.start], 'origin packet')
    submits = [e for e in worker if e.kind == Kind.SUBMIT and e.a == present.b and e.start >= origin.start]
    executes = [e for e in worker if e.kind == Kind.EXECUTE and e.a == 1 and e.start >= origin.start]
    if not executes or not submits:
        raise TraceError('No matching main-DIRECT Execute and console submission')
    execute = executes[-1]
    submit = one([e for e in submits if e.start <= execute.start and execute.end <= e.end], 'last DIRECT submission')
    lists = [e for e in worker if e.kind == Kind.SUBMIT_LIST and e.b == present.b and submit.start <= e.start <= submit.end]
    if not lists:
        raise TraceError('Last DIRECT submission does not name its lists')

    present_packets = [e for e in trace.overlapping(sent.tid, sent.start, sent.start + 1)
                       if e.kind == Kind.PACKET]
    present_packet = one(present_packets, 'Present publication scope')
    present_ready = one(trace.by_id[Kind.READY, present_packet.a], 'Present publication')
    if present_ready.end > present.start:
        raise TraceError('Present consumed before publication')

    # Present follows both the final DIRECT send and delivery of its own
    # packet. Choose the most recent measured prerequisite at that join.
    totals = Counter()
    if submit.end >= present_ready.end:
        prerequisites = []
        for submit_list in lists:
            for link in trace.by_id[Kind.PACKET_LIST, submit_list.a]:
                prerequisites.extend((ready.end, ready, submit_list.a)
                                     for ready in trace.by_id[Kind.READY, link.b]
                                     if ready.b == present.b and ready.end <= submit_list.start)
        if not prerequisites:
            raise TraceError('No producer packet for the final DIRECT lists')
        _, ready, _ = max(prerequisites, key=lambda info: info[0])
        matching = set(trace.packet_lists[ready.a])
        closed = [event for recording in matching for event in trace.by_id[Kind.CLOSE, recording]
                  if frame.start <= event.end <= ready.end]
        last = max(closed, key=lambda e: e.end, default=None)
        if last is not None and last.tid != ready.tid:
            opened = one(trace.by_id[Kind.RECORD_BEGIN, last.a], 'critical recording checkout')
            if opened.tid != last.tid or opened.start > last.start:
                raise TraceError('Recording checkout and Close lack a single producer lane')
            opened_at = max(frame.start, opened.start)
            totals['unattributed'] += opened_at - frame.start
            totals.update(slice_lane(trace, opened.tid, opened_at, last.end, 'title_or_uninstrumented'))
            producer_start = last.end
        else:
            producer_start = frame.start
        totals.update(slice_producer(trace, ready.tid, producer_start, ready.end, frame.a))
        totals.update(slice_lane(trace, present.tid, ready.end, present.end, 'worker_uninstrumented'))
    else:
        totals.update(slice_producer(trace, frame.tid, frame.start, present_ready.end, frame.a))
        totals.update(slice_lane(trace, present.tid, present_ready.end, present.end, 'worker_uninstrumented'))
    return frame, totals


def summarize(trace, lo, hi, hz, successful):
    totals, incomplete, windows = Counter(), Counter(), []
    candidates = [e for e in trace.by_kind[Kind.PRESENT] if lo <= e.start and e.end <= hi]
    for present in candidates:
        try:
            calls = [e for e in trace.between(present.tid, present.start, present.end) if e.kind == Kind.DXGI]
            if not any(bisect_left(successful, e.start) < bisect_right(successful, e.end) for e in calls):
                raise TraceError('No matching successful DXGI Present')
            frame, parts = reconstruct(trace, present)
            if frame.start < lo:
                incomplete['Frame begin outside comparison window'] += 1
                continue
            totals.update(parts)
            windows.append((frame.a, present.start, parts))
        except TraceError as error:
            incomplete[str(error)] += 1
    watched = [e for e in trace.by_kind[Kind.WALKER] if lo <= e.start and e.end <= hi]
    counts = defaultdict(dict)
    for event in trace.by_kind[Kind.THREAD_CPU]:
        if lo <= event.start <= hi:
            counts[event.tid].setdefault('first', (event.a, event.b))
            counts[event.tid]['last'] = (event.a, event.b)
    cpu = {tid: [last - first for first, last in zip(both['first'], both['last'])] for tid, both in counts.items()}
    count = len(windows)
    means = {k: 1000 * v / hz / count for k, v in totals.items()} if count else {}
    active = sum(means.values()) - means.get('gpu_wait', 0)
    return dict(candidates=len(candidates), linked=count, incomplete=incomplete,
                qpc_frequency=hz, measurements_ms_per_frame=means,
                measured_chain_ms=active if count else None,
                measured_chain_fps=1000 / active if active else None,
                walker_bytes=sum(e.a for e in watched), walker_ms=1000 * sum(e.end-e.start for e in watched) / hz,
                thread_cpu_us=cpu,
                probe_counts={kind.name: len(events) for kind, events in trace.by_kind.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('presents', type=Path)
    parser.add_argument('--start', type=float, default=95)
    parser.add_argument('--end', type=float, default=150)
    args = parser.parse_args()
    if args.start >= args.end:
        parser.error('comparison window must have positive duration')
    try:
        result = summarize(*load(args.trace, args.start, args.end, args.presents))
    except (OSError, ValueError, KeyError, ImportError, struct.error) as error:
        print(json.dumps({'error': str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result['linked'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
