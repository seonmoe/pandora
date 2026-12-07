import unittest

from cpu_frame_path import Event, Kind, Trace, TraceError, apportion, reconstruct, slice_lane, slice_producer


def at(kind, start, end=None, a=0, b=0, tid=1):
    return Event(kind, start, start if end is None else end, a, b, tid)


class CriticalPathTests(unittest.TestCase):
    def test_subtracts_wait_union_and_clips_at_both_ends(self):
        parts = apportion(3, 18, [at(Kind.COMMAND, 0, 20), at(Kind.RESOURCE, 2, 8),
                                  at(Kind.GPU_WAIT, 0, 5), at(Kind.FLIP, 4, 7),
                                  at(Kind.GPU_WAIT, 16, 20)])
        self.assertEqual(parts, dict(gpu_wait=6, resource_checks=1, recording=8))

    def test_joins_frame_and_final_list_by_checkout_through_worker_transfer(self):
        present = at(Kind.PRESENT, 33, 38, a=7, b=90, tid=3)
        events = [at(Kind.FRAME, 1, a=12), at(Kind.ORIGIN_SENT, 2, a=7, b=12),
                  at(Kind.ORIGIN, 3, a=7, tid=3),
                  at(Kind.RECORD_BEGIN, 5, a=101, tid=2),
                  at(Kind.COMMAND, 6, 14, a=101, tid=2),
                  at(Kind.CLOSE, 15, 17, a=101, tid=2),
                  at(Kind.PACKET, 18, 22, a=21, b=12),
                  at(Kind.PACKET_LIST, 19, a=101, b=21), at(Kind.READY, 20, a=21, b=90),
                  at(Kind.PACKET, 22, 26, a=22, b=12),
                  at(Kind.PRESENT_SENT, 23, a=7, b=12), at(Kind.READY, 25, a=22, b=90),
                  at(Kind.SUBMIT, 26, 32, a=90, tid=3),
                  at(Kind.SUBMIT_LIST, 27, a=101, b=90, tid=3),
                  at(Kind.EXECUTE, 29, 30, a=1, tid=3), present,
                  at(Kind.GPU_WAIT, 34, 36, tid=3),
                  at(Kind.FRAME, 28, a=13),
                  at(Kind.RECORD_BEGIN, 30, a=102, tid=2)]
        frame, parts = reconstruct(Trace(events), present)
        self.assertEqual(frame.a, 12)
        self.assertEqual(sum(parts.values()), 37)
        self.assertEqual(parts['recording'], 8)
        self.assertEqual(parts['close_and_submit'], 8)
        self.assertEqual(parts['gpu_wait'], 2)
        self.assertEqual(parts['present'], 3)
        with self.assertRaisesRegex(TraceError, 'No producer packet'):
            reconstruct(Trace([e for e in events if e.kind != Kind.PACKET_LIST]), present)

    def test_subrender_join_follows_the_published_worker_and_its_gpu_wait(self):
        events = [at(Kind.FRAME, 0, a=7), at(Kind.JOB_SENT, 1, a=50, b=7),
                  at(Kind.JOB_BEGIN, 2, a=50, b=7, tid=2),
                  at(Kind.JOB_WAIT_BEGIN, 3, a=50, b=7),
                  at(Kind.DESCRIPTOR, 2, 8, tid=2), at(Kind.GPU_WAIT, 4, 6, tid=2),
                  at(Kind.JOB_END, 8, a=50, b=7, tid=2), at(Kind.JOB_WAIT_END, 9, a=50, b=7),
                  at(Kind.DESCRIPTOR, 3, 10, tid=3)]
        parts = slice_producer(Trace(events), 1, 0, 10, 7)
        self.assertEqual(parts, dict(title_or_uninstrumented=3, descriptors=4, gpu_wait=2, unattributed=1))

    def test_subrender_gpu_wait_cannot_make_its_cpu_path_longer_than_the_renderer(self):
        events = [at(Kind.FRAME, 0, a=7), at(Kind.JOB_SENT, 1, a=50, b=7),
                  at(Kind.JOB_BEGIN, 2, a=50, b=7, tid=2),
                  at(Kind.COMMAND, 2, 9, tid=2), at(Kind.GPU_WAIT, 3, 8, tid=2),
                  at(Kind.JOB_END, 9, a=50, b=7, tid=2),
                  at(Kind.JOB_WAIT_BEGIN, 8, a=50, b=7), at(Kind.JOB_WAIT_END, 10, a=50, b=7)]
        parts = slice_producer(Trace(events), 1, 0, 11, 7)
        self.assertEqual(parts, dict(title_or_uninstrumented=10))

    def test_hot_scope_buffer_agrees_with_the_scalar_overlap_sweep(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('NumPy is required for raw trace analysis')

        events = [at(Kind.FRAME, 0, a=7), at(Kind.GPU_WAIT, 4, 7), at(Kind.RESOURCE, 8, 11)]
        scopes = [at(Kind.COMMAND, 0, 12), at(Kind.DESCRIPTOR, 3, 10), at(Kind.LOCK, 8, 9)]
        data = np.asarray([(event.kind, event.start, event.end, event.a, event.b) for event in scopes], dtype='<u8')
        trace = Trace(events, {1: [(0, 12, data)]})
        self.assertEqual(slice_lane(trace, 1, 2, 12, 'title'), apportion(2, 12, events + scopes, 'title'))


if __name__ == '__main__':
    unittest.main()
