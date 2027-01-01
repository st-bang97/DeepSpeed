# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import threading
from collections import deque

from deepspeed.accelerator import get_accelerator


class ReadyBatch:
    """Consecutive independent Ready jobs owned by one optimizer executor future.

    The enqueue thread builds the jobs ahead of time. Once the preceding Persist releases the
    output slot, the optimizer worker runs consecutive jobs in a single OpenMP parallel region.
    """

    def __init__(self, optimizer, item):
        self.optimizer = optimizer
        self.lock = threading.Lock()
        self.bounds = {}
        self.window = (item["grad_buffer_index"], item["cancel_version"], item["target_step"])
        self.closed = False
        self.pending = deque()
        self.active = None
        self.future = None
        self.append(item)

    def append(self, item):
        window = (item["grad_buffer_index"], item["cancel_version"], item["target_step"])
        group = item["sub_group_id"]
        ranges = item["ranges"]
        with self.lock:
            if self.closed or window != self.window:
                return False
            taken = self.bounds.setdefault(group, [])
            # Reentrant edits and clipping can regenerate a range. A range that intersects one already
            # in this batch stays in FIFO order behind it; disjoint ranges join, whatever their order,
            # so a layer's weights arriving out of offset order do not split the batch.
            for offset, size in ranges:
                for start, end in taken:
                    if offset < end and offset + size > start:
                        return False
            taken.extend((offset, offset + size) for offset, size in ranges)
            work = self.optimizer._bucketwise_chunk_update_worker(item, defer=True)
            if work is not None:
                self.pending.append(work)
            return True

    def discard(self):
        with self.lock:
            self.closed = True
            self.pending.clear()
            if self.active is not None:
                # Cancelling the head stops params-only jobs throughout the active chain.
                self.active.cancel()

    def _take_next(self):
        with self.lock:
            if self.pending:
                return self.pending.popleft()
            # A later submission needs its own future once the team starts to join.
            self.closed = True
            return None

    def run(self):
        stream = self.optimizer._bucketwise_h2d_stream
        try:
            with self.lock:
                if not self.pending:
                    self.closed = True
                    return None
                self.active = self.pending.popleft()
            self.active.run(self._take_next)
            # All writers have returned from copy submission, including any prefix
            # of a cancelled job. One stream event protects all their pinned slots.
            event = get_accelerator().Event()
            event.record(stream)
            return event
        except BaseException:
            stream.synchronize()
            raise
        finally:
            with self.lock:
                self.closed = True
                self.active = None
                self.pending.clear()
