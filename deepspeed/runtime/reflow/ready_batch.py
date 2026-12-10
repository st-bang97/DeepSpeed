# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import threading

from deepspeed.accelerator import get_accelerator


class ReadyBatch:
    """Consecutive independent Ready jobs owned by one optimizer executor future.

    Each job is built into a native ReadyWork as soon as it is submitted, on the enqueue thread, and
    runs on the optimizer's persistent native writer team. The pool thread only opens the batch,
    which orders it behind the Persist that owns the output slot, and waits for the works to finish.
    No Python runs on a writer, the team never forks between jobs, and each range starts as soon as
    its own gradient copy has landed.
    """

    def __init__(self, optimizer, item):
        self.optimizer = optimizer
        self.lock = threading.Lock()
        self.bounds = {}
        self.window = (item["grad_buffer_index"], item["cancel_version"], item["target_step"])
        self.closed = False
        self.open = False
        self.staged = []  # Built before the pool thread opened the batch.
        self.submitted = []  # Running on the engine, not yet waited for.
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
            work = self.optimizer._bucketwise_chunk_update_worker(item, defer=True, build_only=True)
            if work is None:
                # Cancelled or failed while building; the error is recorded by the builder.
                return True
            if self.open:
                self.optimizer._ready_engine().submit(work)
                self.submitted.append(work)
            else:
                self.staged.append(work)
            return True

    def discard(self):
        with self.lock:
            self.closed = True
            for work in self.staged:
                work.cancel()
            self.staged.clear()
            for work in self.submitted:
                work.cancel()

    def run(self):
        stream = self.optimizer._bucketwise_h2d_stream
        engine = self.optimizer._ready_engine()
        started = False
        try:
            while True:
                with self.lock:
                    for work in self.staged:
                        engine.submit(work)
                        self.submitted.append(work)
                    self.staged.clear()
                    self.open = True
                    if not self.submitted:
                        # Close before releasing the lock so no submission can join an empty batch.
                        self.closed = True
                        break
                    works = list(self.submitted)
                started = True
                for work in works:
                    engine.wait(work)
                with self.lock:
                    self.submitted = [work for work in self.submitted if work not in works]
            if started:
                # All writers have returned from copy submission, including any prefix
                # of a cancelled job. One stream event protects all their pinned slots.
                event = get_accelerator().Event()
                event.record(stream)
                return event
        except BaseException:
            # Writers may still own other works of this batch: cancel them and let them
            # return before the pinned slots can be reused by the caller's recovery.
            with self.lock:
                leftover = list(self.submitted)
                for work in leftover:
                    work.cancel()
            for work in leftover:
                try:
                    engine.wait(work)
                except Exception:
                    pass
            stream.synchronize()
            raise
        finally:
            with self.lock:
                self.closed = True
                self.open = False
                for work in self.staged:
                    work.cancel()
                self.staged.clear()
                self.submitted.clear()
