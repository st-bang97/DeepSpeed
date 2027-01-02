# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import threading
import time
from bisect import bisect_right
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from typing import Container, List, NamedTuple

import psutil
import torch

import deepspeed.comm as dist
from deepspeed.comm import pg_utils
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.reflow.ready_batch import ReadyBatch
from deepspeed.runtime.reflow.reflow_cpu_adam import ReflowCPUAdam
from deepspeed.runtime.reflow import reflow_utils
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum, OffloadStateTypeEnum
from deepspeed.runtime.zero.partition_parameters import Parameter, Tensor
from deepspeed.runtime.zero.partitioned_param_coordinator import iter_params
from deepspeed.runtime.zero.stage3 import (DeepSpeedZeroOptimizer_Stage3, INIT_OPTIMIZER_TIMER,
                                           PARTIAL_OFFLOAD_NO_BIAS_CORRECTION)
from deepspeed.runtime.zero.utils import get_norm_dtype
from deepspeed.runtime.utils import (combine_grad_norm_groups, get_tp_replicated_flat_range, has_inf_or_nan,
                                     is_invalid_grad_norm, is_model_parallel_parameter,
                                     mask_nan_or_inf_with_val_inplace)
from deepspeed.utils import log_dist, logger, z3_leaf_module
from deepspeed.utils.nvtx import instrument_w_nvtx

_REFLOW_FLAT_GRAD_MSG = "Reflow uses its own gradient buffers; {api} is not supported under reflow."
_DEFAULT_BUCKETWISE_SHARD_ELEMS = 50000000
# A fused/Persist boundary sits on a writer block so neither side gets a scalar SIMD tail inside the partition;
# a kernel then rounds exactly like one pass over the whole partition.
_FUSED_BOUNDARY_ALIGN = 128
# ready_preview="adaptive": consecutive steps with discarded previews before backward stops running Ready.
# A discarded preview costs backward about a fifth of what a missing one costs step(), so a short run of
# clipped steps is not enough reason to stop.
_READY_PREVIEW_SKIP_AFTER = 4
# A power of two, so every full slice is a whole number of SIMD blocks and the kernel's scalar tail is the same
# elements as in an unsliced call; the sliced commit stays bit-exact. A slice is where the commit's CPU mask can
# change (forward to backward), about every 10 ms at this size. On cores the process does not share, slices from 8M
# to 400M elements all reach the same throughput (80 GB/s on 8 cores); only when the team's cores are also busy with
# other processes does each slice's OpenMP region start late.
_STATE_COMMIT_SLICE_ELEMS = 1 << 25
# The parameter-group values Ready and Persist read, as a work item and a fused job carry them.
_HYPERPARAMETER_KEYS = ("lr", "betas", "eps", "weight_decay", "bias_correction", "maximize")


class _StagedReady(NamedTuple):
    sub_group_id: int
    ranges: list


class ReflowOptimizer_Stage3(DeepSpeedZeroOptimizer_Stage3):
    """ZeRO-3 optimizer subclass adding the Reflow async CPU-offload feature.

    Adds three behaviors to ZeRO-3 stage-3 offloading, driven by a
    ``ReflowCPUAdam`` optimizer:
      - async_state: split the parameter update from the optimizer-state update so the
        state update runs on a background CPU worker thread.
      - cpu_conversion: send FP16/BF16 grads to the CPU optimizer, which promotes them to
        FP32 internally, avoiding an extra host-side cast.
      - cpu_bucketwise: run the optimizer per gradient bucket as soon as it is ready
        during backward, instead of once after backward completes.

    Half-precision (FP16/BF16) gradients are promoted to FP32 inside the
    CPU-conversion kernel path, where they must be FP32 before the Adam update.
    """

    def __init__(self, module, init_optimizer, param_names, timers, ds_config, reflow_config, **kwargs):
        # zero.Init models bypass the engine's parameter cast, so validate their actual dtypes too. The gradient
        # slots and the Ready output have the model dtype, so every parameter has to share it.
        dtypes = {param.dtype for param in module.parameters() if param.is_floating_point()}
        if len(dtypes) > 1 or not dtypes <= {torch.float16, torch.bfloat16, torch.float32}:
            raise ValueError("Reflow requires FP16, BF16 or FP32 model parameters of one dtype; got "
                             f"{sorted(str(dtype) for dtype in dtypes)}.")
        self._reflow_config = reflow_config
        # The shares Persist keeps in (the backward window, the final pass of a clipped or rescaled step) and
        # their searches; decided in _reflow_setup_persist_budget once the parent constructor has resolved
        # clipping, the loss scaler and the CPU optimizer.
        self._reflow_persist_ratios = (1.0, 1.0)
        self._reflow_search = None
        self._reflow_search_clipped = None
        self._reflow_last_step_clipped = False
        # The hyperparameters each group's Ready used in this window (step() checks them against the group), and
        # whether two flushes of one window already saw different values.
        self._reflow_window_hyperparams = {}
        self._reflow_hyperparams_changed = False
        self._reflow_hyperparams_warned = False
        # These attributes must exist before super().__init__ runs: the parent constructor
        # calls initialize_optimizer_states, which sizes the Reflow gradient slots.
        self._cpu_grad_double_buffers = []
        self._active_grad_buffer_idx = 0
        self._pending_grad_ready = False
        self._reflow_window_grad_ids = set()
        self._reflow_boundary_grad_ids = set()
        self._reflow_gradient_partitions = None
        self._reflow_checkpoint_visits = {}
        self._reflow_modified_gradient_ids = set()
        self._ipg_read_events = {}
        self._last_state_update_future = None
        self._pending_state_updates_by_subgroup = {}
        self._persist_grad_reads = {}
        self._state_commit_overlaps_forward = False
        self._main_thread_affinity = None
        # Fused commit bookkeeping for one gradient window; sized by _reflow_setup_persist_budget.
        self._reflow_fused_from = []
        self._reflow_fused_from_clipped = []
        self._reflow_fusable_counts = []
        # Whether a parameter's partition on this rank holds real data; fixed after construction.
        self._reflow_valid_grad_numel = {}
        # One multi-tensor norm per bucket instead of a copy and four launches per parameter on the autograd thread.
        self._reflow_batched_norms = self._reflow_probe_batched_norms()
        self._reflow_commit_logs = []
        self._reflow_fused_jobs = {}
        self._reflow_persist_rate = None
        self._reflow_persist_budgets = {False: None, True: None}
        self._copy_event_factory = None
        self._reflow_window_first_task_at = None
        self._reflow_plan_logged = False
        # The previous asynchronous gap sample and the outcome of the step that submitted it.
        self._reflow_last_commit = None
        # A CPU parameter buffer can also hold Ready's output, leaving one model-sized gradient slot.
        self._single_grad_buffer = os.getenv("REFLOW_SINGLE_GRAD_BUFFER", "0") == "1"
        self._grad_scratch = []
        self._grad_scratch_slot = None
        self._grad_scratch_used = 0
        self._grad_scratch_batch = {}
        self._grad_scratch_ipg_dtype = None
        self._grad_scratch_inflight = {}
        self._grad_scratch_free = set()
        # Which sub-groups stay on the device (offload_optimizer.ratio < 1) and which ones Ready and Persist cover;
        # _create_fp32_partitions sets both once the parent has assigned the devices. The parent constructor
        # builds the torch Adam of the device sub-groups for a DeepSpeedCPUAdam by exact type only, so it sees a
        # full offload and _create_fp32_partitions restores the ratio and builds that optimizer for the subclass.
        self._reflow_device_sub_groups = ()
        self._reflow_ready_sub_groups = ()
        self._reflow_ready_set = frozenset()
        self._reflow_offload_ratio = kwargs.pop("offload_ratio", 1.0)

        super().__init__(module, init_optimizer, param_names, timers, ds_config, offload_ratio=1.0, **kwargs)
        if self.dtype == torch.float16:
            # Accumulate overflow before D2H. ZeRO-3 reduces and clears this flag in has_overflow().
            with get_accelerator().stream(self.reduce_and_partition_stream):
                self.inf_or_nan_tracker = torch.zeros(1,
                                                      dtype=torch.uint8,
                                                      device=get_accelerator().current_device_name())
        self._track_checkpointed_parameters()
        self._warn_per_param_partition_groups()
        # FP16/BF16 grads go straight to the CPU optimizer, which promotes them to FP32
        # internally, so the accumulation dtype stays half here.
        self.gradient_accumulation_dtype = self.dtype
        # The CPU optimizer is submitted per bucket during backward, so blocking after the base default of two
        # in-flight reduce events stalls the main thread that dispatches it.
        self.max_param_reduce_events = max(self.max_param_reduce_events, 4)
        # Dedicated GPU->CPU copy stream so grad copies overlap with reduction; on synchronized
        # devices (no async streams) this is just the default stream.
        self.copy_grad_stream = get_accelerator().Stream() if get_accelerator().is_synchronized_device() is False \
            else get_accelerator().default_stream()

        self._setup_optimizer_workers()
        self._reflow_setup_persist_budget()
        # The stream-level waits in step() do not keep the next forward's all-gather from reading a partition
        # before its H2D write-back lands; without this host sync OPT-30B showed loss spikes. Leave it on except
        # for measurement.
        self._sync_bucketwise_h2d_before_forward = os.getenv("DS_REFLOW_SYNC_H2D_BEFORE_FORWARD",
                                                             "1") not in ("0", "false", "off")
        # Pending-range bookkeeping is sized to the number of fp16 groups, which only exist
        # after super().__init__, so initialize it here.
        num_groups = len(self.fp16_groups)
        self._bucketwise_pending_ranges_by_group = [[] for _ in range(num_groups)]
        self._bucketwise_pending_elems_by_group = [0] * num_groups

    @property
    def _pending_grad_buffer_idx(self):
        # Single-buffer mode keeps grads (and reads) in the lone slot 0; otherwise the pending
        # double-buffer index is the complement of the active one.
        if self._single_grad_buffer:
            return 0
        return 1 - self._active_grad_buffer_idx

    # ------------------------------------------------------------------ #
    # __init__ helpers
    # ------------------------------------------------------------------ #
    def _track_checkpointed_parameters(self):
        # Reentrant checkpoint forwards run with gradients disabled. A later
        # recomputation must read the original weights, even if an earlier
        # checkpoint segment has already produced a gradient for the same param.
        original_forward = self.parameter_offload.pre_sub_module_forward_function
        self._reflow_original_pre_sub_module_forward = original_forward

        def track_forward(sub_module):
            if not torch.is_grad_enabled():
                for param in iter_params(sub_module, recurse=z3_leaf_module(sub_module)):
                    if hasattr(param, "ds_id") and param.requires_grad:
                        param_id = self.get_param_id(param)
                        last_step, _ = self._reflow_checkpoint_visits.get(param_id, (None, False))
                        self._reflow_checkpoint_visits[param_id] = (self.micro_step_id,
                                                                    last_step == self.micro_step_id)
            return original_forward(sub_module)

        self.parameter_offload.pre_sub_module_forward_function = track_forward

    def _warn_per_param_partition_groups(self):
        # The grad-norm reduction follows the base per-subgroup process groups, but the rest of the Reflow pipeline
        # has only been validated with every subgroup partitioned over the data-parallel group.
        for sub_group in self.fp16_groups:
            for param in sub_group:
                is_autoep_expert = getattr(param, "ds_zero_placement_family", None) == "autoep_expert"
                has_own_partition_group = getattr(param, "ds_zero_partition_process_group", None) is not None
                if is_autoep_expert or has_own_partition_group:
                    if dist.get_rank() == 0:
                        logger.warning("Reflow with per-parameter ZeRO-3 partition groups (e.g. AutoEP expert "
                                       "parallelism) is not validated and may produce wrong results.")
                    return

    def _setup_optimizer_workers(self):
        self._reset_bucketwise_handles()
        self._worker_cpu_affinity_mask = None
        self._state_update_cpu_affinity_mask = None

        main_thread_cores = self.main_thread_cores
        enable_cpu_affinity = self.enable_cpu_affinity
        # Find this rank's cores (the launcher's affinity, else its share of the host or its GPU's NUMA node),
        # then split them into a main-thread set and per-NUMA-node optimizer-worker groups (so workers never
        # straddle a NUMA boundary).
        total_cpus, available_cores, node_worker_groups, main_cores, worker_cores = \
            reflow_utils.plan_cpu_core_layout(main_thread_cores, self._reflow_config.main_thread_core_type,
                                             self._reflow_config.worker_core_type,
                                             self._reflow_config.pin_main_thread,
                                             self._reflow_config.bind_to_gpu_numa_node)
        self._worker_node_groups = node_worker_groups

        self._worker_cpu_affinity_mask = set(worker_cores)
        state_update_core_count = self.state_update_cores
        if state_update_core_count is None:
            state_update_cores = worker_cores
        else:
            state_update_cores = worker_cores[-state_update_core_count:]
        self._state_update_cpu_affinity_mask = set(state_update_cores) if state_update_cores else None
        backward_count = self._reflow_config.state_update_backward_cores
        backward_cores = worker_cores[-backward_count:] if backward_count is not None else worker_cores
        self._state_backward_cpu_affinity_mask = set(backward_cores)
        # A running Persist slice may still use its forward mask when backward starts.
        self._state_commit_reserved_cpus = set(state_update_cores).union(backward_cores)

        original_affinity = None
        if self._reflow_config.pin_main_thread:
            if not hasattr(os, 'sched_getaffinity') or not hasattr(os, 'sched_setaffinity'):
                raise ValueError("Reflow pin_main_thread requires OS thread-affinity support")
            original_affinity = (threading.get_native_id(), os.sched_getaffinity(0))

        if enable_cpu_affinity and available_cores:
            try:
                psutil.Process().cpu_affinity(available_cores)
                if dist.get_rank() == 0:
                    logger.info(f"CPU affinity: main process on {len(available_cores)} NUMA-local cores, "
                                f"{len(main_cores)} reserved from workers {sorted(main_cores)}")
            except (AttributeError, OSError, psutil.AccessDenied) as e:
                if dist.get_rank() == 0:
                    logger.warning(f"Failed to set main process CPU affinity: {e}")

        if original_affinity is not None:
            os.sched_setaffinity(0, main_cores)
            self._main_thread_affinity = original_affinity

        if dist.get_rank() == 0:
            logger.info(f"Reflow NUMA-aware CPU allocation: {total_cpus} rank cores across "
                        f"{len(node_worker_groups)} NUMA worker group(s); "
                        f"{len(main_cores)} main-thread cores {sorted(main_cores)}, "
                        f"{len(worker_cores)} optimizer-worker cores {sorted(worker_cores)}"
                        f"{', affinity isolation ENABLED' if enable_cpu_affinity else ''}")

        self._setup_bucketwise_executors()

    def _setup_bucketwise_executors(self):
        cores_per_worker = self.bucketwise_cores_per_worker

        try:
            node_groups = getattr(self, "_worker_node_groups", None)
            if not node_groups:
                fallback_cores = sorted(list(
                    self._worker_cpu_affinity_mask)) or reflow_utils.resolve_available_cores()[1]
                node_groups = [fallback_cores]

            if cores_per_worker is None:
                self._bucketwise_worker_cpu_affinity_masks = [set().union(*node_groups)]
            else:
                self._bucketwise_worker_cpu_affinity_masks = []
                for node_cores in node_groups:
                    for start in range(0, len(node_cores), cores_per_worker):
                        self._bucketwise_worker_cpu_affinity_masks.append(
                            set(node_cores[start:start + cores_per_worker]))
            if not any(self._bucketwise_worker_cpu_affinity_masks):
                self._bucketwise_worker_cpu_affinity_masks = [set(sorted(self._worker_cpu_affinity_mask) or [0])]

            max_bucketwise_workers = len(self._bucketwise_worker_cpu_affinity_masks)
            total_worker_cores = sum(len(node) for node in node_groups)
            if dist.get_rank() == 0:
                logger.info(f"Bucketwise worker configuration (NUMA-aware): {max_bucketwise_workers} workers "
                            f"across {len(node_groups)} NUMA node group(s), "
                            f"{cores_per_worker or total_worker_cores} cores per worker, "
                            f"total {total_worker_cores} worker cores")
        except Exception as e:
            max_bucketwise_workers = 1
            fallback_mask = self._worker_cpu_affinity_mask if self._worker_cpu_affinity_mask else {0}
            self._bucketwise_worker_cpu_affinity_masks = [fallback_mask]
            if dist.get_rank() == 0:
                logger.warning(f"Failed to configure bucketwise worker cores, using default: {e}")

        self._bucketwise_single_worker = max_bucketwise_workers == 1
        initializer = None
        if self._reflow_config.bucketwise_worker_affinity == "thread":
            if self._bucketwise_single_worker:
                worker_mask = self._bucketwise_worker_cpu_affinity_masks[0]

                def initializer():
                    self._pin_current_thread(worker_mask)
            else:
                masks = iter(self._bucketwise_worker_cpu_affinity_masks)
                initializer_lock = threading.Lock()

                def initializer():
                    with initializer_lock:
                        mask = next(masks)
                    self._pin_current_thread(mask)

        self._state_commit_fixed_affinity = (
            self._bucketwise_single_worker and initializer is not None
            and self._bucketwise_worker_cpu_affinity_masks[0] == self._state_update_cpu_affinity_mask
            and self._state_update_cpu_affinity_mask == self._state_backward_cpu_affinity_mask)
        self._bucketwise_update_executor = ThreadPoolExecutor(max_workers=max_bucketwise_workers,
                                                              thread_name_prefix="reflow_optimizer",
                                                              initializer=initializer)
        executor = self._bucketwise_update_executor

        def _submit_bucketwise_task(fn, *args, **kwargs):
            # A single worker finishes earlier Persist jobs in FIFO order.
            commit = None if self._bucketwise_single_worker else self._last_state_update_future
            if commit is not None and commit.done():
                commit = None
            if initializer is not None and commit is None:
                return executor.submit(fn, *args, **kwargs)

            mask = None
            if initializer is None:
                worker_idx = self._bucketwise_worker_idx
                masks = self._bucketwise_worker_cpu_affinity_masks
                mask = masks[worker_idx]
                self._bucketwise_worker_idx = (worker_idx + 1) % len(masks)

            def run():
                if mask is not None:
                    self._pin_current_thread(mask)
                if commit is not None and not commit.done():
                    # The entire older commit is already running or queued first. It never waits
                    # on new work from this pool. Disjoint teams can proceed independently.
                    try:
                        cpus = os.sched_getaffinity(0)
                    except (AttributeError, OSError):
                        cpus = None
                    if cpus is None or not self._state_commit_reserved_cpus.isdisjoint(cpus):
                        commit.result()
                return fn(*args, **kwargs)

            return executor.submit(run)

        fixed_fifo = self._bucketwise_single_worker and initializer is not None

        def submit(fn, *args, **kwargs):
            self._reflow_mark_persist_demand()
            submit_task = executor.submit if fixed_fifo else _submit_bucketwise_task
            return submit_task(fn, *args, **kwargs)

        self._ready_batches = {}
        self._bucketwise_update_submit = submit
        if max_bucketwise_workers == 1 and len(self._bucketwise_worker_cpu_affinity_masks[0]) > 1 and \
                self._reflow_config.num_threads != 1:
            submit_lock = threading.Lock()
            tail = None

            def submit_batch(fn, *args, **kwargs):
                nonlocal tail
                self._reflow_mark_persist_demand()
                submit_task = executor.submit if fixed_fifo else _submit_bucketwise_task
                with submit_lock:
                    if fn == self._bucketwise_chunk_update_worker and self._can_batch_ready(args[0]):
                        item = args[0]
                        if tail is not None and not tail.future.done() and tail.append(item):
                            return tail.future
                        tail = ReadyBatch(self, item)
                        tail.future = submit_task(tail.run)
                        self._ready_batches[tail.future] = tail
                        return tail.future
                    # Never take work from beyond an accumulation, Persist, or staged Ready.
                    tail = None
                    return submit_task(fn, *args, **kwargs)

            self._bucketwise_update_submit = submit_batch
        self._bucketwise_inflight_futures = []
        # Backward and step own this registry; executor workers never access it.
        self._bucketwise_accumulation_futures = {}
        # Use the default (lowest) stream priority so H2D weight copies never preempt compute. CUDA priorities
        # are inverted: a negative priority would outrank the compute stream.
        if get_accelerator().is_synchronized_device():
            self._bucketwise_h2d_stream = None
        else:
            self._bucketwise_h2d_stream = get_accelerator().Stream()

        # Run enqueue/merge/flush off the main thread.
        self._bucketwise_enq_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reflow_bucketwise_enq")
        self._bucketwise_enq_submit = self._bucketwise_enq_executor.submit

        self._published_ready_groups = set()
        self._pending_checkpoint_groups = set()
        # Gradient copy events by range offset, in recording order, so a merged range keeps its latest copy.
        self._bucketwise_enqueue_seq = 0
        self._bucketwise_pending_range_events_by_group = {}
        # An early join retains completed ranges here until their replacements finish.
        self._staged_ready_ranges = {}
        self._bucketwise_group_target_step = {}
        self._bucketwise_inflight_h2d_events = []
        self._bucketwise_cancel_version = 0
        # Cap the per-shard size at _DEFAULT_BUCKETWISE_SHARD_ELEMS (also the fallback when
        # reduce_bucket_size is unset) so each subgroup flushes to the CPU-Adam worker partway through
        # backward, overlapping the CPU optimizer, instead of waiting for the whole reduce bucket.
        self._bucketwise_element_shard_size = min(getattr(self, 'reduce_bucket_size', _DEFAULT_BUCKETWISE_SHARD_ELEMS),
                                                  _DEFAULT_BUCKETWISE_SHARD_ELEMS)
        # Ready takes gradients one reduced bucket at a time. A bucket that holds the whole model hands them over
        # only when backward ends, which leaves the optimizer nothing of backward to overlap.
        trainable_elements = sum(param.ds_numel for group in self.fp16_groups for param in group
                                 if param.requires_grad)
        one_bucket = self._bucketwise_element_shard_size < trainable_elements <= self.reduce_bucket_size
        if one_bucket and dist.get_rank() == 0:
            logger.warning(
                f"Reflow: reduce_bucket_size ({self.reduce_bucket_size}) holds all {trainable_elements} trainable "
                "elements, so their gradients reach the CPU optimizer only when backward ends. Set "
                "reduce_bucket_size several times smaller than the model to let the optimizer overlap backward.")
        self._bucketwise_enqueue_lock = threading.Lock()
        # Consecutive steps whose Ready previews were discarded, and whether the next backward runs Ready.
        self._reflow_discarded_preview_steps = 0
        self._reflow_skip_ready_preview = False
        self._bucketwise_last_copy_event_by_group = {}
        # First real (non-cancel) error raised by a bucketwise worker this iteration; step()
        # all-reduces a flag derived from it and re-raises so the step aborts on every rank.
        self._bucketwise_worker_error = None
        self._bucketwise_error_flag = None  # preallocated device flag for the per-step error all-reduce

    def _reset_bucketwise_handles(self):
        self._bucketwise_update_executor = None
        self._bucketwise_update_submit = None
        self._bucketwise_inflight_futures = None
        self._bucketwise_worker_cpu_affinity_masks = None
        self._worker_node_groups = None
        self._bucketwise_worker_idx = 0
        self._bucketwise_h2d_stream = None
        self._bucketwise_enq_executor = None
        self._bucketwise_enq_submit = None
        self._last_enqueue_future = None

    def destroy(self):
        """
        Drain any background work before shutting the pools down. An undrained bucketwise/state
        worker can otherwise race ReflowCPUAdam.__del__ -> reflow_destroy_adam (use-after-free)
        on an explicit mid-process engine.destroy(). Cancel inflight work first so drains return
        quickly, then wait on the existing drain helpers. This must run before super().destroy(),
        which unpins the offloaded optimizer states the workers are still writing.
        """
        self._bucketwise_cancel_version = getattr(self, '_bucketwise_cancel_version', 0) + 1
        for drain in (self._wait_for_accum_gradient, self._wait_for_pending_state_updates,
                      self._bucketwise_wait_inflight_updates):
            try:
                drain()
            except Exception:
                pass
        for attr in ("_bucketwise_enq_executor", "_bucketwise_update_executor"):
            executor = getattr(self, attr, None)
            if executor is not None:
                try:
                    executor.shutdown(wait=True)
                except Exception:
                    pass
        original_forward = getattr(self, "_reflow_original_pre_sub_module_forward", None)
        if original_forward is not None:
            self.parameter_offload.pre_sub_module_forward_function = original_forward
            self._reflow_original_pre_sub_module_forward = None
        # ZeRO clears its bucket mapping before its existing device synchronization. Keep the borrowed
        # storage alive through that synchronization, including copies unassociated with a worker future.
        ipg_buckets = self.ipg_buckets.copy()
        try:
            super().destroy()
            self._ipg_read_events.clear()
        except BaseException:
            # Synchronization may have failed after ZeRO cleared the mapping. Retain ownership for a retry.
            self.ipg_buckets.update(ipg_buckets)
            raise
        finally:
            if self._main_thread_affinity is not None:
                thread_id, cpus = self._main_thread_affinity
                self._main_thread_affinity = None
                os.sched_setaffinity(thread_id, cpus)

    def _unpin_offload_buffers(self):
        # The parent finishes device copies before calling this hook, including D2H for a first micro-step
        # with no accumulation worker and H2D from a cancelled Ready. Native unpin frees the underlying memory.
        for group in self._cpu_grad_double_buffers:
            for buffer in group or ():
                if buffer is not None and buffer.device.type == 'cpu':
                    get_accelerator().unpin_memory(buffer)
        self._cpu_grad_double_buffers = []
        for buffer in self._grad_scratch:
            get_accelerator().unpin_memory(buffer)
        self._grad_scratch.clear()
        self._grad_scratch_free.clear()
        super()._unpin_offload_buffers()

    # ------------------------------------------------------------------ #
    # offload / partition setup
    # ------------------------------------------------------------------ #
    def _configure_master_weights(self, *args, **kwargs):
        # The base validators accept DeepSpeedCPUAdam by exact type. Its Reflow subclass takes the same
        # low-precision master through its own kernels, so it stands in for it here; Lion stays excluded, as in
        # ZeRO-Offload.
        def validator():
            assert self.offload_optimizer and isinstance(self.optimizer, ReflowCPUAdam), (
                "Master weights feature requires ZeRO-3 Offload with ReflowCPUAdam. "
                f"Current ZeRO-3 Offload:{self.offload_optimizer} optimizer type {type(self.optimizer)}.")

        kwargs.update(fp16_offload_validator=validator, bf16_offload_validator=validator)
        return super()._configure_master_weights(*args, **kwargs)

    def _configure_offloading(self, offload_optimizer_config, offload_param_config):
        super()._configure_offloading(offload_optimizer_config, offload_param_config)
        assert self.offload_optimizer, "Reflow requires optimizer offload (offload_optimizer device='cpu' or 'nvme')"
        # With NVMe optimizer offload, each subgroup's state is swapped around its CPU step in step() on one
        # thread, because the partitioned optimizer swapper is not thread-safe. Gradients stay in CPU memory.
        self.bucketwise_cores_per_worker = self._reflow_config.bucketwise_cores_per_worker
        self.enable_cpu_affinity = self._reflow_config.enable_cpu_affinity
        self.main_thread_cores = self._reflow_config.main_thread_cores
        self.state_update_cores = self._reflow_config.state_update_cores

    def _create_fp32_partitions(self):
        # The parent constructor saw offload_ratio=1.0 (see __init__); the partitions take the configured ratio.
        self.partial_offload = self._reflow_offload_ratio
        super()._create_fp32_partitions(create_offloaded_master=self._create_offloaded_master)
        devices = self.subgroup_to_device
        sub_group_ids = range(len(self.fp16_groups))
        self._reflow_device_sub_groups = tuple(i for i in sub_group_ids if devices[i] != 'cpu')
        # Ready and Persist cover the sub-groups whose master and state stay in CPU memory: the device sub-groups
        # step with torch Adam, the NVMe-swapped ones in step() around their swap. The set serves the
        # per-parameter test during backward.
        self._reflow_ready_sub_groups = tuple(i for i in sub_group_ids
                                              if devices[i] == 'cpu' and not self._swappable_optimizer_subgroup(i))
        self._reflow_ready_set = frozenset(self._reflow_ready_sub_groups)
        if self._reflow_device_sub_groups:
            self._reflow_build_device_optimizer()
            numel = self.fp16_partitioned_groups_flat_numel
            log_dist(
                f"Reflow: offload_optimizer.ratio={self.partial_offload} keeps {len(self._reflow_device_sub_groups)} "
                f"of {len(numel)} sub-groups ({sum(numel[i] for i in self._reflow_device_sub_groups)} of "
                f"{sum(numel)} elements) on the device, where torch Adam steps them inside step(); Ready and Persist "
                "cover the CPU sub-groups.",
                ranks=[0])

    def _reflow_build_device_optimizer(self):
        """The torch Adam of the sub-groups kept on the device, as the parent constructor builds it for a plain
        DeepSpeedCPUAdam (see __init__): the same update rule, one param group per group of the CPU optimizer, a
        placeholder parameter because a torch optimizer refuses an empty group, and maximize per group."""
        optimizer = self.optimizer
        if not isinstance(optimizer, ReflowCPUAdam):
            raise ValueError("offload_optimizer.ratio < 1 steps the sub-groups kept on the device with torch Adam; "
                             f"Reflow supports it with Adam/AdamW only, not {type(optimizer).__name__}.")
        if not all(group.get("bias_correction", True) for group in optimizer.param_groups):
            raise ValueError(PARTIAL_OFFLOAD_NO_BIAS_CORRECTION)
        placeholder = torch.nn.Parameter(torch.zeros(1, dtype=self.dtype, device=get_accelerator().device_name()))
        device_optimizer_class = torch.optim.AdamW if optimizer.adam_w_mode else torch.optim.Adam
        first, *others = optimizer.param_groups
        self.backup_optimizer = device_optimizer_class([placeholder],
                                                       lr=first["lr"],
                                                       betas=first["betas"],
                                                       eps=first["eps"],
                                                       weight_decay=first["weight_decay"],
                                                       amsgrad=first.get("amsgrad", False),
                                                       maximize=first.get("maximize", False))
        for group in others:
            backup_group = {key: value for key, value in group.items() if key != "params"}
            self.backup_optimizer.add_param_group(dict(backup_group, params=[]))

    def _sync_backup_optimizer_group(self, param_group_id):
        super()._sync_backup_optimizer_group(param_group_id)
        # ReflowCPUAdam takes maximize per group, which the base optimizer's sync does not know.
        self.backup_optimizer.param_groups[param_group_id]["maximize"] = self.optimizer.param_groups[
            param_group_id].get("maximize", False)

    def _create_offloaded_master(self, partition, device):
        dtype = self.master_weights_and_grads_dtype
        if self.offload_optimizer_pin_memory and device == 'cpu':
            master = get_accelerator().pin_empty_like(partition, dtype=dtype)
            master.copy_(partition.detach())
            return master
        return partition.detach().to(device=device, dtype=dtype, copy=True)

    def _setup_for_real_optimizer(self):
        # initialize_optimizer_states already creates the CPU slots used for accumulation and Ready output.
        super()._setup_for_real_optimizer(allocate_grad_partitions=False)

    def _pin_current_thread(self, cpu_affinity_mask):
        if cpu_affinity_mask is None:
            return
        try:
            if hasattr(os, 'sched_setaffinity'):
                os.sched_setaffinity(0, cpu_affinity_mask)
        except (OSError, AttributeError):
            pass

    def _ready_native(self):
        optimizer = self.optimizer
        return getattr(optimizer, "ds_opt_lion", None) or getattr(optimizer, "ds_opt_adam", None)

    def _new_copy_event(self, stream):
        """Record an event after the copy just issued on ``stream``. The OpenMP team waits on native events
        without the GIL; other accelerators keep their own event type."""
        factory = self._copy_event_factory
        if factory is None:
            native = self._ready_native()
            if native is not None and self._bucketwise_h2d_stream is not None and get_accelerator().device_name(
            ) == "cuda":
                factory = native.ReadyEvent
            else:
                factory = lambda stream: get_accelerator().Event()
            self._copy_event_factory = factory
        event = factory(stream)
        event.record(stream)
        return event

    def _drain_update_futures_collecting_h2d_events(self, futures, publish_staged=False):
        # A drain for a reentrant gradient or a local edit can leave overlapping old
        # previews. Join their replacements before copying that output slot. Otherwise
        # disjoint shards can start H2D as soon as their own native writer finishes.
        publish_each = publish_staged and not any(self._staged_ready_ranges.values())
        if publish_each and self._staged_ready_ranges and len(futures) > 1:
            futures = as_completed(futures)
        for future in futures:
            try:
                result = future.result()
                if isinstance(result, _StagedReady):
                    if not publish_each:
                        self._staged_ready_ranges[result.sub_group_id].extend(result.ranges)
                    elif self._bucketwise_worker_error is None:
                        self._publish_staged_ready(result.sub_group_id, result.ranges)
                elif result is not None:
                    self._bucketwise_inflight_h2d_events.append(result)
            except CancelledError:
                continue
            except Exception as error:
                self._record_bucketwise_worker_error(error)
            finally:
                self._ready_batches.pop(future, None)
        if publish_staged and not publish_each and self._bucketwise_worker_error is None:
            try:
                for group, ranges in self._staged_ready_ranges.items():
                    if ranges:
                        self._publish_staged_ready(group, reflow_utils.merge_contiguous_ranges(ranges))
            except Exception as error:
                self._record_bucketwise_worker_error(error)

    def _coalesce_bucketwise_h2d_events(self):
        """Return one event covering all pending bucketwise H2D copies."""
        events = [ev for ev in self._bucketwise_inflight_h2d_events if ev is not None]
        self._bucketwise_inflight_h2d_events.clear()
        if len(events) <= 1 or get_accelerator().is_synchronized_device():
            return events

        stream = getattr(self, "_bucketwise_h2d_stream", None)
        if stream is None:
            return events

        with get_accelerator().stream(stream):
            barrier = get_accelerator().Event()
            barrier.record(stream)
        return [barrier]

    def _record_bucketwise_worker_error(self, exc):
        # Record the first real (non-cancel) bucketwise worker failure under the shared enqueue
        # lock; step() reads it to abort deterministically. Keep only the first so the original
        # cause survives later cascading failures.
        with self._bucketwise_enqueue_lock:
            if self._bucketwise_worker_error is None:
                self._bucketwise_worker_error = exc

    def _check_bucketwise_worker_error(self):
        # Abort the step deterministically on every rank if any rank's bucketwise worker hit a real
        # error. A kernel/OOM failure may occur on only some ranks, so all-reduce a flag (MAX) and
        # raise everywhere; a rank that saw the actual exception re-raises it, the rest raise a
        # generic RuntimeError. This is a no-op (flag stays 0) on the happy path.
        local_error = self._bucketwise_worker_error
        # With one rank there is no remote worker error to collect, so avoid a device sync.
        if dist.get_world_size() == 1:
            if local_error is not None:
                raise local_error
            return
        # Reuse a preallocated 1-element flag instead of allocating a new device tensor every step
        # on this foreground collective path.
        error_flag = self._bucketwise_error_flag
        if error_flag is None:
            error_flag = get_accelerator().ByteTensor([0])
            self._bucketwise_error_flag = error_flag
        error_flag.fill_(1 if local_error is not None else 0)
        dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=self.dp_process_group)
        self._model_parallel_all_reduce(tensor=error_flag, op=dist.ReduceOp.MAX)
        if error_flag[0].item() == 0:
            return
        if local_error is not None:
            raise local_error
        raise RuntimeError("Reflow bucketwise worker failed on another rank; aborting step on all ranks")

    # ------------------------------------------------------------------ #
    # optimizer state init (double-buffered CPU grad buffers)
    # ------------------------------------------------------------------ #
    def _resolve_single_grad_buffer_eligibility(self):
        """Ready writes into the CPU parameter buffer when only one gradient slot is allocated."""
        reason = None
        if not self.offload_param:
            reason = "offload_param is not enabled (the FP16 param source is on GPU, not a CPU flat buffer)"
        else:
            for sub_group_id in range(len(self.fp16_groups)):
                fp16_flat = self.fp16_partitioned_groups_flat[sub_group_id]
                if self._swappable_optimizer_subgroup(sub_group_id):
                    reason = f"subgroup {sub_group_id} uses NVMe optimizer offload"
                elif fp16_flat is None:
                    reason = f"subgroup {sub_group_id} has no CPU param flat buffer (NVMe-swapped params)"
                elif fp16_flat.device.type != 'cpu':
                    reason = f"subgroup {sub_group_id} param flat buffer is on {fp16_flat.device}, not CPU"
                elif self.subgroup_to_device[sub_group_id] != 'cpu':
                    reason = (f"subgroup {sub_group_id} grad buffer maps to "
                              f"{self.subgroup_to_device[sub_group_id]}, not CPU")
                if reason is not None:
                    break
        if reason is not None:
            if dist.get_rank() == 0:
                logger.warning(f"REFLOW_SINGLE_GRAD_BUFFER=1 ignored ({reason}); using the default "
                               f"double-buffer path.")
            self._single_grad_buffer = False

    def initialize_optimizer_states(self):
        timer_names = set()

        is_adagrad = isinstance(self.optimizer, torch.optim.Adagrad)

        if self.swap_optimizer:
            self.optimizer_swapper.init_timers()

        timer_names.add(INIT_OPTIMIZER_TIMER)
        self.timers(INIT_OPTIMIZER_TIMER).start()

        self._cpu_grad_double_buffers = []
        self._pending_grad_ready = False

        if self._single_grad_buffer:
            self._resolve_single_grad_buffer_eligibility()

        for i, group in enumerate(self.fp16_groups):
            swappable_optimizer_subgroup = self._swappable_optimizer_subgroup(i)
            swappable_param_subgroup = self.fp16_partitioned_groups_flat[i] is None

            num_elements = int(self.fp16_partitioned_groups_flat_numel[i])

            if swappable_optimizer_subgroup:
                self._optimizer_states_and_gradient_swap_in(i, timer_names)
                # Bootstrap the lazy exp_avg/exp_avg_sq (zeros) NOW, before the init swap-out below
                # registers this subgroup's state in the swap pool. Otherwise the first bucketwise
                # flush creates them outside the pool, the swap-out cannot capture them, and the next
                # swap-in reads uninitialized state -> the CPU-Adam produces NaN weights.
                self.optimizer._ensure_param_state(self.fp32_partitioned_groups_flat[i])
                if self.use_muon and self.sub_groups_using_muon[i] and not self.save_muon_momentum_buffer_in_memory:
                    if "momentum_buffer" not in self.optimizer.state.get(self.fp32_partitioned_groups_flat[i], {}):
                        self._create_momentum_buffer(num_elements, i, self.fp32_partitioned_groups_flat[i].ds_id)
            # Store grads in half precision for the bucketwise CPU-Adam (the kernel promotes to FP32).
            # NVMe-optimizer subgroups use the same CPU half buffer for the reduced grad -- only the
            # optimizer STATE is swapped to disk, never the gradient, so they need this buffer too.
            grad_dtype = self.dtype
            # Single-buffer mode allocates one slot (kept as a length-1 list so [0] indexing works);
            # the param output is written into fp16_flat instead of a second slot.
            num_grad_slots = 1 if self._single_grad_buffer else 2
            master = self.fp32_partitioned_groups_flat[i]
            if i in self._reflow_device_sub_groups:
                # A sub-group kept on the device accumulates its gradients in one slot there: no Ready writes a
                # second slot and no Persist reads the previous window, so both slot indices select it. torch Adam
                # steps it through a master-dtype .grad, kept as the base keeps it.
                device = self.subgroup_to_device[i]
                grad_buffers = [torch.zeros(num_elements, dtype=grad_dtype, device=device)] * num_grad_slots
                master.grad = torch.zeros(num_elements, dtype=master.dtype, device=device)
            else:
                grad_buffers = []
                for _ in range(num_grad_slots):
                    if self.offload_optimizer_pin_memory:
                        subgroup_gradient_buffer = get_accelerator().pin_empty(num_elements, dtype=grad_dtype).zero_()
                    else:
                        subgroup_gradient_buffer = torch.zeros(num_elements, dtype=grad_dtype, device='cpu')
                    grad_buffers.append(subgroup_gradient_buffer)
                # The kernels read the gradient slots directly; the master keeps no .grad.
                master.grad = None
            self._cpu_grad_double_buffers.append(grad_buffers)

            if swappable_param_subgroup:
                self._partitioned_params_swap_out(i)

            if swappable_optimizer_subgroup:
                self._optimizer_states_and_gradient_swap_out(i, timer_names)

        if is_adagrad:
            self.optimizer = torch.optim.Adagrad(self.fp32_partitioned_groups_flat, **self.optimizer.defaults)

        self.timers(INIT_OPTIMIZER_TIMER).stop()
        self.timers.log(timer_names)

        if self.swap_optimizer:
            self.optimizer_swapper.log_timers()

        return

    # ------------------------------------------------------------------ #
    # gradient partitioning
    # ------------------------------------------------------------------ #
    def _add_grad_to_ipg_bucket(self, param):
        # Only a write into this bucket can overwrite a still-pending copy. Oversized gradients bypass it.
        if self._ipg_read_events:
            dtype = self.get_param_comm_dtype(param)
            event = self._ipg_read_events.get(dtype)
            if event is not None:
                bucket = self.ipg_buckets[dtype]
                if bucket.elements + param.grad.numel() <= self._ipg_bucket_capacity(bucket):
                    event.wait(self.reduce_and_partition_stream)
                    del self._ipg_read_events[dtype]
        super()._add_grad_to_ipg_bucket(param)

    @staticmethod
    def _unused_ipg_buffer(bucket, dtype):
        buffer = bucket.buffer
        if buffer is None:
            return None
        # Keep scratch outside all live gradient views and aligned for vectorized reductions.
        start = (bucket.elements * buffer.element_size() + 255) // 256 * 256
        element_size = torch.finfo(dtype).bits // 8
        end = buffer.numel() * buffer.element_size() // element_size * element_size
        if start >= end:
            return None
        return buffer.view(torch.uint8)[start:end].view(dtype)

    @instrument_w_nvtx
    def partition_grads(self, params_to_release: List[Parameter], grad_partitions: List[Tensor]) -> None:
        if not params_to_release:
            return []
        is_boundary = self.is_gradient_accumulation_boundary()
        copy_grad_stream = self.copy_grad_stream
        current_stream = get_accelerator().current_stream()
        batched_norms = [] if is_boundary and self._reflow_batched_norms else None
        # Every gradient of the bucket goes to the host on the copy stream. Unless something in the loop has to run
        # on the reduction stream (a dtype cast, the FP16 overflow scan, a checkpoint clone, a per-parameter norm),
        # the whole loop runs inside one copy-stream scope instead of entering one per parameter.
        param_ids = [self.get_param_id(param) for param in params_to_release]
        seen = self._reflow_boundary_grad_ids
        one_scope = (
            copy_grad_stream != current_stream and not get_accelerator().is_synchronized_device()
            and self.dtype != torch.float16 and not self._reflow_checkpoint_visits
            and (batched_norms is not None or not is_boundary) and all(part.dtype == self.gradient_accumulation_dtype
                                                                       for part in grad_partitions)
            # A second gradient of a parameter joins Ready work and may publish a staged preview.
            and not (seen and any(param_id in seen for param_id in param_ids)))
        bucket_scope = get_accelerator().stream(copy_grad_stream) if one_scope else nullcontext()
        copy_scope = nullcontext if one_scope else (lambda: get_accelerator().stream(copy_grad_stream))
        enqueues = []
        try:
            with bucket_scope:
                buffers, norm_waits_copy_stream = self._partition_bucket_grads(params_to_release, grad_partitions,
                                                                               param_ids, current_stream, is_boundary,
                                                                               batched_norms, enqueues, copy_scope)
        finally:
            if self._grad_scratch_batch:
                self._submit_grad_scratch()
            # One job of the enqueue thread takes the bucket's ranges, in order.
            self._bucketwise_schedule_enqueue_ranges(enqueues)
        if batched_norms:
            if norm_waits_copy_stream:
                # A sum accumulated on the copy stream (a device sub-group) is read here.
                current_stream.wait_stream(copy_grad_stream)
            norm_ids, norm_inputs = [], []
            for param, param_id, grad in batched_norms:
                if self.model_parallel_rank > 0 and get_tp_replicated_flat_range(param) is not None:
                    # Replicated slices still contribute nonfinite values even when excluded from the norm.
                    self.norm_for_param_grads[param_id] = self._param_partition_norm2(param, grad)
                    continue
                norm_ids.append(param_id)
                norm_inputs.append(grad)
            if norm_inputs:
                norms = torch._foreach_norm(norm_inputs, 2, dtype=get_norm_dtype())
                self.norm_for_param_grads.update(zip(norm_ids, norms))
        return buffers

    def _partition_bucket_grads(self, params_to_release, grad_partitions, param_ids, current_stream, is_boundary,
                                batched_norms, enqueues, copy_scope):
        """Copy one reduced bucket's gradients to their slots; collect their Ready ranges in ``enqueues``.

        Returns the gradient buffers and whether the batched norm has to wait for the copy stream."""
        buffers = []
        norm_waits_copy_stream = False

        # Cache loop-invariant values (avoid repeated getattr/property/C++ binding calls).
        copy_grad_stream = self.copy_grad_stream
        stream_needs_sync = copy_grad_stream != current_stream
        is_sync_device = get_accelerator().is_synchronized_device()
        accumulate_submit = getattr(self, "_bucketwise_update_submit", None)
        comm_dtype = self.get_param_comm_dtype(params_to_release[0])
        bucket = self.ipg_buckets[comm_dtype]
        norm_staging = self._unused_ipg_buffer(bucket, get_norm_dtype()) if is_boundary else None
        accum_staging = None
        ipg_storage = None
        if stream_needs_sync and bucket.buffer is not None:
            ipg_storage = bucket.buffer.untyped_storage().data_ptr()
        wait_for_reduction = stream_needs_sync
        checkpoint_grads = bool(self._reflow_checkpoint_visits)
        check_source = stream_needs_sync and (ipg_storage is not None or checkpoint_grads)
        # This output slot is separate from the GPU weights read by checkpoint recomputation.
        stage_checkpoints = self.clip_grad <= 0. and not self.dynamic_loss_scale and not self.offload_param
        subgroup_to_device = self.subgroup_to_device
        ready_sub_groups = self._reflow_ready_set
        scratch_capacity = None

        for param, grad_partition, param_id in zip(params_to_release, grad_partitions, param_ids):
            copy_event = None
            scratch_dst = None
            persist = None

            valid_numel = self._reflow_valid_grad_numel.get(param_id)
            if valid_numel is None:
                valid_partition, _ = self._valid_param_grad_partition(param, grad_partition)
                valid_numel = 0 if valid_partition is None else valid_partition.numel()
                self._reflow_valid_grad_numel[param_id] = valid_numel
            if not valid_numel:
                param.grad = None
                continue

            # No flat grad buffer is allocated in bucketwise mode; use grad_partition directly.
            grad_buffer = grad_partition
            buffers.append(grad_buffer)

            grad_position_entry = self.grad_position[param_id]
            sub_group_id, dest_offset, _ = grad_position_entry
            # A sub-group kept on the device (offload_optimizer.ratio < 1) accumulates there and gets no Ready:
            # step() runs torch Adam on it. An NVMe-swapped sub-group gets its Ready in step() too.
            on_device = subgroup_to_device[sub_group_id] != 'cpu'
            checkpoint_step, shared = self._reflow_checkpoint_visits.get(param_id, (None, False))
            checkpointed = checkpoint_step is not None
            # A shared checkpoint weight can receive multiple reductions in this micro-step.
            # Leave its Ready until step() so it only runs on the complete gradient.
            enqueue_ready = (is_boundary and (not checkpointed or (stage_checkpoints and not shared))
                             and sub_group_id in ready_sub_groups)
            stage_checkpoint = enqueue_ready and checkpointed
            boundary_grad = is_boundary and (not checkpointed or stage_checkpoint)
            first_grad = param_id not in self._reflow_window_grad_ids
            self._reflow_window_grad_ids.add(param_id)
            if is_boundary and param_id in self._reflow_boundary_grad_ids and not on_device:
                # A reentrant backward can submit a second gradient after Ready has
                # started reading this range. Finish that use before replacing it.
                self._bucketwise_schedule_enqueue_ranges(enqueues)
                enqueues.clear()
                self._bucketwise_drain_enq_executor()
                clipped_range, pending = self._reflow_retract_pending_range(sub_group_id, dest_offset,
                                                                            grad_partition.numel())
                if not pending:
                    self._bucketwise_wait_inflight_updates()
                    for event in self._bucketwise_inflight_h2d_events:
                        if event is not None:
                            event.synchronize()
                    if clipped_range is not None:
                        self._reflow_rollback_committed(sub_group_id, *clipped_range)

            if grad_partition.dtype != self.gradient_accumulation_dtype:
                converted_grad = grad_partition.to(self.gradient_accumulation_dtype)
            else:
                converted_grad = grad_partition
            reads_ipg = False
            if check_source and converted_grad is grad_partition:
                storage = converted_grad.untyped_storage().data_ptr()
                reads_ipg = storage == ipg_storage
                if (checkpoint_grads and not reads_ipg and param.grad is not None
                        and storage == param.grad.untyped_storage().data_ptr()):
                    # Autograd can reuse an unbucketed checkpoint gradient during recomputation.
                    converted_grad = converted_grad.clone()
            # One handoff covers the reduced bucket. Only a new producer-side cast or clone needs another.
            if wait_for_reduction or (stream_needs_sync and converted_grad is not grad_partition):
                copy_grad_stream.wait_stream(current_stream)
                wait_for_reduction = False
            if self.dtype == torch.float16:
                self.inf_or_nan_tracker.logical_or_(has_inf_or_nan(converted_grad))

            grad_numel = grad_buffer.numel()

            if not first_grad:
                if param_id in self._grad_scratch_batch:
                    self._submit_grad_scratch()
                # Intermediate scratch additions already run in order on the single worker.
                if is_boundary or not (self._single_grad_buffer and self._bucketwise_single_worker):
                    self._wait_for_accum_gradient(param_id)

            if first_grad:
                pending_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=True)
                pending_slice = pending_buffer.narrow(0, dest_offset, grad_numel)
                persist = self._persist_grad_dependency(sub_group_id, dest_offset,
                                                        grad_numel) if self._single_grad_buffer else None
                if persist is not None and not is_boundary:
                    scratch_dst = pending_slice
                else:
                    if persist is not None:
                        # Boundary Ready still receives its usual DMA event for the completed gradient.
                        self._reflow_mark_persist_demand()
                        self._wait_for_pending_state_updates(sub_group_id=sub_group_id)
                    with copy_scope():
                        pending_slice.copy_(converted_grad.view(pending_slice.shape), non_blocking=True)
                        if enqueue_ready or reads_ipg:
                            copy_event = self._new_copy_event(copy_grad_stream)
                            if reads_ipg:
                                self._ipg_read_events[comm_dtype] = copy_event
                # No gradient accumulation: this micro-step is also the boundary, so use the GPU
                # grad tensor directly for the norm/enqueue below.
                if is_boundary:
                    grad_buffer = converted_grad
                    grad_numel = grad_buffer.numel()
            else:
                if on_device:
                    # The slot is on the device: add the gradient to it on the copy stream, where this window's
                    # earlier writes of the slot went.
                    pending_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=True)
                    dst_slice = pending_buffer.narrow(0, dest_offset, grad_numel)
                    with copy_scope():
                        dst_slice.add_(converted_grad.view(dst_slice.shape))
                        if reads_ipg:
                            copy_event = self._new_copy_event(copy_grad_stream)
                            self._ipg_read_events[comm_dtype] = copy_event
                    if is_boundary:
                        # The norm reads the sum on the bucket's producer stream: the batched norm after the loop
                        # waits for the copy stream once per bucket, a per-parameter norm here.
                        if stream_needs_sync:
                            if batched_norms is None:
                                current_stream.wait_stream(copy_grad_stream)
                            else:
                                norm_waits_copy_stream = True
                        grad_buffer = dst_slice
                        grad_numel = grad_buffer.numel()
                elif is_boundary:
                    pending_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=True)
                    dst_slice = pending_buffer.narrow(0, dest_offset, grad_numel)
                    if accum_staging is None and norm_staging is not None:
                        # Norms on the reduction stream reuse the prefix. Give each simultaneous copy-stream
                        # accumulation its own slice beyond the largest norm, so neither stream waits for reuse.
                        largest_partition = max(part.numel() for part in grad_partitions)
                        accum_staging = norm_staging[largest_partition:].view(converted_grad.dtype)
                        norm_staging = norm_staging[:largest_partition]
                    use_bucket_staging = accum_staging is not None and grad_numel <= accum_staging.numel()
                    # The norm only needs the sum. The next bucket write must also wait for its D2H copy.
                    staging_read_needs_event = use_bucket_staging and stream_needs_sync
                    with copy_scope():
                        if use_bucket_staging:
                            accum_gpu = accum_staging[:grad_numel]
                            accum_staging = accum_staging[grad_numel:]
                            accum_gpu.copy_(dst_slice, non_blocking=True)
                        else:
                            accum_gpu = dst_slice.to(converted_grad.device, non_blocking=True)
                        accum_gpu.add_(converted_grad.view(accum_gpu.shape))
                        if stream_needs_sync:
                            accum_event = get_accelerator().Event()
                            accum_event.record(copy_grad_stream)
                        dst_slice.copy_(accum_gpu, non_blocking=True)
                        if enqueue_ready or staging_read_needs_event:
                            copy_event = self._new_copy_event(copy_grad_stream)
                            if staging_read_needs_event:
                                self._ipg_read_events[comm_dtype] = copy_event
                    if stream_needs_sync:
                        current_stream.wait_event(accum_event)
                        # A temporary allocated on the copy stream must also stay live through the norm read.
                        accum_gpu.record_stream(current_stream)
                    grad_buffer = accum_gpu
                    grad_numel = grad_buffer.numel()
                elif self._single_grad_buffer:
                    pending_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=True)
                    scratch_dst = pending_buffer.narrow(0, dest_offset, grad_numel)
                else:
                    # The active slot written below as accumulation scratch still holds the previous step's grads,
                    # which that step's async state commit reads. Wait for that commit first; it is usually done
                    # by now, and the wait is a no-op once the future has been collected.
                    self._reflow_mark_persist_demand()
                    self._wait_for_pending_state_updates(sub_group_id=sub_group_id)
                    # CPU-side BF16 accumulation using AVX (avoid CPU->GPU->CPU round-trip).
                    active_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=False)
                    src_slice = active_buffer.narrow(0, dest_offset, grad_numel)
                    pending_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=True)
                    dst_slice = pending_buffer.narrow(0, dest_offset, grad_numel)
                    with copy_scope():
                        src_slice.copy_(converted_grad.view(src_slice.shape), non_blocking=True)
                    copy_event = self._new_copy_event(copy_grad_stream)
                    if reads_ipg:
                        self._ipg_read_events[comm_dtype] = copy_event
                    if accumulate_submit is not None:
                        # Capture values eagerly via default args (avoid late-binding closure bug).
                        def _accumulate_worker(_copy_event=copy_event, _dst_slice=dst_slice, _src_slice=src_slice):
                            _copy_event.synchronize()
                            ReflowCPUAdam.bf16_accumulate(_dst_slice.view(-1), _src_slice.view(-1))

                        future = accumulate_submit(_accumulate_worker)
                        self._bucketwise_accumulation_futures[param_id] = future
                        grad_buffer = dst_slice
                    else:
                        copy_event.synchronize()
                        ReflowCPUAdam.bf16_accumulate(dst_slice.view(-1), src_slice.view(-1))
                        grad_buffer = dst_slice
                    grad_numel = grad_buffer.numel()

            if scratch_dst is not None:
                if scratch_capacity is None:
                    # Most buckets fit in one rank-local chunk. Oversized parameters bypass the reduction
                    # bucket and are staged in chunks so they cannot size the entire scratch pool.
                    scratch_capacity = min(sum(part.numel() for part in grad_partitions),
                                           self._ipg_bucket_capacity(bucket))
                self._queue_grad_scratch(param_id, scratch_dst, converted_grad, copy_scope,
                                         comm_dtype if reads_ipg else None, scratch_capacity, persist)

            if is_boundary:
                self._pending_grad_ready = True
                if boundary_grad:
                    self._reflow_boundary_grad_ids.add(param_id)
                if enqueue_ready:
                    enqueues.append((sub_group_id, dest_offset, grad_numel, copy_event, stage_checkpoint))
                if batched_norms is not None:
                    # Norms run together after the loop, still on the bucket's producer stream before its next write.
                    norm_input = grad_buffer.view(-1)
                    if valid_numel < grad_numel:
                        norm_input = norm_input[:valid_numel]
                    batched_norms.append((param, param_id, norm_input))
                else:
                    if norm_staging is not None and grad_numel <= norm_staging.numel():
                        # The copy and the norm both run on the bucket's producer stream before its next write.
                        norm_input = norm_staging[:grad_numel]
                        norm_input.copy_(grad_buffer.view(-1))
                        grad_buffer = norm_input
                    self.norm_for_param_grads[param_id] = self._param_partition_norm2(param, grad_buffer)

            if not is_sync_device:
                if param.grad is not None:
                    param.grad.record_stream(current_stream)
                # The copy runs later on copy_grad_stream; record the source against it so the caching allocator does
                # not hand that memory to the next bucket before the copy reads it.
                if stream_needs_sync:
                    converted_grad.record_stream(copy_grad_stream)
            param.grad = None

        return buffers, norm_waits_copy_stream

    @staticmethod
    def _reflow_probe_batched_norms():
        """Whether this torch computes several norms in one launch while accumulating in the norm dtype."""
        try:
            torch._foreach_norm([torch.zeros(1, dtype=torch.bfloat16)], 2, dtype=get_norm_dtype())
        except (AttributeError, TypeError, RuntimeError):
            return False
        return True

    def reset_cpu_buffers(self):
        super().reset_cpu_buffers()
        self._reflow_window_grad_ids.clear()
        self._reflow_window_hyperparams.clear()
        self._reflow_hyperparams_changed = False
        self._reflow_boundary_grad_ids.clear()
        self._reflow_checkpoint_visits.clear()
        self._reflow_modified_gradient_ids.clear()
        self._pending_grad_ready = False

        # Reset per-iteration pending/inflight state.
        self._published_ready_groups.clear()
        self._pending_checkpoint_groups.clear()
        self._staged_ready_ranges.clear()
        self._bucketwise_group_target_step.clear()
        for sub_group_id in range(len(self._bucketwise_pending_ranges_by_group)):
            self._bucketwise_pending_ranges_by_group[sub_group_id].clear()
            self._bucketwise_pending_elems_by_group[sub_group_id] = 0
        self._bucketwise_inflight_h2d_events.clear()
        self._bucketwise_last_copy_event_by_group.clear()
        self._bucketwise_pending_range_events_by_group.clear()
        if self._bucketwise_inflight_futures is not None:
            self._bucketwise_inflight_futures.clear()
        self._bucketwise_cancel_version = 0
        self._bucketwise_worker_error = None
        self._reflow_fused_jobs.clear()
        for sub_group_id in range(len(self._reflow_commit_logs)):
            self._reflow_commit_logs[sub_group_id] = None

    def zero_grad(self, set_to_none=True):
        # An explicit zero_grad may discard a window after Ready has published a
        # preview. Drain only on this uncommon path, then restore those weights.
        window_ids = getattr(self, "_reflow_window_grad_ids", None)
        if window_ids and not getattr(self, "_reflow_in_overflow_cleanup", False):
            self._wait_for_accum_gradient()
            self._wait_for_pending_state_updates()
            self._bucketwise_drain_enq_executor()
            self._bucketwise_cancel_inflight_updates()
            self._bucketwise_wait_inflight_updates()
            for event in self._bucketwise_inflight_h2d_events:
                if event is not None:
                    event.synchronize()
            self.copy_grad_stream.synchronize()
            self._reflow_rollback_all_committed()
            for sub_group_id in self._published_ready_groups:
                self._restore_fp16_params_from_master(sub_group_id)
            if self.dtype == torch.float16:
                with get_accelerator().stream(self.reduce_and_partition_stream):
                    self.inf_or_nan_tracker.zero_()
            checkpoint_visits = self._reflow_checkpoint_visits.copy()
            worker_error = self._bucketwise_worker_error
            self.reset_cpu_buffers()
            self._bucketwise_worker_error = worker_error
            self._reflow_checkpoint_visits.update(checkpoint_visits)
        return super().zero_grad(set_to_none=set_to_none)

    def _overflow_clean_up(self, prev_scale):
        # A staged CPU result has not changed the GPU weight. Restore resident groups
        # that could have published a preview, as well as NVMe parameter partitions.
        restore_groups = [
            i for i, flat in enumerate(self.fp16_partitioned_groups_flat)
            if flat is None or i in self._published_ready_groups
        ]
        # The master is the pre-step weight again before it is cast back onto the GPU params. The parent's cleanup
        # reaches reset_cpu_buffers, which clears the window's records.
        self._reflow_rollback_all_committed()
        self._reflow_in_overflow_cleanup = True
        try:
            super()._overflow_clean_up(prev_scale)
        finally:
            self._reflow_in_overflow_cleanup = False
        if restore_groups:
            if self._bucketwise_h2d_stream is not None:
                self._bucketwise_h2d_stream.synchronize()
            for sub_group_id in restore_groups:
                self._restore_fp16_params_from_master(sub_group_id)

    # ------------------------------------------------------------------ #
    # async state update workers
    # ------------------------------------------------------------------ #
    def _submit_state_updates(self, sub_group_ids, combined_scale):
        # Capture the gradient slot and LR scheduler values before step() returns. One pool
        # job commits subgroups in order because they temporarily share group['params'].
        # Per-subgroup completion still releases readers as soon as their master is ready.
        commits = []
        for sub_group_id in sub_group_ids:
            log = self._reflow_commit_logs[sub_group_id]
            committed = () if log is None else log.spans()
            numel = self.fp32_partitioned_groups_flat[sub_group_id].numel()
            ranges = reflow_utils.complement_ranges(numel, committed)
            if not ranges:
                # Ready's writers fence their stores, and step() joins them and checks failures before submission.
                continue
            group_id = self.sub_group_to_group_id[sub_group_id]
            group = self.optimizer.param_groups[group_id]
            hyperparams = {key: value for key, value in group.items() if key != 'params'}
            grad = self._cpu_grad_double_buffers[sub_group_id][self._active_grad_buffer_idx]
            commits.append((sub_group_id, group_id, {group_id: hyperparams}, grad, ranges))
            if self._single_grad_buffer:
                self._persist_grad_reads[sub_group_id] = (ranges, 0)
        if not commits:
            return

        # The executor's own Future covers the last (often only) subgroup.
        earlier = {entry[0]: Future() for entry in commits[:-1]}

        def commit_all():
            restore_affinity = not self._state_commit_fixed_affinity and hasattr(os, "sched_getaffinity")
            original_cpus = os.sched_getaffinity(0) if restore_affinity else None
            started = time.perf_counter()
            persisted = 0
            try:
                for sub_group_id, group_id, hyperparams, grad, ranges in commits:
                    persisted += self._commit_subgroup_state(sub_group_id, group_id, hyperparams, grad, combined_scale,
                                                             ranges)
                    if sub_group_id in earlier:
                        earlier[sub_group_id].set_result(None)
            finally:
                if restore_affinity:
                    self._pin_current_thread(original_cpus)
            return started, time.perf_counter() - started, persisted

        try:
            tail = self._bucketwise_update_executor.submit(commit_all)
        except Exception as error:
            tail = Future()
            tail.set_exception(error)

        if earlier:

            def release_readers_on_failure(done):
                try:
                    done.result()
                except BaseException as error:
                    # Also release readers if the executor failed before commit_all could start.
                    for completed in earlier.values():
                        if not completed.done():
                            completed.set_exception(error)

            tail.add_done_callback(release_readers_on_failure)
            self._pending_state_updates_by_subgroup.update(earlier)
        self._pending_state_updates_by_subgroup[commits[-1][0]] = tail
        self._last_state_update_future = tail
        return tail

    def _commit_subgroup_state(self, sub_group_id, group_id, hyperparams, grad, combined_scale, ranges):
        group = self.optimizer.param_groups[group_id]
        original_params = group['params']
        param = self.fp32_partitioned_groups_flat[sub_group_id]
        group['params'] = [param]
        persisted = 0
        try:
            buffers = [None] * len(self.optimizer.param_groups)
            buffers[group_id] = grad
            applied_mask = None
            for start, count in ranges:
                for offset in range(start, start + count, _STATE_COMMIT_SLICE_ELEMS):
                    if not self._state_commit_fixed_affinity:
                        # With explicit phase limits, backward can change the mask between slices.
                        mask = self._state_commit_cpu_affinity_mask()
                        if mask != applied_mask:
                            self._pin_current_thread(mask)
                            applied_mask = mask
                    slice_numel = min(_STATE_COMMIT_SLICE_ELEMS, start + count - offset)
                    self.optimizer.step_state_halfgrad(half_grad_buffers=buffers,
                                                       combined_scale=combined_scale,
                                                       element_range=(offset, slice_numel),
                                                       group_hyperparams=hyperparams)
                    if self._single_grad_buffer:
                        # The CPU kernel has finished reading this slice, even if later slices still need the slot.
                        self._persist_grad_reads[sub_group_id] = (ranges, offset + slice_numel)
                    persisted += slice_numel
            self.optimizer.memory_fence()
        finally:
            group['params'] = original_params
        return persisted

    # ------------------------------------------------------------------ #
    # fused commit budget
    # ------------------------------------------------------------------ #
    @property
    def _reflow_fused_enabled(self):
        return any(ratio != 1.0 for ratio in self._reflow_persist_ratios)

    def _reflow_setup_persist_budget(self):
        # A fused commit is undone by a rollback when the step is clipped or its hyperparameters change, and a
        # rollback of a low-precision master would carry its rounding; such a run keeps every element on Persist.
        low_precision_master = self.master_weights_and_grads_dtype != torch.float32
        ratios, overrode = self._reflow_config.persist_ratios(
            scale_may_change=self.clip_grad > 0. or self.dynamic_loss_scale,
            fused_commit_supported=self.optimizer.fused_commit_supported and not low_precision_master)
        if overrode:
            logger.warning("zero_optimization.reflow.persist_ratio applies to Adam with an FP32 master; ReflowCPULion "
                           "has no fused commit and a low-precision master cannot be rolled back exactly, so Persist "
                           "keeps every element.")
        self._reflow_persist_ratios = ratios
        # "search": measure the iteration time of a few shares and keep the fastest (see _reflow_search_observe).
        # The clipped share is searched on its own, on clipped steps only, while the backward share is kept.
        self._reflow_search = self._reflow_new_search() if ratios[0] == "search" else None
        self._reflow_search_clipped = self._reflow_new_search() if ratios[1] == "search" else None
        num_groups = len(self.fp16_groups)
        self._reflow_fused_from = [None] * num_groups
        self._reflow_fused_from_clipped = [None] * num_groups
        self._reflow_commit_logs = [None] * num_groups
        self._reflow_fusable_counts = [0] * num_groups
        self._reflow_mandatory_persist = 0
        if not self._reflow_fused_enabled:
            return

        has_tp = pg_utils.is_parallel(self.model_parallel_group)
        for i in self._reflow_ready_sub_groups:
            numel = self.fp32_partitioned_groups_flat[i].numel()
            # Replicas must take the same arithmetic path even when rank-local budgets differ. Keep these
            # subgroups on the two-pass path, which also avoids rescaling speculative updates to shared K/V.
            replicated = has_tp and any(
                not is_model_parallel_parameter(p) or get_tp_replicated_flat_range(p) is not None
                for p in self.fp16_groups[i])
            if self.fp16_partitioned_groups_flat[i] is None or replicated:
                self._reflow_mandatory_persist += numel
            else:
                self._reflow_fusable_counts[i] = numel
                # Ready skips entirely padded parameter partitions; Persist still updates those slots.
                for param in self.fp16_groups[i]:
                    partition_size = param.partition_numel()
                    if partition_size * self._get_param_partition_rank(param) >= param.ds_numel:
                        self._reflow_mandatory_persist += partition_size
        self._reflow_plan_fused_window()

    def _reflow_plan_fused_window(self, clipped=False):
        """Plan backward before the window opens, or the final pass once its scale is known.

        Persist keeps the lowest offsets of the lowest subgroups. Their gradients arrive last,
        so their Ready has the least backward left to hide behind and stays the shorter
        params-only pass. A clipped step can use the latest measurement in its final pass.
        """
        counts = self._reflow_fusable_counts
        total = sum(counts)
        ratio = self._reflow_persist_ratios[clipped]
        if ratio == "search":
            search = self._reflow_search_clipped if clipped else self._reflow_search
            ratio = search["current"]
        if ratio == "gap":
            estimate = self._reflow_persist_budgets[clipped]
            if estimate is None:
                # Both passes target the first submission. Borrow a starting estimate
                # without adding an observation to the other pass's history.
                estimate = self._reflow_persist_budgets[not clipped]
            budget = total if estimate is None else int(estimate)
        else:
            budget = int(total * ratio)
        fused_from = [None] * len(counts)
        fused = 0
        for sub_group_id, count in enumerate(counts):
            persisted = min(count, budget)
            if persisted < count:
                persisted -= persisted % _FUSED_BOUNDARY_ALIGN
                fused_from[sub_group_id] = persisted
                fused += count - persisted
            budget -= persisted
        if clipped:
            self._reflow_fused_from_clipped = fused_from
        else:
            self._reflow_fused_from = fused_from
        if fused and not self._reflow_plan_logged:
            self._reflow_plan_logged = True
            phase = "the final pass" if clipped else "backward"
            log_dist(
                f"Reflow commits {fused} of {total} optimizer elements during {phase}. "
                f"Persist covers the rest (share setting: {self._reflow_persist_ratios[clipped]}).",
                ranks=[0])

    @staticmethod
    def _reflow_new_search(candidates=(1.0, 0.5, 0.25, 0.0), probe_steps=2, exploit_steps=100):
        return {
            "candidates": list(candidates),
            "probe": list(range(len(candidates))),  # candidate indices still to measure in this round
            "times": {},
            "current": candidates[0],
            "steps_on_current": 0,
            "exploit_left": 0,
            "probe_steps": probe_steps,
            "exploit_steps": exploit_steps,
            "last_step_at": None,
        }

    def _reflow_search_observe(self, now=None, iteration_time=None):
        """Credit the last iteration to the shares that produced it and move the searches on.

        The share chosen at the end of step N decides the Ready of window N+1, while the Persist of window N
        runs into its forward, so an interval is credited to a share only on the second step on it. The
        backward share is searched on every iteration. The clipped share is searched only on iterations whose
        step clipped or rescaled, and only while the backward share is being kept, so the two never move at
        once. Ranks agree on the time by taking the maximum, so they keep the same shares.
        """
        search, clipped = self._reflow_search, self._reflow_search_clipped
        if search is None and clipped is None:
            return
        state = search or clipped
        now = time.perf_counter() if now is None else now
        last, state["last_step_at"] = state["last_step_at"], now
        if iteration_time is None:
            if last is None:
                return
            iteration_time = now - last
        step_clipped, self._reflow_last_step_clipped = self._reflow_last_step_clipped, False
        shared = None

        def agreed():
            nonlocal shared
            if shared is None:
                shared = iteration_time
                if dist.is_initialized() and dist.get_world_size() > 1:
                    value = torch.tensor([iteration_time],
                                         dtype=torch.float64,
                                         device=get_accelerator().current_device_name())
                    dist.all_reduce(value, op=dist.ReduceOp.MAX)
                    shared = value.item()
            return shared

        backward_probing = search is not None and bool(search["probe"])
        if search is not None:
            self._reflow_search_step(search, agreed, "persist_ratio")
        if clipped is not None and step_clipped and not backward_probing:
            self._reflow_search_step(clipped, agreed, "persist_ratio_clipped")

    @staticmethod
    def _reflow_search_step(search, iteration_time, name):
        """One observation for one search: probe every candidate, keep the fastest, re-probe its neighbours."""
        search["steps_on_current"] += 1
        if search["steps_on_current"] < search["probe_steps"]:
            return
        candidates = search["candidates"]
        index = candidates.index(search["current"])
        if search["probe"]:
            # Only a probe needs the (rank-agreed) time; the exploit phase just counts steps.
            search["times"][index] = iteration_time()
            search["probe"].remove(index)
            if search["probe"]:
                search["current"] = candidates[search["probe"][0]]
            else:
                best = min(search["times"], key=search["times"].get)
                search["current"] = candidates[best]
                search["exploit_left"] = search["exploit_steps"]
                log_dist(f"Reflow {name} search: " + ", ".join(f"{candidates[i]}: {t * 1000:.0f} ms"
                                                               for i, t in sorted(search["times"].items())) +
                         f" -> keeping {candidates[best]} for {search['exploit_steps']} steps",
                         ranks=[0])
            search["steps_on_current"] = 0
            return
        search["exploit_left"] -= search["probe_steps"]
        if search["exploit_left"] <= 0:
            # Re-measure the neighbours of the kept share and the share itself.
            search["times"] = {}
            search["probe"] = [i for i in (index - 1, index, index + 1) if 0 <= i < len(candidates)]
            search["current"] = candidates[search["probe"][0]]
        search["steps_on_current"] = 0

    def _reflow_mark_persist_demand(self):
        if self._reflow_last_commit is not None and self._reflow_window_first_task_at is None:
            self._reflow_window_first_task_at = time.perf_counter()

    def _reflow_update_persist_gap(self):
        sample, self._reflow_last_commit = self._reflow_last_commit, None
        if sample is None:
            return
        clipped, future, started = sample
        elapsed = 0.
        if future is not None:
            # step() has already joined this job and recorded any worker error.
            if self._bucketwise_worker_error is not None:
                return
            started, elapsed, persisted = future.result()
            if persisted and elapsed > 0:
                self._reflow_persist_rate = persisted / elapsed
        if self._reflow_persist_rate is None:
            return
        available = max(0., self._reflow_window_first_task_at - started)
        mandatory = self._reflow_mandatory_persist
        capacity = min(sum(self._reflow_fusable_counts) + mandatory, available * self._reflow_persist_rate)
        previous = self._reflow_persist_budgets[clipped]
        self._reflow_persist_budgets[clipped] = reflow_utils.persist_gap_budget(previous, capacity, elapsed
                                                                                > available, mandatory)

    def _reflow_track_fused_job(self, work_item, rescale):
        """Give a work that commits state its window's commit log and remember the step it commits."""
        sub_group_id = work_item["sub_group_id"]
        log = self._reflow_commit_logs[sub_group_id]
        if log is None:
            log = self._reflow_commit_logs[sub_group_id] = self.optimizer.ds_opt_adam.CommitLog()
        job = self._reflow_fused_jobs.get(sub_group_id)
        if job is None:
            keys = ("grad_buffer_index", "target_step", "combined_scale", *_HYPERPARAMETER_KEYS)
            job = self._reflow_fused_jobs[sub_group_id] = {key: work_item[key] for key in keys}
        elif rescale:
            # Spans committed at the preview scale move to the final scale in this pass. Every shard of
            # the pass starts from that scale; _reflow_finish_rescale_pass moves the job once it is submitted.
            work_item["committed"] = log.spans()
            work_item["rescale_from"] = job["combined_scale"]
        else:
            job["combined_scale"] = work_item["combined_scale"]
        work_item["commit_log"] = log

    def _reflow_finish_rescale_pass(self, combined_scale):
        """After a full-partition rescale pass every committed span is at the final scale."""
        for job in self._reflow_fused_jobs.values():
            job["combined_scale"] = combined_scale

    def _reflow_adam_kernel_args(self, item):
        """The leading arguments of every native Adam kernel: the optimizer and this step's hyperparameters."""
        beta1, beta2 = item["betas"]
        return (self.optimizer.opt_id, item["target_step"], item["lr"], beta1, beta2, item["eps"],
                item["weight_decay"], item["bias_correction"])

    def _reflow_adam_ready_piece(self, native, work_item, kind, start, slices, deferred):
        args = (*self._reflow_adam_kernel_args(work_item), *slices)
        scale = work_item["combined_scale"]
        maximize = work_item["maximize"]
        if kind == "ready":
            native.reflow_adam_update_params_halfgrad(*args, scale, False, maximize, *deferred)
        elif kind == "fused":
            native.reflow_adam_fused_step_halfgrad(*args, scale, maximize, work_item["commit_log"], start, *deferred)
        else:
            native.reflow_adam_rescale_halfgrad(*args, work_item["rescale_from"], scale, maximize, *deferred)

    def _reflow_rollback_committed(self, sub_group_id, offset=None, size=None):
        """Undo this window's fused commits of a subgroup, or of the part of it given, and forget them."""
        job = self._reflow_fused_jobs.get(sub_group_id)
        if job is None:
            return
        log = self._reflow_commit_logs[sub_group_id]
        spans = log.spans()
        if offset is not None:
            spans = reflow_utils.intersect_ranges(spans, offset, size)
        if not spans:
            return
        param = self.fp32_partitioned_groups_flat[sub_group_id]
        state = self.optimizer.state[param]
        master = param.detach().view(-1)
        grads = self._cpu_grad_double_buffers[sub_group_id][job["grad_buffer_index"]].view(-1)
        momentum, variance = state['exp_avg'].view(-1), state['exp_avg_sq'].view(-1)
        native = self.optimizer.ds_opt_adam
        args = self._reflow_adam_kernel_args(job)

        def rollback():
            for start, count in spans:
                native.reflow_adam_rollback_halfgrad(
                    *args, *(tensor.narrow(0, start, count) for tensor in (master, grads, momentum, variance)),
                    job["combined_scale"], job["maximize"])

        # The pool threads own the worker cores and run after the commit that may still write this master.
        submit = self._bucketwise_update_submit
        if submit is None:
            rollback()
        else:
            submit(rollback).result()
        if offset is None:
            log.clear()
        else:
            log.erase(offset, size)

    def _reflow_rollback_all_committed(self):
        for sub_group_id in list(self._reflow_fused_jobs):
            self._reflow_rollback_committed(sub_group_id)

    def _record_state_update_error(self, error):
        # Surface a state-update worker failure through the same all-reduced flag the bucketwise
        # workers use, so a failure on only some ranks aborts the step on ALL ranks together (the next
        # _check_bucketwise_worker_error all-reduces it) instead of this rank raising alone and hanging
        # its peers at the following collective.
        if self._bucketwise_worker_error is None:
            self._bucketwise_worker_error = error

    def _persist_grad_dependency(self, sub_group_id, offset, count):
        read = self._persist_grad_reads.get(sub_group_id)
        if read is None:
            return None
        ranges, consumed = read
        end = offset + count
        start = max(offset, consumed)
        if start >= end:
            return None
        index = bisect_right(ranges, (start, ))
        if index:
            last_offset, last_size = ranges[index - 1]
            if last_offset + last_size > start:
                return self._pending_state_updates_by_subgroup.get(sub_group_id)
        if index < len(ranges) and ranges[index][0] < end:
            return self._pending_state_updates_by_subgroup.get(sub_group_id)
        return None

    def _wait_for_pending_state_updates(self, sub_group_id=None):
        """Wait for pending state-update workers (one subgroup, or all if sub_group_id is None)."""
        if sub_group_id is not None:
            future = self._pending_state_updates_by_subgroup.get(sub_group_id, None)
            if future is None:
                return
            try:
                future.result()
            except Exception as e:
                if dist.get_rank() == 0:
                    logger.warning(f"Error waiting for state update worker (subgroup {sub_group_id}): {e}")
                self._record_state_update_error(e)
            finally:
                self._pending_state_updates_by_subgroup.pop(sub_group_id, None)
                self._persist_grad_reads.pop(sub_group_id, None)
        else:
            future = getattr(self, '_last_state_update_future', None)
            if future is None:
                return
            self._reflow_mark_persist_demand()
            try:
                # One pool job owns every resident subgroup in this step.
                future.result()
            except Exception as e:
                if dist.get_rank() == 0:
                    logger.warning(f"Error waiting for state update workers: {e}")
                self._record_state_update_error(e)
            finally:
                self._last_state_update_future = None
                self._pending_state_updates_by_subgroup.clear()
                self._persist_grad_reads.clear()

    def _acquire_grad_scratch(self, capacity, dtype):
        free = self._grad_scratch_free
        if not free:
            for slot, (future, _, _) in self._grad_scratch_inflight.items():
                if not future.done():
                    # The FIFO worker cannot finish a later chunk ahead of this one.
                    if self._bucketwise_single_worker:
                        break
                    continue
                try:
                    future.result()
                except Exception:
                    # The drain reports the failure and fences any unfinished D2H before reuse.
                    continue
                del self._grad_scratch_inflight[slot]
                free.add(slot)
                break
        if not free:
            self._grad_scratch.append(get_accelerator().pin_empty(capacity, dtype=dtype))
            return len(self._grad_scratch) - 1
        for slot in free:
            if self._grad_scratch[slot].numel() >= capacity:
                free.remove(slot)
                return slot
        slot = next(iter(free))
        buffer = self._grad_scratch[slot]
        self._grad_scratch[slot] = get_accelerator().pin_empty(capacity, dtype=dtype)
        free.remove(slot)
        get_accelerator().unpin_memory(buffer)
        return slot

    def _queue_grad_scratch(self, param_id, dst, grad, copy_scope, ipg_dtype, capacity, persist):
        """Pack the bucket's D2H copies into reusable pinned chunks."""
        src = grad.view(-1)
        offset = 0
        while offset < dst.numel():
            used = self._grad_scratch_used
            if not used:
                self._grad_scratch_slot = self._acquire_grad_scratch(capacity, grad.dtype)
            count = min(dst.numel() - offset, capacity - used)
            scratch = self._grad_scratch[self._grad_scratch_slot].narrow(0, used, count)
            with copy_scope():
                scratch.copy_(src.narrow(0, offset, count), non_blocking=True)
            self._grad_scratch_batch[param_id] = (dst.narrow(0, offset, count), scratch, persist)
            if ipg_dtype is not None:
                self._grad_scratch_ipg_dtype = ipg_dtype
            self._grad_scratch_used += count
            offset += count
            if self._grad_scratch_used == capacity:
                self._submit_grad_scratch()

    def _submit_grad_scratch(self):
        batch = self._grad_scratch_batch
        event = self._new_copy_event(self.copy_grad_stream)
        if self._grad_scratch_ipg_dtype is not None:
            self._ipg_read_events[self._grad_scratch_ipg_dtype] = event

        def materialize():
            event.synchronize()
            if not self._bucketwise_single_worker:
                for dependency in {persist for _, _, persist in batch.values() if persist is not None}:
                    dependency.result()
            for dst, src, persist in batch.values():
                if persist is not None:
                    dst.copy_(src)
                else:
                    ReflowCPUAdam.bf16_accumulate(dst, src)

        try:
            future = self._bucketwise_update_submit(materialize)
        except Exception as error:
            future = Future()
            future.set_exception(error)
        self._grad_scratch_inflight[self._grad_scratch_slot] = (future, event, batch.keys())
        self._grad_scratch_slot = None
        self._grad_scratch_used = 0
        self._grad_scratch_batch = {}
        self._grad_scratch_ipg_dtype = None

    def _wait_for_grad_scratch(self, slot):
        pending = self._grad_scratch_inflight.get(slot)
        if pending is None:
            return
        future, event, _ = pending
        if not future.done():
            self._reflow_mark_persist_demand()
        try:
            future.result()
        except Exception as error:
            # Submission or a dependency can fail before the worker reaches its DMA wait.
            self._reflow_mark_persist_demand()
            event.synchronize()
            self._record_bucketwise_worker_error(error)
        del self._grad_scratch_inflight[slot]
        self._grad_scratch_free.add(slot)

    def _wait_for_accum_gradient(self, param_id=None):
        """Wait until the requested gradient buffers are no longer used by accumulation workers."""
        for slot, pending in tuple(self._grad_scratch_inflight.items()):
            if param_id is None or param_id in pending[2]:
                self._wait_for_grad_scratch(slot)
        if param_id is None:
            futures = list(self._bucketwise_accumulation_futures.values())
            self._bucketwise_accumulation_futures.clear()
        else:
            future = self._bucketwise_accumulation_futures.pop(param_id, None)
            if future is None:
                return
            futures = (future, )
        for future in futures:
            try:
                future.result()
            except Exception as e:
                self._record_bucketwise_worker_error(e)

    def _get_cpu_grad_buffer(self, sub_group_id, pending=False):
        if sub_group_id >= len(self._cpu_grad_double_buffers):
            return self.fp32_partitioned_groups_flat[sub_group_id].grad
        buffers = self._cpu_grad_double_buffers[sub_group_id]
        if buffers is None:
            return self.fp32_partitioned_groups_flat[sub_group_id].grad
        index = self._pending_grad_buffer_idx if pending else self._active_grad_buffer_idx
        return buffers[index]

    def _complete_pending_gradient_window(self):
        # The parent ZeRO-3 fills these partitions with zeros or copies their earlier
        # micro-step gradients at the boundary. ReFlow owns the CPU buffers instead.
        if self._reflow_gradient_partitions is None:
            self._reflow_gradient_partitions = []
            for sub_group_id, group in enumerate(self.fp16_groups):
                for param in group:
                    if not param.requires_grad:
                        continue
                    if param.partition_numel() * self._get_param_partition_rank(param) >= param.ds_numel:
                        continue
                    param_id = self.get_param_id(param)
                    position = self.grad_position.get(param_id)
                    if position is not None and position[2] > 0:
                        self._reflow_gradient_partitions.append((param_id, sub_group_id, position[1], position[2]))
        if len(self._reflow_boundary_grad_ids) == len(self._reflow_gradient_partitions):
            return False, self._reflow_modified_gradient_ids
        ready_after_norm = self._reflow_modified_gradient_ids.copy()
        ranges = []
        for param_id, sub_group_id, offset, numel in self._reflow_gradient_partitions:
            if param_id in self._reflow_boundary_grad_ids:
                continue
            grad_buffer = self._get_cpu_grad_buffer(sub_group_id, pending=True).narrow(0, offset, numel)
            has_boundary_norm = (param_id in self.norm_for_param_grads
                                 and param_id not in self._reflow_modified_gradient_ids)
            if param_id not in self._reflow_window_grad_ids:
                grad_buffer.zero_()
                self.norm_for_param_grads[param_id] = 0.0
            elif not has_boundary_norm:
                # A local gradient setter can leave a norm from an earlier micro-step.
                self._wait_for_accum_gradient(param_id)
                grad_for_norm = grad_buffer.to(get_accelerator().current_device_name(), non_blocking=True)
                self.norm_for_param_grads[param_id] = self._param_partition_norm2(self.param_dict[param_id],
                                                                                  grad_for_norm)
            self._pending_grad_ready = True
            if sub_group_id in self._reflow_ready_set:
                # Checkpointed gradients with a final norm have no backward or norm computation left
                # to overlap here. Use the final scale for their first Ready if clipping is enabled.
                if has_boundary_norm and self.clip_grad > 0.:
                    ready_after_norm.add(param_id)
                elif param_id not in ready_after_norm:
                    ranges.append((sub_group_id, offset, numel, None, False))
        # One job of the enqueue thread takes every range, as for a reduced bucket; none is a bucket's remainder.
        self._bucketwise_schedule_enqueue_ranges(ranges, flush_remainder=False)
        return bool(ranges), ready_after_norm

    def _activate_pending_cpu_grads_if_ready(self, flush_pending):
        # The enqueue thread chooses the gradient slot at submission. Once it drains, every
        # running Ready owns its slot and can finish while the host decides clipping/overflow.
        self._bucketwise_drain_enq_executor()
        if self._pending_grad_ready:
            if flush_pending:
                self._bucketwise_flush_all_pending(use_pending_buffer=True, combined_scale=self.loss_scale)
            if not self._single_grad_buffer:
                self._active_grad_buffer_idx = self._pending_grad_buffer_idx
            self._pending_grad_ready = False

    # ------------------------------------------------------------------ #
    # cpu_bucketwise pipeline
    # ------------------------------------------------------------------ #
    def _bucketwise_drain_enq_executor(self):
        """Block until all async enqueue work has been reflected in the pending ranges.

        ``_bucketwise_schedule_enqueue_range`` submits enqueue work asynchronously; before
        flushing we must ensure every gradient range has landed in the pending structures,
        otherwise a range is dropped and the parameter update is silently skipped.
        """
        # A single FIFO worker makes the last real job a fence for all earlier enqueues.
        future = self._last_enqueue_future
        if future is not None:
            try:
                future.result(timeout=30.0)
            except Exception as e:
                self._record_bucketwise_worker_error(e)
            else:
                self._last_enqueue_future = None

    def _bucketwise_schedule_enqueue_ranges(self, ranges, flush_remainder=True):
        """Schedule the range enqueues of one reduced bucket, in order, as a single job of the enqueue thread.

        ``ranges`` holds the argument tuples of ``_bucketwise_enqueue_range``; a job per parameter costs a Future
        and a queue hand-off each on the thread that drives backward. Falls back to running inline when there is
        no enqueue executor.
        """
        if not ranges or not self.is_gradient_accumulation_boundary():
            return
        ranges = tuple(ranges)

        def enqueue_all():
            for entry in ranges:
                self._bucketwise_enqueue_range(*entry)
            if flush_remainder:
                self._bucketwise_flush_bucket_remainder(dict.fromkeys(entry[0] for entry in ranges))

        enq_submit = getattr(self, "_bucketwise_enq_submit", None)
        if enq_submit is None:
            enqueue_all()
            return
        try:
            self._last_enqueue_future = enq_submit(enqueue_all)
        except Exception:
            self._bucketwise_drain_enq_executor()
            enqueue_all()

    @staticmethod
    def _reflow_group_hyperparams(group):
        """The values of a parameter group that the Ready and Persist kernels read, keyed as a work item carries
        them. Betas as a tuple, so a group that holds them as a list compares equal to its recorded copy."""
        return {
            "lr": group["lr"],
            "betas": tuple(group["betas"]),
            "eps": group.get("eps", 0.0),
            "weight_decay": group["weight_decay"],
            "bias_correction": group.get("bias_correction", True),
            "maximize": group.get("maximize", False),
        }

    def _reflow_changed_hyperparams(self):
        """The first group whose hyperparameters differ from the ones its Ready used in this window, as
        ``(group_id, used, current)``; None when every group still holds the values its Ready used.

        Ready reads a group's learning rate, betas, eps, weight decay, bias correction and maximize when its
        gradients arrive during backward; ZeRO-Offload reads them inside ``step()``. A schedule applied between
        backward and ``step()`` leaves the previews on the old values, so ``step()`` computes every range again
        with the new ones, as it does when the gradient scale changes.
        """
        groups = self.optimizer.param_groups
        for group_id, used in self._reflow_window_hyperparams.items():
            current = self._reflow_group_hyperparams(groups[group_id])
            if current != used:
                return group_id, used, current
        return None

    def _reflow_discard_hyperparams_previews(self, changed):
        """Undo what this window's fused commits wrote with the old hyperparameters, and warn once."""
        if not self._reflow_hyperparams_warned:
            self._reflow_hyperparams_warned = True
            detail = (" (two flushes of one window saw different values)"
                      if changed is None else f" (group {changed[0]}: {changed[1]} -> {changed[2]})")
            if dist.get_rank() == 0:
                logger.warning(f"Reflow: optimizer hyperparameters changed between backward and step(){detail}. "
                               "Every range of such a step is computed again inside step() with the new values, "
                               "so its Ready overlapped backward for nothing; change them before backward to keep "
                               "the overlap. Reported once.")
        # The final pass commits again with the new hyperparameters; its jobs replace these.
        self._reflow_rollback_all_committed()
        self._reflow_fused_jobs.clear()

    def _reflow_note_preview_outcome(self, discarded):
        """Decide whether the next backward runs Ready, from how the previews of the recent steps ended.

        A step whose final scale differs from the preview scale computes every range again in ``step()``, so
        its backward Ready only competed with backward. With ``ready_preview: "adaptive"``, after
        ``_READY_PREVIEW_SKIP_AFTER`` such steps in a row the ranges stay pending during backward and
        ``step()`` computes them once at the final scale, as it does for ranges below the shard threshold.
        One step that keeps the preview scale brings the backward Ready back.
        """
        self._reflow_discarded_preview_steps = self._reflow_discarded_preview_steps + 1 if discarded else 0
        self._reflow_skip_ready_preview = (self._reflow_config.ready_preview == "adaptive"
                                           and self._reflow_discarded_preview_steps >= _READY_PREVIEW_SKIP_AFTER)

    def _bucketwise_flush_bucket_remainder(self, sub_group_ids):
        """Flush what a reduced bucket left below the shard threshold once that is at least half a shard.

        Gradients arrive one reduced bucket at a time. A remainder held for the next bucket leaves the Ready
        workers idle until then and joins that bucket's own work, and after the last bucket of a backward it only
        starts inside ``step()``. A remainder below half a shard still waits, so small buckets do not turn into
        one Ready batch each.
        """
        half_shard = (self._bucketwise_element_shard_size + 1) // 2
        try:
            with self._bucketwise_enqueue_lock:
                for sub_group_id in sub_group_ids:
                    self._bucketwise_flush_if_pending(sub_group_id, half_shard)
        except Exception as e:
            self._record_bucketwise_worker_error(e)

    def _bucketwise_flush_if_pending(self, sub_group_id, min_elems):
        """Flush a subgroup's pending ranges once at least ``min_elems`` wait, unless backward Ready is paused
        (``ready_preview``). The caller holds the enqueue lock."""
        if self._bucketwise_pending_elems_by_group[sub_group_id] >= min_elems and not self._reflow_skip_ready_preview:
            self._bucketwise_flush_group(sub_group_id,
                                         use_pending_buffer=True,
                                         combined_scale=self.loss_scale,
                                         already_locked=True)

    def _reflow_retract_pending_range(self, sub_group_id, offset, numel):
        """Take a range whose gradient is about to be replaced out of the pending Ready work.

        Returns the range clipped to the partition and whether it was still pending. A range that was flushed
        already may have been committed from the old gradient; the caller rolls that back.
        """
        clipped_range = self._bucketwise_clip_range_to_valid_partition(sub_group_id, offset, numel)
        pending_ranges = self._bucketwise_pending_ranges_by_group[sub_group_id]
        if clipped_range not in pending_ranges:
            return clipped_range, False
        pending_ranges.remove(clipped_range)
        self._bucketwise_pending_elems_by_group[sub_group_id] -= clipped_range[1]
        self._bucketwise_pending_range_events_by_group.get(sub_group_id, {}).pop(clipped_range[0], None)
        return clipped_range, True

    def _bucketwise_get_valid_partition_element_count(self, sub_group_id: int) -> int:
        """Return the flat-buffer bound, including padding between parameters."""
        # Per-parameter padding is interspersed in the flat subgroup, so subtracting
        # its sum as if it were all at the end drops real elements near the end.
        return int(self.fp16_partitioned_groups_flat_numel[sub_group_id])

    def _bucketwise_clip_range_to_valid_partition(self, sub_group_id: int, dest_offset: int, num_elements: int):
        """Clamp a range to the valid partition; return None if it is entirely padding."""
        valid_partition_element_count = self._bucketwise_get_valid_partition_element_count(sub_group_id)
        return reflow_utils.clip_range_to_valid_partition(valid_partition_element_count, dest_offset, num_elements)

    def _can_batch_ready(self, item):
        if item["stage_copy"] or self.swap_optimizer or not self.offload_optimizer_pin_memory:
            return False
        dst = self.fp16_partitioned_groups_flat[item["sub_group_id"]]
        if dst is None or dst.device.type != "cuda" or self._bucketwise_h2d_stream is None:
            return False
        chunk_elems = (self._reflow_config.h2d_chunk_size_mib << 20) // dst.element_size()
        return any(size >= chunk_elems for _, size in item["ranges"])

    def _bucketwise_chunk_update_worker(self, work_item, defer=False):
        """Generate low-precision weights for these ranges. Persist owns the master and moment updates.

        With ``defer`` the enqueue thread builds a job whose OpenMP team waits for each gradient copy.
        The batch that runs it is ordered behind the Persist that owns its slot."""
        cancel_version = work_item["cancel_version"]
        direct_cpu_output = False
        try:
            sub_group_id = work_item["sub_group_id"]
            ranges = work_item["ranges"]
            range_events = work_item.get("range_events") if defer else None
            grad_buffer_index = work_item["grad_buffer_index"]
            combined_scale = work_item["combined_scale"]
            last_copy_event = work_item["last_copy_event"]
            target_step = work_item["target_step"]
            fused_from = work_item["fused_from"]
            committed = work_item["committed"]
            commits_state = work_item["commits_state"]

            if cancel_version != self._bucketwise_cancel_version:
                return None

            if not defer:
                # Wait for the GPU->CPU grad copy (only the last event, the stream is sequential).
                if last_copy_event is not None:
                    last_copy_event.synchronize()

                if cancel_version != self._bucketwise_cancel_version:
                    return None

                # Boundary ranges are enqueued after their accumulation completes; step() drains the rest before
                # reruns. With multiple workers only, the previous subgroup update may still be running.
                if not self._bucketwise_single_worker:
                    self._wait_for_pending_state_updates(sub_group_id=sub_group_id)

            fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
            # grad_buffer_index holds the grads (slot 0 in single-buffer mode).
            half_grad_buffer = self._cpu_grad_double_buffers[sub_group_id][grad_buffer_index]
            fp16_flat = self.fp16_partitioned_groups_flat[sub_group_id]
            # Keep staged previews private until step() publishes them. NVMe can still need
            # the opposite slot as its swap source. Resident CPU params already own the output.
            direct_cpu_output = (fp16_flat is not None and fp16_flat.device.type == "cpu"
                                 and not work_item["stage_copy"] and not self.swap_optimizer
                                 and not self.params_in_nvme_and_cpu)
            if self._single_grad_buffer or direct_cpu_output:
                half_params_buffer = fp16_flat
            else:
                half_params_buffer = self._cpu_grad_double_buffers[sub_group_id][1 - grad_buffer_index]

            use_lion = hasattr(self.optimizer, "ds_opt_lion")
            if not use_lion and not hasattr(self.optimizer, "ds_opt_adam"):
                raise RuntimeError("cpu_bucketwise requires a Reflow CPU optimizer (ReflowCPUAdam or ReflowCPULion)")

            state = self.optimizer.state[fp32_param]

            lr = work_item["lr"]
            beta1, beta2 = work_item["betas"]
            weight_decay = work_item["weight_decay"]

            master = fp32_param.detach().view(-1)
            grads = half_grad_buffer.view(-1)
            momentum = state['exp_avg'].view(-1)
            variance = None if use_lion else state['exp_avg_sq'].view(-1)
            output = half_params_buffer.view(-1)

            native = self.optimizer.ds_opt_lion if use_lion else self.optimizer.ds_opt_adam
            work = None
            if defer:
                chunk_elems = (self._reflow_config.h2d_chunk_size_mib << 20) // fp16_flat.element_size()
                work = native.ReadyWork(fp16_flat, self._bucketwise_h2d_stream, chunk_elems, commits_state)

            def prepare_range(offset, size, output_slice, event=None):
                if cancel_version != self._bucketwise_cancel_version:
                    return False
                # Ready kernels use the absolute target_step for every range.
                if use_lion:
                    param_slice = master.narrow(0, offset, size)
                    grad_slice = grads.narrow(0, offset, size)
                    momentum_slice = momentum.narrow(0, offset, size)
                    deferred = (work, offset, event) if defer else ()
                    native.reflow_lion_update_params_halfgrad(self.optimizer.opt_id, target_step, lr, beta1, beta2,
                                                              weight_decay, param_slice, grad_slice, momentum_slice,
                                                              output_slice, combined_scale, False, *deferred)
                else:
                    # A range can hold elements Persist commits later, elements that commit in this pass
                    # and elements committed at the preview scale that move to the final one.
                    for start, count, kind in reflow_utils.split_ready_range(offset, size, fused_from, committed):
                        slices = (master.narrow(0, start,
                                                count), grads.narrow(0, start,
                                                                     count), momentum.narrow(0, start, count),
                                  variance.narrow(0, start, count), output_slice.narrow(0, start - offset, count))
                        deferred = (work, start, event) if defer else ()
                        self._reflow_adam_ready_piece(native, work_item, kind, start, slices, deferred)
                return cancel_version == self._bucketwise_cancel_version

            if not defer and fp16_flat is not None and fp16_flat.device.type != "cpu" and not work_item["stage_copy"]:
                return self._copy_ready_ranges(fp16_flat, output, ranges, prepare=prepare_range)

            for index, (offset, size) in enumerate(ranges):
                event = range_events[index] if range_events else None
                if not prepare_range(offset, size, output.narrow(0, offset, size), event):
                    return None
            if defer:
                return work
            if fp16_flat is None or half_params_buffer is fp16_flat:
                return None
            if work_item["stage_copy"]:
                return _StagedReady(sub_group_id, ranges)
            return self._copy_ready_ranges(fp16_flat, output, ranges)
        except Exception as e:
            if direct_cpu_output:
                # A failed kernel may already have written part of the public CPU partition.
                # This work owns these disjoint ranges, and Persist has not committed this step.
                source = fp32_param.detach().view(-1)
                destination = fp16_flat.detach().view(-1)
                for offset, size in ranges:
                    destination.narrow(0, offset, size).copy_(source.narrow(0, offset, size))
            # A cooperative cancel (version bump) can race the kernel and surface as a transient
            # error; if this work item has been cancelled, treat it as a clean no-op like the
            # explicit cancel returns above. Otherwise this is a real kernel/OOM failure: record it
            # so step() can abort deterministically on all ranks instead of silently advancing.
            if cancel_version != self._bucketwise_cancel_version:
                return None
            self._record_bucketwise_worker_error(e)
            logger.warning(f"Reflow bucketwise worker error (rank {dist.get_rank()}): {e}")
            return None

    def _copy_ready_ranges(self, fp16_flat, output, ranges, prepare=None):
        accelerator = get_accelerator()
        stream = self._bucketwise_h2d_stream
        if stream is None:
            stream = accelerator.current_stream()
        dst, src = fp16_flat.detach().view(-1), output.detach().view(-1)
        if dst.device.type != "cpu":
            chunk_elems = (self._reflow_config.h2d_chunk_size_mib << 20) // dst.element_size()
            ranges = reflow_utils.iter_range_chunks(ranges, chunk_elems)
        submitted = False
        try:
            for offset, size in ranges:
                src_slice = src.narrow(0, offset, size)
                if prepare is not None and not prepare(offset, size, src_slice):
                    break
                with accelerator.stream(stream):
                    dst.narrow(0, offset, size).copy_(src_slice, non_blocking=True)
                submitted = True
            # A cancelled Ready can already have submitted a prefix. Its one event protects
            # that pinned slot until replay, cleanup or the following backward can reuse it.
            if submitted and not accelerator.is_synchronized_device():
                event = accelerator.Event()
                event.record(stream)
                return event
        except Exception:
            # No event will reach the caller if a kernel or copy fails after an earlier DMA.
            if stream is not None:
                stream.synchronize()
            raise

    def _publish_staged_ready(self, sub_group_id, ranges):
        self._published_ready_groups.add(sub_group_id)
        output = self._cpu_grad_double_buffers[sub_group_id][1 - self._active_grad_buffer_idx]
        event = self._copy_ready_ranges(self.fp16_partitioned_groups_flat[sub_group_id], output, ranges)
        if event is not None:
            self._bucketwise_inflight_h2d_events.append(event)

    def _bucketwise_enqueue_range(self,
                                  sub_group_id,
                                  dest_offset,
                                  num_elements,
                                  copy_event=None,
                                  stage_checkpoint=False):
        # Accumulate a scheduled grad range; flush once the shard threshold is reached.
        try:
            clipped_range = self._bucketwise_clip_range_to_valid_partition(sub_group_id, dest_offset, num_elements)
            if clipped_range is None:
                return
            dest_offset, num_elements = clipped_range

            with self._bucketwise_enqueue_lock:
                if stage_checkpoint:
                    self._pending_checkpoint_groups.add(sub_group_id)
                if copy_event is not None:
                    self._bucketwise_last_copy_event_by_group[sub_group_id] = copy_event
                    # Enqueues arrive in recording order on one sequential copy stream.
                    self._bucketwise_enqueue_seq += 1
                    self._bucketwise_pending_range_events_by_group.setdefault(
                        sub_group_id, {})[dest_offset] = (self._bucketwise_enqueue_seq, copy_event)

                self._bucketwise_pending_ranges_by_group[sub_group_id].append((dest_offset, num_elements))
                self._bucketwise_pending_elems_by_group[sub_group_id] += num_elements
                self._bucketwise_flush_if_pending(sub_group_id, self._bucketwise_element_shard_size)
        except Exception as e:
            self._record_bucketwise_worker_error(e)

    def _bucketwise_flush_group(self,
                                sub_group_id,
                                use_pending_buffer,
                                combined_scale,
                                already_locked=False,
                                rescale=False):
        """Submit all pending ranges for one subgroup with its optimizer settings at enqueue time."""
        if self._bucketwise_update_submit is None:
            return None
        ranges = self._bucketwise_pending_ranges_by_group[sub_group_id]
        if not ranges:
            return None
        merged_ranges = reflow_utils.merge_contiguous_ranges(ranges)
        ranges.clear()
        self._bucketwise_pending_elems_by_group[sub_group_id] = 0
        range_events = self._bucketwise_pending_range_events_by_group.pop(sub_group_id, None)
        limit = self._bucketwise_get_valid_partition_element_count(sub_group_id)
        submit_ranges = reflow_utils.clip_ranges_to_valid_partition(merged_ranges, limit)
        if not submit_ranges:
            return None
        # Each merged range waits only for the latest of its own copies, not for the whole flush.
        submit_events = None
        if range_events:
            starts = [offset for offset, _ in submit_ranges]  # merged ranges are sorted and disjoint
            latest = [None] * len(submit_ranges)
            for start, entry in range_events.items():
                index = bisect_right(starts, start) - 1
                if index >= 0 and start < starts[index] + submit_ranges[index][1] and (latest[index] is None
                                                                                       or entry[0] > latest[index][0]):
                    latest[index] = entry
            submit_events = [None if entry is None else entry[1] for entry in latest]

        last_copy_event = self._bucketwise_last_copy_event_by_group.pop(sub_group_id, None)
        # A threshold flush already holds the enqueue lock. The step thread takes it here.
        lock = nullcontext() if already_locked else self._bucketwise_enqueue_lock
        with lock:
            target_step = self._ensure_bucketwise_group_step(sub_group_id)
            if target_step is None:
                return None
            group_id = self.sub_group_to_group_id[sub_group_id]
            hyperparams = self._reflow_group_hyperparams(self.optimizer.param_groups[group_id])
            if self._reflow_window_hyperparams.setdefault(group_id, hyperparams) != hyperparams:
                self._reflow_hyperparams_changed = True
            grad_buffer_index = self._pending_grad_buffer_idx if use_pending_buffer else self._active_grad_buffer_idx
            # A checkpoint or a replay of an edited gradient can still own unpublished weights.
            stage_copy = (sub_group_id in self._pending_checkpoint_groups
                          or (not use_pending_buffer and sub_group_id in self._staged_ready_ranges))
            self._pending_checkpoint_groups.discard(sub_group_id)
            if stage_copy:
                self._staged_ready_ranges.setdefault(sub_group_id, [])
            else:
                self._published_ready_groups.add(sub_group_id)
            fused_from = (self._reflow_fused_from_clipped if rescale else self._reflow_fused_from)[sub_group_id]
            if stage_copy and use_pending_buffer:
                # A checkpoint preview may be discarded or edited before publication. Keep the optimizer
                # state intact until step(), since undoing a speculative fused update can round differently.
                fused_from = None
            work_item = {
                "stage_copy": stage_copy,
                "sub_group_id": sub_group_id,
                "ranges": submit_ranges,
                "range_events": submit_events,
                "grad_buffer_index": grad_buffer_index,
                "combined_scale": combined_scale,
                "last_copy_event": last_copy_event,
                "cancel_version": self._bucketwise_cancel_version,
                "target_step": target_step,
                **hyperparams,
                "fused_from": fused_from,
                "commit_log": None,
                "committed": (),
                "rescale_from": None,
            }
            # A larger clipped Persist share cannot undo a preview commit. Its state
            # still needs rescaling even if the entire subgroup now falls below the boundary.
            has_preview = rescale and sub_group_id in self._reflow_fused_jobs
            fuse = fused_from is not None and any(offset + size > fused_from for offset, size in submit_ranges)
            work_item["commits_state"] = has_preview or fuse
            if work_item["commits_state"]:
                self._reflow_track_fused_job(work_item, rescale)

        future = self._bucketwise_update_submit(self._bucketwise_chunk_update_worker, work_item)
        if not self._bucketwise_inflight_futures or self._bucketwise_inflight_futures[-1] is not future:
            self._bucketwise_inflight_futures.append(future)
        return future

    def _bucketwise_flush_all_pending(self, use_pending_buffer, combined_scale):
        for sub_group_id in range(len(self._bucketwise_pending_ranges_by_group)):
            self._bucketwise_flush_group(sub_group_id,
                                         use_pending_buffer=use_pending_buffer,
                                         combined_scale=combined_scale)

    def _bucketwise_cancel_inflight_updates(self):
        # An explicit zero_grad also discards previews that are already running.
        self._bucketwise_cancel_version += 1
        for f in list(getattr(self, "_bucketwise_inflight_futures", [])):
            try:
                batch = self._ready_batches.get(f)
                if batch is not None:
                    batch.discard()
                f.cancel()
            except Exception:
                pass

    def _bucketwise_commit_group_steps(self):
        target_steps = getattr(self, "_bucketwise_group_target_step", None)
        if not target_steps:
            return
        for sub_group_id, target_step in list(target_steps.items()):
            if sub_group_id >= len(self.fp32_partitioned_groups_flat):
                continue
            p = self.fp32_partitioned_groups_flat[sub_group_id]
            if p is None:
                continue
            state = self.optimizer.state[p]
            current_step = int(state.get('step', 0))
            if current_step < target_step:
                state['step'] = target_step

    def _ensure_bucketwise_group_step(self, sub_group_id):
        """Reserve one step per subgroup, including ranks with only padding and no Ready ranges."""
        target_step = self._bucketwise_group_target_step.get(sub_group_id)
        if target_step is not None:
            return target_step
        param = self.fp32_partitioned_groups_flat[sub_group_id]
        if param is None:
            return
        state = self.optimizer._ensure_param_state(param)
        target_step = int(state.get("step", 0)) + 1
        self._bucketwise_group_target_step[sub_group_id] = target_step
        return target_step

    def _bucketwise_wait_inflight_updates(self, discard_queued=False, publish_staged=False):
        # Wait for submitted bucketwise work (optimizer + H2D submit). H2D completion itself is
        # synchronized later via CUDA events.

        futures = self._bucketwise_inflight_futures
        if not futures and not (publish_staged and self._staged_ready_ranges):
            return
        if discard_queued:
            for future in futures:
                batch = self._ready_batches.get(future)
                if batch is not None:
                    batch.discard()
                future.cancel()
        self._drain_update_futures_collecting_h2d_events(futures, publish_staged=publish_staged)
        futures.clear()

    def _nvme_optimizer_step_subgroups(self, combined_scale, timer_names):
        """NVMe optimizer offload: a swappable-optimizer subgroup's state (fp32 master + the optimizer
        moments) lives on disk, so its CPU optimizer could not run during backward. Here -- after the
        cpu subgroups drained -- swap each subgroup's state in from nvme, run its full-partition
        CPU optimizer (param + state) reading the reduced grad from the active CPU half buffer, then
        swap the updated state back out. Serialized on the main thread: the partitioned optimizer swapper
        is single-threaded and not thread-safe, so subgroups are processed one at a time."""
        for sub_group_id in range(len(self.fp16_groups)):
            if not self._swappable_optimizer_subgroup(sub_group_id):
                continue
            self._optimizer_states_and_gradient_swap_in(sub_group_id, timer_names)
            full_ranges = []
            for param in self.fp16_groups[sub_group_id]:
                if not param.requires_grad:
                    continue
                pos = self.grad_position.get(self.get_param_id(param), None)
                if pos is None:
                    continue
                dest_offset, num_elems = pos[1], pos[2]
                if num_elems > 0:
                    full_ranges.append((dest_offset, num_elems))
            if full_ranges:
                self._bucketwise_pending_ranges_by_group[sub_group_id] = sorted(full_ranges, key=lambda x: x[0])
                self._bucketwise_pending_elems_by_group[sub_group_id] = sum(sz for _, sz in full_ranges)
                future = self._bucketwise_flush_group(sub_group_id,
                                                      use_pending_buffer=False,
                                                      combined_scale=combined_scale)
                if future is not None:
                    # Join the param-update worker AND collect its H2D event, so the next forward's
                    # all-gather waits for this subgroup's updated GPU param (written on the h2d
                    # stream) -- otherwise the forward races the in-flight copy and reads stale params.
                    self._drain_update_futures_collecting_h2d_events([future])
                self._ensure_bucketwise_group_step(sub_group_id)
                # Commit the step counter into optimizer.state BEFORE the state update. step_state_halfgrad
                # reads state['step'] for bias correction and assumes the param update already advanced it
                # (in CPU mode the commit precedes the async-state loop). Without committing first,
                # state['step']=0 -> bias_correction 1-beta**0 = 0 -> divide-by-zero -> NaN weights.
                self._bucketwise_commit_group_steps()
                # Optimizer-state (momentum) update; then join both the param-update worker and the
                # state worker before swapping the now-final state out to nvme.
                self._submit_state_updates([sub_group_id], combined_scale)
                self._wait_for_pending_state_updates(sub_group_id=sub_group_id)
            self._optimizer_states_and_gradient_swap_out(sub_group_id, timer_names)

    def _reflow_step_device_sub_groups(self, scaled_global_grad_norm):
        """Step the sub-groups kept on the device with torch Adam from their gradient slot on the device, as
        ZeRO-Offload does; neither Ready nor Persist touches them. The kernels queue on the compute stream, so they
        run while the pool finishes the Ready work."""
        # The factor unscale_and_clip_grads applies per sub-group, computed once.
        inverse_scale = 1. / self._combined_grad_scale(scaled_global_grad_norm)
        for sub_group_id in self._reflow_device_sub_groups:
            master = self.fp32_partitioned_groups_flat[sub_group_id]
            gradient = self._cpu_grad_double_buffers[sub_group_id][self._active_grad_buffer_idx]
            if gradient.dtype == master.dtype:
                torch.mul(gradient, inverse_scale, out=master.grad)
            else:
                master.grad.copy_(gradient)
                master.grad.mul_(inverse_scale)
            self._optimizer_step(sub_group_id)
            # The partitioned parameters are views of the flat partition; the copy needs no unflatten.
            self.fp16_partitioned_groups_flat[sub_group_id].data.copy_(master.data)

    def _bucketwise_run_full_partition_updates(self, combined_scale, param_ids=None, rescale=False):
        # An earlier H2D can still read the pinned output that the new Ready kernels will overwrite.
        if param_ids is None or self._reflow_modified_gradient_ids:
            for event in self._coalesce_bucketwise_h2d_events():
                event.synchronize()

        # NVMe optimizer sub-groups take _nvme_optimizer_step_subgroups, device sub-groups torch Adam.
        for sub_group_id in self._reflow_ready_sub_groups:
            full_ranges = []
            for param in self.fp16_groups[sub_group_id]:
                if not param.requires_grad:
                    continue
                param_id = self.get_param_id(param)
                if param_ids is not None and param_id not in param_ids:
                    continue
                pos = self.grad_position.get(param_id, None)
                if pos is None:
                    continue
                dest_offset, num_elems = pos[1], pos[2]
                if num_elems > 0:
                    full_ranges.append((dest_offset, num_elems))

            if not full_ranges:
                continue

            shard_ranges = []
            shard_elems = 0
            for off, sz in sorted(full_ranges, key=lambda x: x[0]):
                shard_ranges.append((off, sz))
                shard_elems += sz
                if shard_elems >= self._bucketwise_element_shard_size:
                    self._bucketwise_pending_ranges_by_group[sub_group_id] = shard_ranges
                    self._bucketwise_pending_elems_by_group[sub_group_id] = shard_elems
                    self._bucketwise_flush_group(sub_group_id,
                                                 use_pending_buffer=False,
                                                 combined_scale=combined_scale,
                                                 rescale=rescale)
                    shard_ranges = []
                    shard_elems = 0

            if shard_ranges:
                self._bucketwise_pending_ranges_by_group[sub_group_id] = shard_ranges
                self._bucketwise_pending_elems_by_group[sub_group_id] = shard_elems
                self._bucketwise_flush_group(sub_group_id,
                                             use_pending_buffer=False,
                                             combined_scale=combined_scale,
                                             rescale=rescale)
        if rescale:
            self._reflow_finish_rescale_pass(combined_scale)

    def backward_prologue(self):
        # Switch any pending state commit to the backward CPU mask.
        self._state_commit_overlaps_forward = False
        super().backward_prologue()

    def _state_commit_cpu_affinity_mask(self):
        if self._state_commit_overlaps_forward:
            return self._state_update_cpu_affinity_mask
        return self._state_backward_cpu_affinity_mask

    @staticmethod
    def _all_reduce_norm_entries_by_group(total_norms, process_groups):
        # Sum each entry over its process group (None: skip). Groups are visited in subgroup order, so every rank
        # issues the same collectives in the same order.
        indices_by_group = {}
        for index, process_group in enumerate(process_groups):
            if process_group is None:
                continue
            if id(process_group) not in indices_by_group:
                indices_by_group[id(process_group)] = (process_group, [])
            indices_by_group[id(process_group)][1].append(index)
        for process_group, indices in indices_by_group.values():
            if len(indices) == len(process_groups):
                dist.all_reduce(total_norms, op=dist.ReduceOp.SUM, group=process_group)
                continue
            index_tensor = torch.tensor(indices, device=total_norms.device)
            entries = total_norms.index_select(0, index_tensor)
            dist.all_reduce(entries, op=dist.ReduceOp.SUM, group=process_group)
            total_norms.index_copy_(0, index_tensor, entries)

    def _get_norm_groups(self):
        # Reduce every subgroup's sum of squares in one pair of collectives instead of one pair per subgroup like
        # the base; with Reflow's many small subgroups the per-subgroup latency dominates the norm.
        if not self.offload_optimizer:
            return super()._get_norm_groups()

        partition_groups = [self._get_sub_group_process_group(i) for i in range(len(self.fp16_groups))]
        if self.model_parallel_group is None:
            counts_every_rank = [False] * len(self.fp16_groups)
        else:
            counts_every_rank = [
                self._grad_norm_counts_every_rank(group, process_group)
                for group, process_group in zip(self.fp16_groups, partition_groups)
            ]
        device = get_accelerator().current_device_name()
        local_sq = self._local_grad_norms_squared(counts_every_rank)
        if local_sq is not None:
            # Python floats hold the FP64 sums exactly; the cast to FP32 happens once, as below.
            total_norms = torch.tensor(local_sq, dtype=torch.float64, device=device).float()
        else:
            local_sq = [
                self._local_grad_norm_squared(group, count_every_rank)
                for group, count_every_rank in zip(self.fp16_groups, counts_every_rank)
            ]
            zero = torch.zeros((), device=device)
            # Keep subgroup sums in their original precision until the existing FP32 collective boundary.
            norm_entries = []
            for value in local_sq:
                if torch.is_tensor(value):
                    norm_entries.append(value)
                elif value == 0.0:
                    norm_entries.append(zero)
                else:
                    norm_entries.append(torch.tensor(value, device=device))
            total_norms = torch.stack(norm_entries).float()
        # Match complete_grad_norm_calculation_for_cpu_offload: each subgroup sums over its own partition group,
        # then the model-parallel group, then (AutoEP expert subgroups only) the expert-parallel group. Subgroups
        # sharing a group are reduced together, so the usual single-group case stays one all-reduce.
        self._all_reduce_norm_entries_by_group(total_norms, partition_groups)
        if pg_utils.is_parallel(self.model_parallel_group):
            model_groups = [self.model_parallel_group if not count else None for count in counts_every_rank]
            self._all_reduce_norm_entries_by_group(total_norms, model_groups)
        expert_groups = [self._autoep_expert_parallel_group(group) for group in self.fp16_groups]
        expert_groups = [group if pg_utils.is_parallel(group) else None for group in expert_groups]
        self._all_reduce_norm_entries_by_group(total_norms, expert_groups)

        total_norms = total_norms.sqrt()
        mask_nan_or_inf_with_val_inplace(total_norms, device=total_norms.device)
        return list(total_norms.cpu().unbind())

    def _norm_group_param_ids(self):
        """Per subgroup, its parameters' ids and model-parallel flags. Subgroup membership is fixed after construction,
        so the per-parameter lookups of the norm accumulation are paid once instead of every step."""
        cached = self.__dict__.get("_norm_group_param_ids_cache")
        if cached is None or len(cached) != len(self.fp16_groups):
            cached = [([self.get_param_id(param)
                        for param in params], [is_model_parallel_parameter(param) for param in params])
                      for params in self.fp16_groups]
            self._norm_group_param_ids_cache = cached
        return cached

    def _local_grad_norms_squared(self, counts_every_rank):
        """Every subgroup's sum of squared parameter-gradient norms with one device launch for all parameters
        instead of two per parameter. The base ``_local_grad_norm_squared`` adds ``norm ** 2`` per parameter on
        the device; the squares are the same products, summed here in the same sequential order and dtype, so
        every sum is bit-identical to the base loop and the clipping decision does not change. Returns ``None``
        when an entry needs the base loop (a non-zero Python float or mixed dtypes)."""
        owners, norms = [], []
        norm_by_id = self.norm_for_param_grads
        on_model_parallel_rank0 = self.model_parallel_rank == 0
        dtype = None
        for index, ((param_ids, model_parallel),
                    count_every_rank) in enumerate(zip(self._norm_group_param_ids(), counts_every_rank)):
            include_all = count_every_rank or on_model_parallel_rank0
            for param_id, is_model_parallel in zip(param_ids, model_parallel):
                if not (include_all or is_model_parallel):
                    continue
                norm = norm_by_id.get(param_id)
                if norm is None:
                    continue
                if not isinstance(norm, torch.Tensor):
                    # Adding 0.0 ** 2 leaves the base sum unchanged; any other float changes its dtype path.
                    if norm == 0.0:
                        continue
                    return None
                if dtype is None:
                    dtype = norm.dtype
                elif norm.dtype != dtype:
                    return None
                owners.append(index)
                norms.append(norm if norm.ndim == 0 else norm.reshape(()))
        totals = [None] * len(self.fp16_groups)
        if norms:
            if dtype not in (torch.float64, torch.float32):
                return None
            stacked = torch.stack(norms)
            squares = (stacked * stacked).cpu().numpy()
            accumulate = squares.dtype.type
            for owner, square in zip(owners, squares):
                totals[owner] = square if totals[owner] is None else accumulate(totals[owner] + square)
        return [0.0 if total is None else float(total) for total in totals]

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #
    @instrument_w_nvtx
    def step(self, closure=None):
        """
            Not supporting closure.
        """
        # When backward needed no optimizer work, step closes the gap before it joins the pool.
        self._reflow_mark_persist_demand()
        self._wait_for_accum_gradient()
        self._wait_for_pending_state_updates()
        self._reflow_update_persist_gap()
        self._reflow_search_observe()
        self._pre_step()
        self._partition_all_parameters()
        # The backward epilogue orders the reductions. Missing gradients and NVMe subgroups
        # can read the host buffers without a Ready event, so finish their D2H writes.
        if self.copy_grad_stream is not None:
            self.copy_grad_stream.synchronize()
        enqueued_ready, ready_after_norm = self._complete_pending_gradient_window()
        # With a fixed unclipped scale, even a below-threshold tail already knows its
        # Ready transform. Publish from the captured slot while the GPU finishes the norm.
        flushed_before_norm = enqueued_ready or (self.clip_grad <= 0. and not self.dynamic_loss_scale)
        self._activate_pending_cpu_grads_if_ready(flush_pending=flushed_before_norm)
        self._overflow_check_and_loss_scale_update(update_scale=False)
        scaled_global_grad_norm = None
        if not self.overflow:
            norm_groups = self._get_norm_groups()
            scaled_global_grad_norm = combine_grad_norm_groups(norm_groups)
            if is_invalid_grad_norm(scaled_global_grad_norm):
                self.overflow = True

        if self.overflow:
            # Cleanup drops the work handles, so collect real failures before restoring weights.
            self._bucketwise_wait_inflight_updates(discard_queued=True)
            self._check_bucketwise_worker_error()
        preview_scale = self.loss_scale
        # ZeRO uses the updated scale for a successful step. Keep the scaler's counters
        # as well as its scale recoverable until the final Ready succeeds on every rank.
        scaler_state = vars(self.loss_scaler).copy() if self.dynamic_loss_scale and not self.overflow else None
        if self._loss_scale_update_and_overflow_cleanup():
            self._reflow_window_first_task_at = None
            if self._reflow_persist_ratios[False] == "gap":
                self._reflow_plan_fused_window()
            if self.swap_optimizer:
                self.optimizer_swapper.log_timers()
            return

        global_grad_norm = scaled_global_grad_norm / self.loss_scale
        combined_scale = float(self._combined_grad_scale(scaled_global_grad_norm))

        scale_changed = combined_scale != preview_scale
        changed_hyperparams = self._reflow_changed_hyperparams()
        hyperparams_changed = changed_hyperparams is not None or self._reflow_hyperparams_changed
        previews_stale = scale_changed or hyperparams_changed
        # A step whose previews went stale for either reason counts as clipped for the clipped share and search.
        self._reflow_last_step_clipped = previews_stale
        self._reflow_note_preview_outcome(previews_stale)
        if previews_stale:
            # Clipping, dynamic scale growth and a hyperparameter change between backward and step() all
            # invalidate the previews. Join started work before the final pass fences H2D and reuses its
            # pinned output. Spans committed at the preview scale move to the final scale in that pass; spans
            # committed with the old hyperparameters are rolled back first and committed again.
            self._bucketwise_wait_inflight_updates(discard_queued=True)
            if hyperparams_changed:
                self._reflow_discard_hyperparams_previews(changed_hyperparams)
            if self._reflow_fused_enabled:
                self._reflow_plan_fused_window(clipped=True)
            self._bucketwise_run_full_partition_updates(combined_scale=combined_scale, rescale=True)
        else:
            if not flushed_before_norm:
                self._bucketwise_flush_all_pending(use_pending_buffer=False, combined_scale=self.loss_scale)
            if ready_after_norm:
                if self._reflow_modified_gradient_ids:
                    self._bucketwise_wait_inflight_updates()
                self._bucketwise_run_full_partition_updates(combined_scale=combined_scale, param_ids=ready_after_norm)
        if self._reflow_device_sub_groups:
            # torch Adam steps the sub-groups kept on the device while the pool finishes the Ready work.
            self._reflow_step_device_sub_groups(scaled_global_grad_norm)

        timer_names = set()
        # Param updates already ran bucketwise during backward; here we only commit per-group
        # step counters and submit the deferred async state updates.
        self._bucketwise_wait_inflight_updates(publish_staged=True)
        try:
            self._check_bucketwise_worker_error()
        except Exception:
            if scaler_state is not None:
                vars(self.loss_scaler).update(scaler_state)
            raise
        self._global_grad_norm = global_grad_norm
        # NVMe optimizer subgroups deferred their CPU-Adam (state not resident during backward); run
        # it now with the state swapped in around it, before committing step counters / the async loop.
        if self.swap_optimizer:
            self._nvme_optimizer_step_subgroups(combined_scale, timer_names)
        # A rank with only padding in a sub-group had no Ready to reserve its step.
        for sub_group_id in self._reflow_ready_sub_groups:
            self._ensure_bucketwise_group_step(sub_group_id)
        self._bucketwise_commit_group_steps()
        # The commits submitted below overlap the next forward until its backward starts.
        self._state_commit_overlaps_forward = True
        future = self._submit_state_updates(reversed(self._reflow_ready_sub_groups), combined_scale)
        # Keep the sample tied to this asynchronous job, including an empty commit with capacity to recover.
        if self._reflow_persist_ratios[previews_stale] == "gap":
            self._reflow_last_commit = (previews_stale, future, time.perf_counter() if future is None else None)
        self._reflow_window_first_task_at = None
        if self._reflow_fused_enabled:
            self._reflow_plan_fused_window()
        if self._bucketwise_inflight_h2d_events:
            # Host completion covers every reader. In asynchronous mode the next forward's
            # compute and all-gather and the next gradient-slot reuse each need a stream edge.
            h2d_events = self._coalesce_bucketwise_h2d_events()
            if self._sync_bucketwise_h2d_before_forward:
                for event in h2d_events:
                    event.synchronize()
            else:
                compute_stream = get_accelerator().current_stream()
                for event in h2d_events:
                    compute_stream.wait_event(event)
                    self.copy_grad_stream.wait_event(event)
                self._get_param_coordinator().wait_for_external_allgather_dependencies(h2d_events)
        # NVMe param offload: the bucketwise workers leave the updated FP16/BF16 weights in the CPU
        # half buffer (an nvme subgroup has no GPU param to H2D into), so swap them out to nvme here,
        # on the main thread -- the partitioned param swapper holds single shared mutable state and is
        # not thread-safe. Confined to nvme subgroups (fp16 flat is None); cpu/gpu paths are untouched.
        for sub_group_id in range(len(self.fp16_groups)):
            if self.fp16_partitioned_groups_flat[sub_group_id] is None:
                ready_weights = self._cpu_grad_double_buffers[sub_group_id][self._pending_grad_buffer_idx]
                self._partitioned_params_swap_out(sub_group_id, source=ready_weights)

        self._post_step(timer_names)

        memory_stats = get_accelerator().memory_stats()
        alloc_retries = memory_stats.get("num_alloc_retries")
        if alloc_retries is None:
            alloc_retries = 0
        if alloc_retries > self.n_caching_allocator_flushes:
            if dist.get_rank() == 0:
                logger.warning(
                    "%d pytorch allocator cache flushes since last step. this happens "
                    "when there is high memory pressure and is detrimental to "
                    "performance. if this is happening frequently consider adjusting "
                    "settings to reduce memory consumption. If you are unable to "
                    "make the cache flushes go away consider adding "
                    "get_accelerator().empty_cache() calls in your training loop to ensure "
                    "that all ranks flush their caches at the same time",
                    alloc_retries - self.n_caching_allocator_flushes)
            self.n_caching_allocator_flushes = alloc_retries

    # ------------------------------------------------------------------ #
    # overflow
    # ------------------------------------------------------------------ #
    def _copy_pinned_master_to_device(self, dst, src):
        if src.numel() == 0:
            return super()._copy_pinned_master_to_device(dst, src)
        chunk_elems = min(src.numel(), (self._reflow_config.h2d_chunk_size_mib << 20) // src.element_size())
        for comm_dtype, bucket in self.ipg_buckets.items():
            if bucket.elements:
                continue
            staging = self._unused_ipg_buffer(bucket, src.dtype)
            if staging is None or staging.device != dst.device or staging.numel() < chunk_elems:
                continue
            # A logically empty bucket can still have a reduction or a D2H read in flight.
            stream = get_accelerator().current_stream()
            if self.reduce_and_partition_stream is not None and self.reduce_and_partition_stream != stream:
                stream.wait_stream(self.reduce_and_partition_stream)
            event = self._ipg_read_events.get(comm_dtype)
            if event is not None:
                event.wait(stream)
                del self._ipg_read_events[comm_dtype]
            break
        else:
            if src.numel() == chunk_elems:
                return super()._copy_pinned_master_to_device(dst, src)
            staging = dst.new_empty((chunk_elems, ), dtype=src.dtype)

        copies_done = get_accelerator().Event()
        try:
            for offset in range(0, src.numel(), chunk_elems):
                count = min(chunk_elems, src.numel() - offset)
                chunk = staging[:count]
                chunk.copy_(src.narrow(0, offset, count), non_blocking=True)
                dst.narrow(0, offset, count).copy_(chunk)
            copies_done.record()
        except BaseException:
            # A later chunk may fail after an earlier copy started using the borrowed storage.
            get_accelerator().current_stream().synchronize()
            raise
        copies_done.synchronize()

    def _restore_fp16_params_from_master(self, sub_group_id):
        """Undo a discarded (overflow) step: re-cast the FP32 master weights to FP16/BF16 and
        scatter them back onto the GPU params, overwriting any FP16 preview the bucketwise workers
        wrote during backward (the FP32 master itself is the unchanged pre-step weight)."""
        if sub_group_id >= len(self.fp16_partitioned_groups_flat):
            return
        fp16_flat = self.fp16_partitioned_groups_flat[sub_group_id]
        fp32_flat = self.fp32_partitioned_groups_flat[sub_group_id]
        if fp32_flat is None:
            return
        if fp16_flat is None:
            # nvme subgroup: no GPU fp16 flat to restore -- re-swap the unchanged FP32 master so the
            # on-disk weights stay the pre-step values after a discarded (overflow) step.
            self._partitioned_params_swap_out(sub_group_id)
            return
        if self._swappable_optimizer_subgroup(sub_group_id):
            # nvme optimizer subgroup: its CPU-Adam is deferred to step() (skipped entirely on
            # overflow), so the GPU param was never updated during backward and already holds the
            # pre-step weight. The FP32 master lives on nvme (swapped out), so there is nothing to
            # copy from here -- the discarded step leaves both the param and the state untouched.
            return
        self._reassign_or_swap_out_partitioned_parameters(sub_group_id)

    # ------------------------------------------------------------------ #
    # gradient access
    # ------------------------------------------------------------------ #

    def get_fp32_grad_for_param(self, param) -> Tensor:
        raise NotImplementedError(_REFLOW_FLAT_GRAD_MSG.format(api="get_fp32_grad_for_param"))

    def set_fp32_grad_for_param(self, value, param):
        raise NotImplementedError(_REFLOW_FLAT_GRAD_MSG.format(api="set_fp32_grad_for_param"))

    def _pending_gradient_partition(self, param_id):
        subgroup, offset, length = self.grad_position[param_id]
        return self._get_cpu_grad_buffer(subgroup, pending=True).narrow(0, offset, length)

    def get_local_fp32_grad_for_param(self, param) -> Tensor:
        if not param.requires_grad:
            return None
        param_id = self.get_param_id(param)
        numel = param.partition_numel()
        device = get_accelerator().current_device_name()
        has_partition = numel * self._get_param_partition_rank(param) < param.ds_numel
        if param_id not in self._reflow_window_grad_ids or not has_partition:
            return torch.zeros(numel, dtype=torch.float32, device=device)
        self._wait_for_accum_gradient(param_id)
        if self._bucketwise_worker_error is not None:
            raise self._bucketwise_worker_error
        self.copy_grad_stream.synchronize()
        return self._pending_gradient_partition(param_id).to(device=device, dtype=torch.float32)

    def set_local_grad_for_param(self, value, param):
        if not param.requires_grad:
            return
        param_id = self.get_param_id(param)
        numel = param.partition_numel()
        assert value.numel() == numel, f"Number of elements do not match: {value.numel()} != {numel}"
        if numel * self._get_param_partition_rank(param) >= param.ds_numel:
            return

        self._wait_for_gradient_edits([param_id])
        if self._bucketwise_worker_error is not None:
            raise self._bucketwise_worker_error
        gradient = self._pending_gradient_partition(param_id)
        rounded = value.detach().reshape(-1).to(dtype=gradient.dtype)
        self._write_gradient_partition(param_id, gradient, rounded)
        self._refresh_edited_gradient_overflow()

    def _wait_for_gradient_edits(self, param_ids):
        # Join readers once per API call. In FP16 the overflow rescan also reads unedited partitions.
        if self.dtype == torch.float16:
            self._wait_for_accum_gradient()
        else:
            for param_id in param_ids:
                self._wait_for_accum_gradient(param_id)
        self._bucketwise_drain_enq_executor()
        self._bucketwise_wait_inflight_updates()
        self.copy_grad_stream.synchronize()
        if self._single_grad_buffer:
            for param_id in param_ids:
                group, offset, count = self.grad_position[param_id]
                if self._persist_grad_dependency(group, offset, count) is not None:
                    self._reflow_mark_persist_demand()
                    self._wait_for_pending_state_updates(sub_group_id=group)

    def _write_gradient_partition(self, param_id, gradient, rounded):
        # Compute the norm from the rounded values that Ready and Persist will actually read.
        rounded_device = rounded.to(get_accelerator().current_device_name())
        norm = self._param_partition_norm2(self.param_dict[param_id], rounded_device)
        # The caller joined the readers of this range. If it is still pending, step() would flush it and
        # then run it again for the edit, which a fused Ready must not do twice; if it was flushed, a
        # fused Ready may have committed it from the gradient about to be replaced.
        sub_group_id, offset, numel = self.grad_position[param_id]
        clipped_range, pending = self._reflow_retract_pending_range(sub_group_id, offset, numel)
        if not pending and clipped_range is not None:
            self._reflow_rollback_committed(sub_group_id, *clipped_range)
        gradient[:rounded.numel()].copy_(rounded)
        if rounded.numel() < gradient.numel():
            gradient[rounded.numel():].zero_()
        self._reflow_window_grad_ids.add(param_id)
        self._pending_grad_ready = True
        self._reflow_modified_gradient_ids.add(param_id)
        self.norm_for_param_grads[param_id] = norm

    def _refresh_edited_gradient_overflow(self):
        if self.dtype != torch.float16:
            return
        # A replacement can remove an earlier overflow. Check only gradients in this window.
        invalid = any(
            has_inf_or_nan(self._pending_gradient_partition(param_id)) for param_id in self._reflow_window_grad_ids)
        # partition_grads and has_overflow both access this flag on the reduction stream.
        with get_accelerator().stream(self.reduce_and_partition_stream):
            self.inf_or_nan_tracker.fill_(invalid)

    def _full_gradient_edit_error(self, error, group):
        if dist.get_world_size(group=group) > 1:
            flag = get_accelerator().ByteTensor([int(error is not None)])
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
            if flag.item() and error is None:
                return RuntimeError("Reflow full gradient update failed on another rank")
        return error

    def _update_full_gradient_partition(self, param, group, update_func):
        param_id = self.get_param_id(param)
        gradient = self._pending_gradient_partition(param_id)
        numel = gradient.numel()
        ranks = dist.get_world_size(group=group)
        start = self._get_param_partition_rank(param) * numel
        # Gather the stored halves directly into rank order. Only the callback needs an FP32 tensor.
        gathered = torch.empty(ranks * numel, dtype=gradient.dtype, device=param.device)
        partition = gathered.narrow(0, start, numel)
        if param_id in self._reflow_window_grad_ids:
            partition.copy_(gradient, non_blocking=True)
        else:
            partition.zero_()
        if ranks > 1:
            dist.all_gather_into_tensor(gathered, partition, group=group)
        full_grad = gathered[:param.ds_numel].view(param.ds_shape).float()
        del gathered, partition

        error = None
        try:
            value = update_func(full_grad, param)
            if value.numel() != param.ds_numel:
                raise ValueError(f"Expected {param.ds_numel} gradient elements, got {value.numel()}")
            # A callback can return a non-contiguous tensor. Select only the real elements on this rank.
            shard = value.detach().reshape(-1)[start:start + numel].to(dtype=gradient.dtype)
        except Exception as exc:
            error = exc
        # A rank-local callback failure must leave this parameter intact on every owner. Vote before
        # writing its shards, so a caller can fix the callback and retry without repeating backward.
        error = self._full_gradient_edit_error(error, group)
        if error is None and start < param.ds_numel:
            self._write_gradient_partition(param_id, gradient, shard)
        elif error is not None and ranks == 1 and not get_accelerator().is_synchronized_device():
            # With no distributed vote or write-back, the H2D may still own the pinned input.
            get_accelerator().current_stream().synchronize()
        return error

    def update_fp32_grad_for_param_vectorized(self, update_func, param_list):
        params = [p for p in param_list if p.requires_grad]
        if not params:
            return
        self._wait_for_gradient_edits([self.get_param_id(p) for p in params])
        # A caller may own expert parameters in a different group. Finish each group's collectives
        # even if another group failed, and never require ranks outside the parameter's group.
        group_errors = {}
        for param in params:
            group = self._get_param_partition_group(param)
            if group not in group_errors:
                group_errors[group] = self._full_gradient_edit_error(self._bucketwise_worker_error, group)
            if group_errors[group] is None:
                group_errors[group] = self._update_full_gradient_partition(param, group, update_func)
        self._refresh_edited_gradient_overflow()
        for error in group_errors.values():
            if error is not None:
                raise error

    def get_fp32_grad_partitions(self):
        raise NotImplementedError(_REFLOW_FLAT_GRAD_MSG.format(api="get_fp32_grad_partitions"))

    def offload_states(self,
                       include: Container[OffloadStateTypeEnum] = None,
                       device: OffloadDeviceEnum = OffloadDeviceEnum.cpu,
                       pin_memory: bool = True,
                       non_blocking: bool = False):
        raise NotImplementedError(_REFLOW_FLAT_GRAD_MSG.format(api="offload_states"))

    def finalize_gradient_accumulation_boundary(self):
        # Unmanaged gradient accumulation marks the boundary only after backward, but Reflow submits its CPU
        # optimizer work during backward when it sees the boundary, so the update would silently never run.
        raise NotImplementedError("Reflow requires managed gradient accumulation; set "
                                  "'managed_gradient_accumulation' to true or disable reflow.")

    # ------------------------------------------------------------------ #
    # checkpoint and hp-param access
    # ------------------------------------------------------------------ #
    # step() returns while background workers still commit the FP32 master and optimizer state, so
    # checkpoints and the safe_get/set_* APIs wait for that commit; the training loop does not.

    def checkpoint_event_prologue(self):
        self._wait_for_pending_state_updates()
        local_error = self._bucketwise_worker_error
        if dist.get_world_size() > 1:
            # Checkpoints involve every rank, including ranks outside this optimizer's DP group.
            # Reuse the training error flag, but coordinate once globally before any checkpoint file is written.
            error_flag = self._bucketwise_error_flag
            if error_flag is None:
                error_flag = get_accelerator().ByteTensor([0])
                self._bucketwise_error_flag = error_flag
            error_flag.fill_(1 if local_error is not None else 0)
            dist.all_reduce(error_flag, op=dist.ReduceOp.MAX)
            if error_flag[0].item() != 0 and local_error is None:
                raise RuntimeError("Reflow asynchronous optimizer update failed on another rank; aborting checkpoint")
        if local_error is not None:
            raise local_error
        super().checkpoint_event_prologue()

    def state_dict(self):
        self._wait_for_pending_state_updates()
        if self._bucketwise_worker_error is not None:
            raise self._bucketwise_worker_error
        return super().state_dict()

    def load_state_dict(self,
                        state_dict_list,
                        load_optimizer_states=True,
                        load_from_fp32_weights=False,
                        checkpoint_folder=None,
                        load_serial=None,
                        param_shapes=None):
        # A commit that lands after the load would overwrite the loaded state.
        self._wait_for_pending_state_updates()
        return super().load_state_dict(state_dict_list,
                                       load_optimizer_states=load_optimizer_states,
                                       load_from_fp32_weights=load_from_fp32_weights,
                                       checkpoint_folder=checkpoint_folder,
                                       load_serial=load_serial,
                                       param_shapes=param_shapes)

    def get_lean_optimizer_state(self):
        self._wait_for_pending_state_updates()
        if self._bucketwise_worker_error is not None:
            raise self._bucketwise_worker_error
        return super().get_lean_optimizer_state()

    def get_full_hp_param(self, param, optim_state_key=None) -> Tensor:
        if not param.requires_grad:
            return None
        # The inherited full-parameter getter is collective; report a failure on all
        # participating ranks before any one of them exits the following all-gather.
        self._wait_for_pending_state_updates()
        local_error = self._bucketwise_worker_error
        process_group = self._get_param_partition_group(param)
        if dist.get_world_size(group=process_group) > 1:
            error_flag = get_accelerator().ByteTensor([1 if local_error is not None else 0])
            dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=process_group)
            if error_flag[0].item() and local_error is None:
                raise RuntimeError(
                    "Reflow asynchronous optimizer update failed on another rank; aborting state access")
        if local_error is not None:
            raise local_error
        return super().get_full_hp_param(param, optim_state_key=optim_state_key)

    def _get_fp32_opt_state_partition(self, param, release_swap_buffers, optim_state_key=None):
        # Every get/set hp-param API goes through here.
        self._wait_for_pending_state_updates()
        if self._bucketwise_worker_error is not None:
            raise self._bucketwise_worker_error
        return super()._get_fp32_opt_state_partition(param, release_swap_buffers, optim_state_key=optim_state_key)
