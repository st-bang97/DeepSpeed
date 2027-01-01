# Reflow — asynchronous CPU-offload optimizer for ZeRO-3

Reflow is an asynchronous CPU-offload optimizer for ZeRO Stage 3, driven by `ReflowCPUAdam` (and
`ReflowCPULion`). Like ZeRO-Offload it keeps the optimizer state (Adam's `exp_avg`/`exp_avg_sq`, or
Lion's single `exp_avg`) and the FP32 master weights on the CPU, but instead of running the CPU
optimizer as a separate serial phase *after* backward, it hides almost all of that cost *inside* the
backward pass. The result is ZeRO-3 CPU offloading where the CPU optimizer is largely overlapped with
GPU compute and the inter-GPU gradient reduction.

For the design and evaluation, see the [ASPLOS 2027 paper](https://dl.acm.org/doi/10.1145/3845814.3850051).

**Optimizer support:** Adam/AdamW (`ReflowCPUAdam`) and Lion (`ReflowCPULion`). Lion keeps a single
momentum tensor (`exp_avg`) — no second moment, no `eps`, no bias correction — so its offloaded state
is half of Adam's; everything else in the pipeline below is identical. Any other optimizer, set in the
config or passed by the client (Adagrad, Lamb, OneBit, ...), is rejected at `deepspeed.initialize`. A
config `torch_adam: true` or a client PyTorch `Adam`/`AdamW` is remapped to `ReflowCPUAdam`, so it trains
with DeepSpeed's CPU Adam arithmetic rather than PyTorch's.

**Precision support:** FP16, BF16 or FP32 model parameters and gradients (one dtype for the whole model;
`torch_autocast` runs on FP32 parameters) with FP32 master weights and optimizer states, or with the weights
as their own low-precision master (`bf16_master_weights_and_grads`, `fp16_master_weights_and_grads`) and
moments in FP32 or, with `bf16_optimizer_states` / `fp32_optimizer_states=False`, in the master dtype. The
kernels read the gradients, the master and the moments in their own dtypes, compute in FP32 and round on
the store, as ZeRO-Offload's CPU optimizer does. A low-precision master keeps every element on Persist (no
fused commit, since rolling one back would carry the master's rounding), and a clipped step of such a run
agrees with ZeRO-Offload within that rounding rather than bit for bit: ZeRO-Offload clips the gradient in
place in the master dtype, Reflow applies the clip factor in FP32 inside the kernel. AMSGrad is rejected at
initialization. Use `engine.step()` after
`deepspeed.initialize()`; direct `ReflowCPUAdam.step()` and `ReflowCPULion.step()` calls are rejected.

This directory is the implementation. A fine-tuning example is planned for
[DeepSpeedExamples](https://github.com/deepspeedai/DeepSpeedExamples); until it lands, the tutorial
(`docs/_tutorials/reflow.md`) shows the configuration a training script needs.

**Maintainer:** [@st-bang97](https://github.com/st-bang97) — please tag me on issues or questions about Reflow.

---

## What Reflow adds to ZeRO-3 (the `reflow` block)

A `reflow` block in `zero_optimization` turns on three cooperating behaviors:

1. **`cpu_bucketwise` — per-bucket optimizer during backward.**
   As each gradient bucket becomes ready during backward, the CPU-Adam update for that bucket is
   submitted to a background worker immediately, rather than waiting for the whole backward to
   finish. The CPU optimizer therefore overlaps the remaining backward compute and the inter-GPU
   reduce-scatter.

2. **`cpu_conversion` — half-precision gradient transfer.**
   Gradients are copied to the CPU in their native BF16 precision and promoted to FP32 *inside*
   the AVX CPU-Adam kernel. This halves the GPU→CPU traffic with no extra host-side cast, and removes
   the CPU-side FP32 gradient buffer entirely — only the half-precision BF16 gradient is kept
   on the CPU — so CPU memory usage drops.

3. **`async_state` — asynchronous state update.**
   The foreground step only generates the new BF16 parameters (produced just in time for the
   next step); updating the FP32 master parameters and the optimizer state (Adam's
   `exp_avg`/`exp_avg_sq`, or Lion's `exp_avg`) is split off to a background CPU worker. That state
   update runs after the gradient-clipping and non-finite gradient checks, so it can overlap the *next*
   iteration's forward.

A **core binding** underlies all three: a rank's optimizer workers are pinned to that rank's CPUs.
With `deepspeed --bind_cores_to_rank` (or `bind_to_gpu_numa_node`) those are the cores local to the
GPU's NUMA node, for higher CPU↔GPU bandwidth; ranks the launcher leaves unpinned divide the whole
host among themselves, so no core idles when the GPUs sit on one node.

---

## Per-iteration pipeline

```
backward:   reduce bucket ──► D2H grad copy (half precision, copy_grad_stream)
                              └► submit per-bucket CPU-Adam to a worker
                                   ├► worker: FP32-promote + generate updated BF16 params
                                   └► worker: H2D copy updated BF16 weights (bucketwise_h2d_stream)
step():     drain bucket workers ─► non-finite gradient check ─► grad-norm / gradient clipping
                              └► submit the deferred FP32-master + exp_avg/exp_avg_sq update to the
                                 async-state worker (the param generation already ran during
                                 backward, so this is a thin tail)
next fwd:   the async-state worker runs concurrently with the forward; the param all-gather reads the
            already-updated GPU weights (with overlap_comm it waits on the bucketwise H2D writes,
            wait_for_external_allgather_dependencies)
```

Streams: `copy_grad_stream` (D2H grads), `_bucketwise_h2d_stream` (H2D updated weights, least
priority so it never preempts compute), and the standard ZeRO-3 `reduce_and_partition_stream` /
`__allgather_stream`. Ready, gradient accumulation and Persist use the same CPU worker pool.
A separate enqueue thread merges ranges and prepares Ready jobs. The optimizer worker runs Persist
and Ready in submission order using OpenMP. Independent Ready jobs queued together share one
parallel region. The first writer to reach a range waits for its gradient copy on behalf of the
team. The last writer to finish a chunk submits its H2D copy while other writers can start the next
chunk. Ready uses the optimizer worker's CPU mask after Persist restores it, even when the enqueue
thread that prepared the job has a smaller CPU mask.

With `persist_ratio` below `1.0`, the Ready pass of the highest subgroups also stores the FP32 master
and the moments (a fused commit: 28 bytes per element in one pass instead of 16 for Ready plus 26 for
Persist), and Persist covers only the remaining elements; sub-groups kept on the device
(`offload_optimizer.ratio` below `1.0`) have no CPU state and count for neither pass, so the shares and
the `"gap"` budget divide the CPU elements. Persist keeps the lowest offsets of the
lowest subgroups, whose gradients arrive last and whose Ready therefore has the least backward left
to hide behind; the boundary sits on a multiple of 128 elements so that neither side ends in a
scalar SIMD tail inside the partition and the split rounds exactly like one pass. A fused Ready logs the element spans it committed, in blocks of 65536 elements whose
gradients are all finite; a block with a non-finite gradient only generates the low-precision weights
and is left to the overflow handling. A clipped or rescaled step moves the committed spans to the
final scale in one pass that undoes and redoes the Adam update from the stored gradient. An
overflow, a mid-window `zero_grad()`, a reentrant gradient or a gradient edit rolls the committed
spans back before the gradient is replaced. Both differ from a fresh update by floating-point
rounding; the second moment of a first step (no earlier moment to dominate) carries the largest
relative error, about 3e-8 times the square of the scale ratio; with low-precision optimizer state the
inversion inherits that state's rounding instead.

`"gap"` leaves all updates to Persist until it has a measurement. It estimates how many elements fit
between the commit's start and the first optimizer task submission, using the latest full-team
throughput. If backward submits no work, the window ends at entry to `step()`, before waiting
for Persist. The budget falls immediately when capacity drops. A missed deadline leaves 5% of
the measured capacity unused. When capacity grows, the budget moves halfway toward it at each
observation. A plan affects the next backward, so a commit already scheduled can still run late.
Adaptive core allocation also limits its slack to the time before that first submission.
`"search"` measures instead of estimating: it runs the shares 1.0, 0.5, 0.25 and 0.0 for two steps each,
keeps the fastest iteration time for 100 steps and then re-measures that share's neighbours, so a
machine where Persist slows the launch-bound main thread settles on a smaller share by itself. When
`persist_ratio_clipped` is also `"search"` (or unset), the clipped share is searched separately on
clipped steps only, while the backward share is being kept, so the two never move at once.
`persist_ratio_clipped` gives the final pass of a clipped or rescaled step its own share: that pass
reruns every range inside `step()` with no backward left to overlap, so the uncommitted elements above
its boundary commit there instead of waiting for Persist.

When both shares use `"gap"`, each keeps a separate budget. A pass with no measurements
uses the other pass's estimate until it has its own. A commit is charged to the step
that submitted it. The first optimizer submission closes either window, even if clipping
later discards the preview. When backward submits no work, as can happen with adaptive
preview, entry to `step()` closes the window. The clipped plan can use the observation
immediately because its final pass has not started yet. A running commit must finish
before Ready can read its state, so a sudden change in timing can still delay Ready.

### Future work on consecutive clipping

Evaluate whether Persist can use a longer window during a streak of clipped steps, when
backward previews often end up discarded. Compare the current first-submission deadline
with entry to `step()` and measure both iteration time and the delay to the first useful
Ready when clipping stops. Check the master weights and moments against ZeRO-Offload
across both transitions. The current budget keeps the same deadline regardless of streak length.

---

## Components

| File | Responsibility |
|---|---|
| `reflow_stage3.py` | `ReflowOptimizer_Stage3` (ZeRO-3 subclass): the bucketwise pipeline, the grad-copy / H2D streams, the split `step()`, the worker pools, and the affinity wiring. |
| `reflow_cpu_adam.py` | `ReflowCPUAdam` (extends `DeepSpeedCPUAdam`): the half-grad / state-only / per-range Adam variants. Registers its native optimizer in a **separate** Reflow C++ registry with its own `opt_id` space, isolating it from any plain `DeepSpeedCPUAdam` in the process. |
| `reflow_cpu_lion.py` | `ReflowCPULion` (extends `DeepSpeedCPULion`): the same half-grad / state-only / per-range variants for Lion's single-momentum update. Its own Reflow C++ registry in the `reflow_cpu_lion` extension. |
| `reflow_utils.py` | `plan_cpu_core_layout()` — affinity planning: the launcher's affinity, else the rank's share of the host node by node, or (`bind_to_gpu_numa_node`) its GPU's NUMA node read from the PCIe topology — plus contiguous-range helpers for the bucketwise pipeline. Pure helpers, no optimizer state. |
| `csrc/adam/reflow_cpu_adam_impl.cpp`, `csrc/includes/reflow_cpu_adam.h` | The AVX CPU-Adam kernels and the `reflow_*` C++ entry points (half-grad param generation, half-grad state commit, and half-precision gradient accumulation). |
| `csrc/lion/reflow_cpu_lion_impl.cpp`, `csrc/includes/reflow_cpu_lion.h` | The matching AVX CPU-Lion kernels and `reflow_lion_*` C++ entry points (single-momentum, sign-based update). |
| `csrc/includes/reflow_cpu_affinity.h` | Applies each worker CPU mask to its retained OpenMP helper threads when the worker moves or the state commit widens for backward. |
| `csrc/includes/reflow_simd.h` | Reflow-only SIMD conversions and streaming stores, layered on the shared `simd.h`. |
| `csrc/adam/reflow_cpu_adam_bindings.cpp`, `csrc/lion/reflow_cpu_lion_bindings.cpp` | Reflow Python bindings and GIL-released worker wrappers, built as independent ReFlow CPU optimizer modules. |

ReFlow builds its CPU Adam and Lion kernels independently from the standard CPU optimizer extensions.
The ReFlow builders require an x86 CPU with AVX2 or AVX-512 and currently support CPU and CUDA
accelerator configurations. They build on first use by default; set `DS_BUILD_REFLOW_CPU_ADAM=1`
or `DS_BUILD_REFLOW_CPU_LION=1` to pre-build the corresponding extension.

A client that passes a plain `DeepSpeedCPUAdam` / `DeepSpeedCPULion` is auto-remapped to
`ReflowCPUAdam` / `ReflowCPULion` when the `reflow` block is set (see
`engine._maybe_remap_to_reflow_cpu_optimizer`). PyTorch `Adam` and `AdamW` are also remapped, preserving each group's `maximize` option.
`ReflowCPUAdam` also accepts `maximize=True` directly or per parameter group. Both parameter generation
and the deferred state commit negate the objective gradient before Adam weight decay; AdamW
weight decay keeps its usual direction. The sign is combined with gradient unscaling inside the CPU
kernel, without an extra gradient buffer or pass.
Pass client LR schedulers as factories or configure them in DeepSpeed; a scheduler already bound
to the original optimizer cannot follow the remapping and is rejected.

---

## Configuration

```jsonc
"zero_optimization": {
    "stage": 3,
    "overlap_comm": true,            // recommended: overlaps the grad reduce with backward
    "reduce_bucket_size": 5e8,
    "sub_group_size": 1e9,
    "offload_optimizer": {
        "device": "cpu",
        "pin_memory": true
    },
    // The block enables Reflow; {} runs with the defaults. Its options are NUMA / affinity tuning
    // (recommended for best throughput):
    "reflow": {
        "enable_cpu_affinity": true,        // restrict the main process to the rank's cores; workers are always pinned
        "main_thread_cores": 2,             // cores reserved for the forward/backward (main) thread
        "bucketwise_cores_per_worker": null, // one optimizer worker for this rank's remaining CPUs
        "state_update_cores": 2             // optional forward limit for the background state commit
                                            //   (default: "adaptive", paced to the optimizer pool's idle time)
        // "num_threads": <int>             // CPU-Adam threads (default: all available cores)
    }
    // optional: also offload PARAMETERS to CPU (orthogonal to Reflow; frees the per-rank param
    // shard of training memory). See "Parameter offload" below.
    // "offload_param": { "device": "cpu", "pin_memory": true }
}
```

Reflow keeps the optimizer state in CPU RAM (`offload_optimizer.device: "cpu"`). With partial optimizer
offload (`offload_optimizer.ratio < 1.0`) the lowest sub-groups stay on the device as in ZeRO-Offload:
their gradients accumulate in a slot on the device and torch Adam steps them inside `step()` (Adam/AdamW
with bias correction and `cpu` offload only, as there), while Ready and Persist cover the CPU sub-groups
and `persist_ratio` counts their elements only. If `data_types.grad_accum_dtype` is set,
it must match the model dtype. It is mutually
exclusive with `super_offload` and `zenflow` (the config validator raises a clear error otherwise;
see `config.reflow_compat_check`), and with DeepCompile, whose ZeRO-3 backward reduces gradients
without `partition_grads`, where Reflow launches its workers (rejected in `DeepSpeedConfig`). The
Muon optimizer is rejected too, from the config or as a client `MuonWithAuxAdam`: Reflow's CPU step
runs Adam/Lion kernels on every subgroup and would drop Muon's orthogonalized update. Muon support
needs to be implemented in the future. The
Reflow kernels need a CPU Adam/Lion build with AVX2 or AVX-512; other builds raise an error when the
optimizer is created. To fall back to plain ZeRO-Offload, drop the `reflow` block.

Hyperparameters are read when a gradient arrives. Ready computes a range's low-precision weights with the
`lr`, `betas`, `eps` and `weight_decay` its parameter group holds during backward; Persist commits the
master and moments with the values the group holds inside `step()`. A change between backward and `step()`
would leave that step's weights on the old values and its master on the new ones, so `step()` compares the
two: when they differ it rolls back what the fused commits wrote, computes every range again with the new
values (that step has no backward left to overlap) and warns once. The result matches ZeRO-Offload, bit for
bit without fused commits and within rounding with them. DeepSpeed's engine steps the LR scheduler after
`optimizer.step()`, so schedulers driven by the engine, HF Trainer or Megatron never pay for this; a schedule
applied before backward keeps the overlap. `offload_states()` and the full-gradient accessors
(`safe_get_full_grad`, `safe_set_full_grad`) raise `NotImplementedError` under Reflow; the local gradient
APIs and `safe_update_full_grad_vectorized` work. Checked against ZeRO-Offload with the same seeds on two
GPUs (six steps; bit-identical losses, parameters and optimizer state): the default configuration,
`zero_hpz_partition_size: 2`, `gradient_accumulation_steps: 2`, `engine.compile()`, `torch_adam: true`
(identical to DeepSpeed CPU Adam, not to PyTorch Adam), and `zero_quantized_weights`; partial optimizer
offload at the ratios 0.5, 0.25 and 0.0 (with clipping, gradient accumulation, fused commits, FP16, FP32,
a BF16 master, two parameter groups and a checkpoint resume) by the unit tests on one and two GPUs. Not
verified: NVMe offload (the test host lost its NVMe), non-CUDA accelerators (always on the OpenMP path),
the hybrid engine, and per-parameter partition groups.

Per-parameter ZeRO-3 partition groups (e.g. AutoEP expert parallelism) run, and the grad-norm
reduction follows each subgroup's partition and expert-parallel groups like the base optimizer, but
this combination is not validated and may produce wrong results; Reflow logs a warning when it sees
such parameters.

Pick the core split for your CPU: with `C` cores visible per rank, reserve a few for the main thread
and leave the rest to the one worker team (e.g. on a 9-core-per-rank box, `main_thread_cores: 2`;
`bucketwise_cores_per_worker` stays `null`). Launch with `deepspeed --bind_cores_to_rank` to pin each rank to
the cores physically attached to its GPU; Reflow keeps a launcher's affinity. Ranks left unpinned
divide the whole host among themselves, node by node and in the order of their GPUs' NUMA nodes; set
`bind_to_gpu_numa_node: true` to keep an unpinned rank on its GPU's node instead.

One worker team is the default and the fastest configuration measured. The optimizer pool
thread participates in the OpenMP team that splits each DMA chunk across the worker CPUs.
One thread takes the next job from the batch while the others finish their portions. Splitting the CPUs into
several teams (`bucketwise_cores_per_worker`) puts a Python task per team on the pool threads, and each
task contends for the GIL with the launch-bound autograd thread: on a 2-GPU host with 20 cores,
three or six teams were 10-12% slower than one team on OPT-350m, and cutting each flush into one task
per team made them slower still (5-18%). Keep the default unless a measurement on your hardware says
otherwise; `state_update_cores: "adaptive"` also needs the single team.

By default, counts refer to logical CPUs in the rank's affinity mask. The initializing thread is pinned
to `main_thread_cores` CPU IDs and workers use the remaining IDs; SMT siblings may still be shared.
Local ranks with the same CPU affinity share it disjointly. Partially overlapping rank affinities are
rejected when main-thread pinning is enabled. The following options allow other placements:

| Option | Default | Behavior |
|---|---|---|
| `main_thread_core_type` | `"logical"` | `"physical"` counts physical cores and reserves all their available SMT siblings. |
| `pin_main_thread` | `true` | Pins the initializing thread to the reserved main CPUs; `engine.destroy()` restores its original affinity. |
| `bind_to_gpu_numa_node` | `false` | The CPUs of a rank the launcher left unpinned. `false` takes an equal share of the whole host, node by node, in the order of the ranks' GPU nodes; `true` takes the NUMA node of its own GPU (from the PCIe topology), shared with the other GPUs on it. A launcher affinity (`--bind_cores_to_rank`, numactl, taskset) is kept either way. |
| `worker_core_type` | `"logical"` | `"physical"` uses one logical CPU per remaining physical core. |
| `bucketwise_cores_per_worker` | `null` | One optimizer worker runs Persist and Ready in order with OpenMP on the rank's worker CPUs. This default was the fastest in every measurement (see below). A positive limit splits each NUMA-local CPU set into teams of at most that size, which `state_update_cores: "adaptive"` cannot pace. |
| `bucketwise_worker_affinity` | `"thread"` | `"task"` assigns CPU masks round-robin; `"thread"` reuses a fixed mask per thread for bucketwise work. Persist temporarily uses its phase-specific mask. |
| `state_update_cores` | `"adaptive"` | Worker CPU IDs used by the state commit during forward. `"adaptive"` paces the commit to the optimizer pool's idle time: half the cores whenever the slower commit still fits before Ready needs the pool, more cores when no idle time is left; with several optimizer workers the commit uses every worker CPU. An integer caps the commit to that many CPUs; `null` uses all worker CPUs. A commit on every core saturates the memory channels and slows the main thread's forward by up to 14%; on fewer cores it takes that bandwidth only as fast as it must. |
| `state_update_backward_cores` | `null` | Caps the number of worker CPU IDs used by the state commit during backward; `null` uses all worker CPUs. `state_update_cores` still controls its forward mask. |
| `persist_ratio` | `"gap"` | Share of the resident optimizer elements (the CPU sub-groups'; with `offload_optimizer.ratio < 1` the sub-groups on the device are not counted) Persist commits after `step()`. The rest commit during backward inside the Ready pass (28 instead of 16 + 26 bytes per element). `"gap"` targets the next optimizer submission, cutting the budget on a miss and increasing it gradually. `"search"` measures the iteration time of 1.0, 0.5, 0.25 and 0.0 and keeps the fastest. When `gradient_clipping` is on (DeepSpeed's default is `1.0`) or the loss scale is dynamic, an unset `persist_ratio` keeps `1.0`, so the default configuration matches ZeRO-Offload bit for bit; a share that is set applies there too. Adam only; Lion keeps every element on Persist, with a warning when a share was set. |
| `persist_ratio_clipped` | `null` | The share Persist keeps on a step whose final gradient scale differs from the preview (clipping or a loss-scale change). That step reruns every range inside `step()`, so a smaller share commits more state in that pass. `"gap"` tracks a separate budget with the same first-submission deadline, including on consecutive clips. `null` uses the mode or value of `persist_ratio`. |
| `ready_preview` | `"always"` | When Ready runs for a step whose final gradient scale can differ from the preview scale (gradient clipping or a loss-scale change). `"always"` runs it during backward at the preview scale and recomputes every range inside `step()` when the scale changes. `"adaptive"` stops the backward Ready once four consecutive steps ended that way and computes each range once inside `step()` at the final scale; the first step that keeps the preview scale brings it back. |

For example, this reserves one physical main core, uses its SMT siblings for the main thread,
keeps the single worker team on a fixed CPU mask and caps the forward state commit at four CPUs:

```json
"reflow": {
    "main_thread_cores": 1,
    "main_thread_core_type": "physical",
    "pin_main_thread": true,
    "worker_core_type": "logical",
    "bucketwise_worker_affinity": "thread",
    "state_update_cores": 4
}
```

Physical placement requires readable Linux CPU topology. Automatic rank assignment keeps SMT
siblings together; an existing taskset/launcher affinity remains authoritative. Main reservations
must leave at least one worker CPU; initialization raises an error if the rank's CPU set is too small. Counts for worker masks and state commits remain logical CPU counts, even
when main reservations count physical cores. Tune these values for the workload and CPU topology.

Reflow applies each worker's CPU mask to its retained OpenMP helpers, changing their affinity only
when their current mask differs. Its uniform SIMD loops use contiguous `schedule(static)` work
sharing, keeping the parallel-region join without an extra loop barrier. Gradient accumulation
also caps its team size to the worker mask and the caller's OpenMP thread limit. OpenMP waiting behavior
can be tuned before launching the process with `OMP_WAIT_POLICY=ACTIVE` or `PASSIVE`; Reflow does
not change the application's environment. `OMP_SCHEDULE` affects only `schedule(runtime)` loops,
so it does not override Reflow's static loops. See the [OpenMP scheduling specification](https://openmp.org/spec-html/5.0/openmpse49.html)
and [waiting policy](https://openmp.org/spec-html/5.0/openmpse55.html).

---

## Parameter offload (`offload_param`)

Reflow composes with ZeRO-3 parameter offload (`"offload_param": {"device": "cpu"}`) — the two are
orthogonal and no Reflow code change is needed. Reflow offloads the *optimizer*; `offload_param`
additionally keeps the *parameter* partitions on CPU, fetched per layer by the ZeRO-3 coordinator.
With it on, `fp16_partitioned_groups_flat` lives on CPU, so Reflow's post-step weight writeback (a
CPU→CPU copy into that very buffer) lands exactly where the coordinator H2D-gathers from.

Measured against standard ZeRO-3 + `offload_param` (the baseline) on OPT-30B, steady-state training
GPU memory **matches the baseline** and drops by the per-rank parameter shard — ~7 GB/rank on 8 GPUs,
~27 GB on 2 GPUs, and ~55 GB on 1 GPU (where the whole model would otherwise stay resident).

The saving is in the steady-state training footprint; the one-time full-parameter materialization
spike at init is unchanged (orthogonal to Reflow — use `zero.Init()` to avoid that).

---

## Gradient buffers (double by default; single is not fully implemented)

Each subgroup keeps a **double** half-precision grad buffer on the CPU: an active slot the next
backward writes into, and a pending slot the previous step's async state commit is still reading.
`step()` flips the two, so the background commit never sees gradients from a later iteration. This is
the default and the only fully supported path.

`REFLOW_SINGLE_GRAD_BUFFER=1` enables a **single** grad buffer prototype that is not fully implemented
yet. With `offload_param: cpu`, one slot only duplicates the CPU parameter source, so the prototype
writes the updated BF16 params straight into that source and saves ~2 bytes/param. It has been
checked only with `offload_param: cpu` and `gradient_accumulation_steps: 1`; any other run (gradient
accumulation, params on GPU, NVMe offload) logs a warning and falls back to the double buffer.

---

## Performance characteristics

- **The optimizer is hidden in the backward.** On a saturated multi-GPU run the DeepSpeed `step`
  timer is a few ms — the per-rank optimizer shard drains within the backward window. The backward
  wall-clock is also shorter than plain ZeRO-Offload because the grad D2H offload overlaps it.
- **The forward parameter all-gather is the inherent ZeRO-3 cost**, not a Reflow cost. The forward
  blocks gathering the partitioned parameters across GPUs (interconnect-bound); a plain ZeRO-Offload
  run, and even a no-offload ZeRO-3 run, show the same forward fetch wait. Reflow does not add to it
  and cannot remove it — it is the ZeRO-3 structural floor (and the first forward layers' weights are
  finalized last, since backward runs in reverse, so there is no boundary window to prime them into).
- **Ready takes a gradient once ZeRO has reduced its bucket.** `reduce_bucket_size` therefore decides
  how early the CPU optimizer starts. A bucket that holds the whole model (the ZeRO default `5e8`
  with a model below 500M parameters) hands every gradient over when backward ends, so the gradient
  copies and Ready all run inside `step()`; Reflow logs a warning in that case. Each reduced bucket
  also costs about a millisecond of backward on a launch-bound model, so very small buckets lose
  again. Aim for about ten buckets per backward. OPT-350m (331M parameters), one RTX 5080, batch 4,
  sequence length 2048, `gradient_clipping: 0.0`, iteration time: 488 ms at `4e8`, 435 ms at `1e8`,
  418 ms at `5e7`, 419 ms at `2.5e7`, 430 ms at `1.25e7`, 466 ms at `6.25e6`.
- **Single-GPU is the stress case.** With one GPU the optimizer is the *full* (unpartitioned) model
  and must hide inside a single backward, so the bucketwise CPU-Adam workers must run truly in
  parallel across the NUMA-local cores (see the mutex note under Correctness).
- **Ready and Persist share one optimizer worker pool.** A pool worker commits resident subgroups in
  order during the next forward. Set `state_update_cores` or `state_update_backward_cores` to cap
  its CPU team in each phase. A Ready team with disjoint CPUs can start once its subgroup is
  committed. Teams whose CPUs overlap either commit mask resume after the batch finishes.
  GPU backward and gradient transfers can continue during the commit.
- **A fused commit changes what is visible between backward and `step()`.** With `persist_ratio`
  below `1.0`, the FP32 master and the moments of ranges that a fused Ready has committed already
  show the new step's values before `step()` returns; the rest still hold the previous step.
- **Gradient clipping re-runs the update inside `step()`.** The bucketwise workers apply the update
  during backward, before the global grad norm is known. On a clipped step, `step()` waits for
  preview copies to finish before reusing their output buffers. It generates every range with the
  clipped scale, including pending ranges that have yet to run Ready. When clipping triggers on
  most steps, that backward Ready is discarded work: `ready_preview: "adaptive"` stops it once four
  consecutive steps were clipped and computes each range once inside `step()` at the final scale;
  the first step that is not clipped brings it back. With a fixed loss scale,
  checkpointed ranges that first become safe in `step()` can use the final scale on their first
  pass. Their boundary norms are already available from backward.
  With clipping disabled and a fixed loss scale, Ready can compute checkpointed ranges during
  backward when optimizer state is resident and parameters are on the GPU. It writes the existing
  CPU output slot. After recomputation and the overflow check, `step()` copies accepted weights
  to the GPU as their Ready jobs finish. A weight used by multiple checkpoint segments in the
  same micro-step runs Ready once its contributions have accumulated.
  DeepSpeed defaults `gradient_clipping` to `1.0`; set `"gradient_clipping": 0.0` when clipping is not
  wanted. On OPT-350m with one RTX 5080, `step` took ~58 ms unclipped vs ~139 ms with every step clipped.

Illustrative (opt-30B, B200): 8-GPU step ~5 ms with the optimizer hidden; 1-GPU optimizer-step tail
fell from ~1700 ms to ~120 ms once the bucketwise workers ran concurrently.

---

## Correctness

- **Non-finite gradients**: a step with non-finite gradients is detected with an on-GPU `isfinite` scan over
  the offloaded grads and discarded exactly like the standard optimizer — the FP32 master is
  untouched and the GPU weights are regenerated from it.
- **Async grad-copy aliveness**: the D2H grad-copy source is recorded against `copy_grad_stream`
  (`record_stream`) so the caching allocator cannot recycle it before the async copy runs (this was a
  NaN source on large models).
- **Shared-scalar guard**: concurrent bucketwise workers share one `param_opt` per `opt_id`.
  Each worker updates and copies its step and group hyperparameters under a short mutex, then runs
  the SIMD kernel against that private snapshot. Disjoint parameter buffers still run concurrently,
  even when optimizer groups use different learning rates or weight decay.
- **overlap_comm ordering**: with `overlap_comm: true` the next forward's all-gather runs on a
  separate stream, so the all-gather stream is made to wait on the bucketwise H2D weight-copy events
  (`wait_for_external_allgather_dependencies`), ordering the param reads after the H2D writes.
- **Checkpoints see the committed state**: a step's FP32 master and optimizer state are committed in
  the background after `step()` returns, so `state_dict` / `load_state_dict` and the `safe_get_*` /
  `safe_set_*` hp-param APIs wait for that commit first. Only these entry points wait; the training
  step is unchanged. Before writing checkpoint files, the checkpoint prologue shares one reused
  error flag across all ranks and aborts everywhere if a worker failed. Single-rank checkpoints
  need no error collective. Direct `state_dict` and `get_lean_optimizer_state` calls propagate
  local worker errors without adding communication.
  With the decoupled checkpoint writer (`checkpoint.writer.decoupled`), `save_checkpoint` commits the
  save before returning, as SuperOffload does: the writer reads the master and the moments from shared
  memory, and a fused commit of the next backward would overwrite them before the step() that commits
  saves otherwise.

---

## Diagnostics / debug environment variables

| Env var | Effect |
|---|---|
| `REFLOW_SINGLE_GRAD_BUFFER=1` | Use the single grad buffer prototype (not fully implemented; see "Gradient buffers"). Unsupported runs fall back to the double buffer with a warning. Default off (double buffer). |
| `DS_REFLOW_SYNC_H2D_BEFORE_FORWARD=0` | Skip the host sync on the bucketwise H2D weight copies in `step()`. The sync keeps the next forward's parameter all-gather from reading a partition before its write-back lands, so leave it on except for measurement. Default on. |

---

## Design history (by theme)

The implementation was built and hardened across many commits; the major themes:

- **Bucketwise overlap** — run the CPU-Adam per gradient bucket during backward; decouple the
  per-shard size from `reduce_bucket_size` (a ~50M-element cap) so subgroups flush to the worker
  mid-backward instead of waiting for the whole reduce bucket. What a reduced bucket leaves below a
  shard is flushed with that bucket once it is at least half a shard, instead of waiting for the
  next bucket or for `step()`.
- **Half-precision transfer & async state** — send grads to CPU in FP16/BF16 (promote in-kernel, so
  there is no CPU-side FP32 grad buffer); the foreground only generates the new FP16/BF16 params
  while the FP32-master + optimizer-state update runs on a background worker after the
  clipping/overflow checks.
- **NUMA affinity** — bind the main thread and per-NUMA-node worker groups to GPU-local cores; pin
  the main process to the full NUMA-local slice (not only the reserved main cores) so it does not
  throttle the launch-bound forward.
- **Stream scheduling** — allow multiple in-flight reduce events and wait for the gradient-copy stream
  after CPU step setup. The least-priority H2D stream publishes the weights before `overlap_comm` all-gathers.
- **Concurrency** — narrow the param CPU-Adam mutex to the scalar update so the bucketwise workers
  run concurrently across the rank's cores (the key to hiding the optimizer when the per-rank shard
  is large, e.g. single-GPU).
- **Correctness & robustness** — FP16-overflow detect-and-discard; async grad-copy aliveness;
  auto-remap a client `DeepSpeedCPUAdam` to `ReflowCPUAdam`; isolated C++ `opt_id` registry.
