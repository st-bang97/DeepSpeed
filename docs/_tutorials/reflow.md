---
title: "Reflow"
tags: training IO large-model
---
Reflow is an asynchronous CPU-offload optimizer for ZeRO stage 3. Like [ZeRO-Offload](/tutorials/zero-offload/), it keeps the FP32 master weights and the optimizer state on the CPU and runs the optimizer there. The difference is *when* that CPU work runs: instead of a serial optimizer phase after backward, Reflow overlaps it with GPU compute, so the iteration spends less time waiting on the CPU.

We recommend that you read the tutorials on [ZeRO](/tutorials/zero/) and [ZeRO-Offload](/tutorials/zero-offload/) before this one.

## How Reflow works

Adding a `reflow` block to `zero_optimization` turns on three cooperating behaviors:

1. **Per-bucket optimizer during backward.** As each gradient bucket is reduced, its CPU optimizer update is submitted to a background worker, so the optimizer overlaps the rest of backward and the gradient reduce-scatter.
2. **Half-precision gradient transfer.** Gradients are copied to CPU in BF16 and promoted to FP32 inside the AVX kernel. This halves the GPU-to-CPU traffic and removes the CPU-side FP32 gradient buffer.
3. **Asynchronous state commit.** The foreground only produces the new BF16 parameters. The FP32 master weights and optimizer state are committed by a background worker after the gradient clipping and overflow checks, overlapping the next forward.

Checkpoint and FP32 parameter/state access APIs wait for that background commit. If a worker fails, `engine.save_checkpoint()` aborts on every rank before writing checkpoint files, and direct state reads report the failure. A full FP32 parameter or optimizer-state read uses an additional collective over the parameter partition group so all participating ranks see a failed commit; the training path adds no collective. Local gradient inspection and modification before `step()` use Reflow’s CPU buffers for the current accumulation window. Reads return FP32 values; writes are stored in the model’s FP16/BF16 gradient dtype and rounded accordingly. Changing a gradient requires Ready to regenerate the affected update.

After backward and before `engine.step()`, all ranks in a parameter’s partition group can call `safe_update_full_grad_vectorized(params, update_func)` in the same order. The callback receives the full accumulated gradient in FP32, in the parameter’s original shape and at the current loss scale. Each rank writes its slice of the result into the FP16/BF16 gradient buffer used by Ready and Persist. If a callback fails on one rank, its parameter keeps its previous gradient on every owner. Earlier successful edits are retained. Individual full-gradient reads and writes through `safe_get_full_grad` and `safe_set_full_grad` remain unsupported.

## Configuration

Reflow needs no model code changes. Enable it in the DeepSpeed configuration:

```json
{
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "reflow": {
      "enable_cpu_affinity": true,
      "main_thread_cores": 2
    }
  },
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": 1e-5
    }
  }
}
```

DeepSpeed builds `ReflowCPUAdam` (or `ReflowCPULion` for Lion) for this configuration. A client `DeepSpeedCPUAdam`/`DeepSpeedCPULion` or PyTorch `Adam`/`AdamW` passed to `deepspeed.initialize` is remapped automatically. PyTorch optimizers require `"zero_force_ds_cpu_optimizer": false`. If you pass a client optimizer and an LR scheduler, pass a scheduler factory that accepts the remapped optimizer, or configure the scheduler in the DeepSpeed config. A scheduler already bound to the original optimizer is rejected. Passing a `ReflowCPUAdam` or `ReflowCPULion` without the `reflow` block is rejected. An empty `"reflow": {}` runs with the defaults; see the [configuration reference](/docs/config-json/#reflow) for every option. With partial optimizer offload (`offload_optimizer.ratio` below `1.0`) the lowest sub-groups stay on the device and torch Adam steps them inside `step()`, as in ZeRO-Offload (Adam/AdamW with bias correction and `cpu` offload only); Ready and Persist cover the CPU sub-groups and `persist_ratio` counts their elements. A `data_types.grad_accum_dtype` different from the model dtype is not supported.

Launch with `--bind_cores_to_rank` so each rank runs on the CPU cores local to its GPU:

```bash
deepspeed --bind_cores_to_rank train.py --deepspeed_config ds_config.json
```

Without the launcher's binding the local ranks divide every CPU of the host among themselves, node by node and in the order of their GPUs' NUMA nodes; set `zero_optimization.reflow.bind_to_gpu_numa_node: true` to keep an unpinned rank on its GPU's node instead. By default Reflow pins the initializing thread to `main_thread_cores` CPU IDs and gives the remaining CPUs assigned to the rank to one optimizer worker team, the default and the fastest configuration measured: one pool thread runs Persist and Ready in order using OpenMP on those CPUs. `bucketwise_cores_per_worker` splits each NUMA-local group into several teams; that adds a Python task per team and per flush and measured 10-18% slower. Local ranks sharing a CPU set divide it before reserving their main CPUs; partially overlapping rank affinities are rejected. If the requested reservation leaves no worker CPU, Reflow reduces it to leave at least one CPU each for the main thread and workers. If only one CPU is available, they share it; ranks also share CPUs when there are fewer CPUs than ranks. The state commit uses all assigned worker CPUs by default. Set `state_update_cores` or `state_update_backward_cores` to cap it during forward or backward, respectively. `enable_cpu_affinity` additionally restricts the main process to its NUMA-local CPU slice.

Ready takes a gradient once ZeRO has reduced its bucket, so `reduce_bucket_size` decides how early the CPU optimizer starts. A bucket that holds the whole model, such as the default `5e8` with a model below 500M parameters, hands every gradient over when backward ends, and the gradient copies and Ready then run inside `engine.step()`; Reflow logs a warning in that case. Very small buckets cost backward time instead. Aim for about ten buckets per backward: on OPT-350m (331M parameters) in the setup of the Performance section below, the iteration took 488 ms at `4e8`, 418 ms at `5e7` and 466 ms at `6.25e6`.

Reflow copies each contiguous range of Ready weights to the accelerator in chunks of at most 16 MiB. Set `zero_optimization.reflow.h2d_chunk_size_mib` to a positive integer to change this limit. CPU computation can overlap the transfer of an earlier chunk. Weights needed by checkpoint recomputation wait for their normal publication point. With one optimizer worker using multiple CPU threads and pinned gradients, the optimizer worker processes consecutive independent Ready jobs for large direct CUDA transfers in one OpenMP parallel region. Each range waits for its own gradient copy. Each writer can start its portion of the next independent chunk after fencing its own stores. The last writer submits the completed chunk to the copy stream.

Persist commits the FP32 master weights and the moments after `engine.step()`, and the next step's Ready waits for it. `zero_optimization.reflow.persist_ratio` is the share of the elements Persist keeps; the rest commit during backward: those Ready ranges store the master and the moments together with the low-precision weights in one pass. The default `"gap"` estimates, on each rank, how many elements Persist can process before the next optimizer task, gradient-slot reuse, or entry to `step()`. It reserves capacity for state updates that must run on Persist. It reduces the budget immediately when capacity drops, leaves 5% headroom after a missed deadline and restores the budget gradually as capacity grows. When gradient clipping is on (DeepSpeed's default) or the loss scale is dynamic, an unset `persist_ratio` keeps `1.0`, because a clipped or rescaled step rounds a fused commit differently from one update; set the share to keep a fused commit there. A clipped step moves the state committed at the preview scale to the final scale in one pass, and a skipped step rolls it back; both differ from a fresh update by floating-point rounding only. `"search"` measures the iteration time of the shares 1.0, 0.5, 0.25 and 0.0 and keeps the fastest, re-checking its neighbours every 100 steps; the clipped share is searched on its own, on clipped steps, once the backward share is kept. `persist_ratio_clipped` gives the clipped step its own share: its final pass runs inside `engine.step()` with nothing left to overlap, so a smaller share there commits more of the state in that pass. The option applies to Adam; with Lion, Persist keeps every element and a warning says so.

To adapt both shares with gradient clipping enabled, set `"persist_ratio": "gap"` and `"persist_ratio_clipped": "gap"` in `zero_optimization.reflow`. A pass with no measurements starts from the other pass's estimate if available. The two budgets then update independently. Both target the first optimizer submission, even if the next step clips and discards its preview. With no submission during backward, the window ends at entry to `step()`. The clipped budget can change before that step's final pass. To tune only the clipped pass, leave `persist_ratio` at `1.0` and set `persist_ratio_clipped` to `"gap"`.

## Gradient clipping

The bucketwise workers apply the update before the global gradient norm is known. When a step actually needs clipping, Reflow recomputes that step's update with the clipped scale inside `step()`, so the step pays the full optimizer cost. DeepSpeed's `gradient_clipping` defaults to `1.0`; set it to `0.0` when you do not want clipping. With or without clipping, the loss matches ZeRO-Offload bit for bit in the unit tests. When clipping triggers on most steps, the backward Ready of those steps is discarded work that competes with backward. `zero_optimization.reflow.ready_preview: "adaptive"` stops it once four consecutive steps were clipped and computes each range once inside `step()` at the final scale; the first step that is not clipped brings it back.

## Performance

OPT-350m fine-tuning on one NVIDIA RTX 5080 with an Intel Xeon w7-3445 (batch 4, sequence length 2048, bf16, activation checkpointing, Alpaca 10%, `gradient_clipping: 0.0`). These measurements use the Reflow example's `finetune_zero3.py`, `--bind_cores_to_rank`, and `overlap_comm: false`. Times are the mean of steps 11–60 after 10 warmup steps (September 2026):

| | ZeRO-Offload (ZeRO-3 + CPU optimizer offload) | Reflow |
| --- | --- | --- |
| Optimizer step | 268 ms | 57 ms |
| Iteration | 796 ms | 523 ms |

With `gradient_clipping: 1.0` in the same setup, Reflow's optimizer step averaged 138 ms and the iteration 606 ms because clipping recomputes the update as described above.

## Limitations

- Reflow uses FP16, BF16 or FP32 model parameters and gradients, one dtype for the whole model (`torch_autocast` runs on FP32 parameters), with FP32 master weights and optimizer states, or with the weights as their own master (`bf16_master_weights_and_grads`, `fp16_master_weights_and_grads`) and moments in FP32 or in the master dtype (`bf16_optimizer_states`). A low-precision master keeps every element on Persist; `persist_ratio` does not apply to it. AMSGrad is rejected.
- Use `engine.step()` after `deepspeed.initialize()`. Direct `ReflowCPUAdam.step()` and `ReflowCPULion.step()` calls are rejected.
- Reflow requires ZeRO stage 3 with optimizer offload; unsupported stages and offload devices are rejected when the configuration is parsed.
- The CPU Adam/Lion extension must be built with AVX2 or AVX-512; Reflow raises an error when it creates the optimizer on other builds.
- Not supported with `super_offload`, ZenFlow, DeepCompile, the Muon optimizer, or `managed_gradient_accumulation: false`. The first four are rejected at initialization.
- Muon support needs to be implemented in the future. Reflow's CPU step applies its Adam/Lion kernels to every subgroup, so Muon's orthogonalized update needs its own path through the two-phase step.
- Per-parameter ZeRO-3 partition groups (for example AutoEP expert parallelism) run, but this combination is not validated and may produce wrong results. Reflow logs a warning when it sees such parameters.
- Adam/AdamW and Lion only. Any other optimizer, set in the config or passed by the client, is rejected at `deepspeed.initialize`. `torch_adam: true` and client PyTorch `Adam`/`AdamW` are remapped to `ReflowCPUAdam` and train with DeepSpeed's CPU Adam arithmetic.
- Change the learning rate, betas, `eps` or weight decay before backward to keep the overlap. Ready reads them when the gradients arrive; when `step()` finds other values in the parameter group it rolls back the fused commits, computes every range again with the new values and warns once, so the result still matches ZeRO-Offload but that step overlaps nothing. Schedulers that the engine steps after `optimizer.step()` never trigger this.
- `offload_states()` is not supported. `safe_get_full_grad` and `safe_set_full_grad` are not supported either; the local gradient APIs and `safe_update_full_grad_vectorized` are.
- Verified bit for bit against ZeRO-Offload on two GPUs: the default configuration, `zero_hpz_partition_size: 2`, `gradient_accumulation_steps: 2`, `engine.compile()`, `torch_adam: true`, `zero_quantized_weights`; partial optimizer offload at the ratios 0.5, 0.25 and 0.0 by the unit tests. Not verified: NVMe offload, non-CUDA accelerators (they always take the OpenMP path), the hybrid engine, and per-parameter partition groups.
- Each subgroup keeps two CPU gradient slots by default. With CPU parameter and optimizer offload, `REFLOW_SINGLE_GRAD_BUFFER=1` uses one gradient slot and grows a reusable pool of pinned scratch chunks as needed for accumulation. The reduction bucket size caps each chunk and the backlog determines the number of chunks. Unsupported placements fall back to two slots.

## Questions and maintenance

Reflow is maintained by [@st-bang97](https://github.com/st-bang97). Please tag me on GitHub issues about it.
