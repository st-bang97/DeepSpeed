# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from pydantic import Field
from typing import Annotated, Literal, Optional, Union

from deepspeed.runtime.config_utils import DeepSpeedConfigModel


class ReflowConfig(DeepSpeedConfigModel):
    """Configuration options for the Reflow asynchronous CPU-offload optimizer (ZeRO stage 3)."""

    num_threads: Optional[int] = Field(None, ge=1)
    """Threads for the CPU optimizer update. ``None`` uses every core available to the rank."""

    enable_cpu_affinity: bool = False
    """Restrict the main process to the rank's cores. Optimizer workers are always pinned."""

    bind_to_gpu_numa_node: bool = False
    """The CPUs of a rank the launcher left unpinned. ``False``: the local ranks divide the whole host, node by
    node, ordered by their GPUs' NUMA nodes, so every core is used even when the GPUs sit on one node. ``True``:
    the rank takes the NUMA node of its own GPU (read from the PCIe topology), shared with the other GPUs on it,
    and the other nodes idle. An affinity set by the launcher (``deepspeed --bind_cores_to_rank``, numactl,
    taskset) is kept either way; that is how DeepSpeed hands a rank its NUMA node."""

    main_thread_cores: int = Field(3, ge=1)
    """Cores reserved for the main thread; the rest go to the optimizer workers.
    The reservation shrinks if needed to leave a worker core; a single available core is shared.
    Worker placement uses this even when ``enable_cpu_affinity`` is false."""

    main_thread_core_type: Literal["logical", "physical"] = "logical"
    """Count main-thread reservations as logical CPUs or physical cores including their SMT siblings."""

    pin_main_thread: bool = True
    """Pin the initializing thread to the reserved main CPUs and restore its affinity on destroy."""

    worker_core_type: Literal["logical", "physical"] = "logical"
    """Use all worker CPU IDs, or one logical CPU per worker physical core."""

    bucketwise_worker_affinity: Literal["task", "thread"] = "thread"
    """Choose a CPU mask per bucketwise task, or reuse a fixed bucketwise mask on each pool thread."""

    bucketwise_cores_per_worker: Optional[int] = Field(None, ge=1)
    """By default one optimizer worker uses the rank's worker CPUs. Set a limit to split
    each NUMA-local CPU set among multiple workers."""

    h2d_chunk_size_mib: int = Field(16, ge=1)
    """Maximum MiB per host-to-device transfer of Ready parameters."""

    state_update_cores: Optional[Union[Annotated[int, Field(ge=1)], Literal["adaptive"]]] = "adaptive"
    """Worker CPUs used by the background state commit during forward. ``"adaptive"``, the default, paces the
    commit: it runs on half the cores whenever the optimizer pool was idle long enough in the last step for
    the slower commit to still fit, and gets cores back when the pool has no idle time left; with several
    optimizer workers the commit uses every worker CPU. An integer limits the commit to that many worker
    CPUs and ``None`` gives it all of them. A commit on fewer cores takes less memory bandwidth away from
    the main thread."""

    state_update_backward_cores: Optional[int] = Field(None, ge=1)
    """Limit the state commit's backward CPU mask; ``None`` uses all worker CPUs."""

    persist_ratio: Union[Annotated[float, Field(ge=0.0, le=1.0)], Literal["gap", "search"]] = "gap"
    """Share of the resident optimizer elements whose FP32 master and moments Persist commits after
    ``step()``. The rest commit during backward in the pass that generates their low-precision weights,
    which moves 28 instead of 16 + 26 bytes per element (Adam only). With ``offload_optimizer.ratio`` below
    1 the sub-groups kept on the device are stepped by torch Adam inside ``step()`` and are not counted.
    ``"gap"``, the default, estimates the work that fits before the next optimizer submission or entry
    to ``step()``. A late commit leaves 5% headroom in the next estimate. The budget recovers gradually
    as capacity grows.
    ``"search"`` measures the iteration time of the shares 1.0, 0.5, 0.25 and 0.0 for two steps each,
    keeps the fastest for 100 steps, then re-measures its neighbours. When gradient clipping is on or the
    loss scale is dynamic, an unset ``persist_ratio`` keeps ``1.0``: a clipped or rescaled step would move
    the state a fused Ready committed to the final scale with a pass that rounds differently from one
    update, and the default configuration keeps matching ZeRO-Offload bit for bit. Set the share to keep
    a fused commit there."""

    persist_ratio_clipped: Optional[Union[Annotated[float, Field(ge=0.0, le=1.0)], Literal["gap", "search"]]] = None
    """The share Persist keeps on a step whose final gradient scale differs from the preview (gradient
    clipping or a loss-scale change). Such a step reruns every range inside ``step()``, with no backward
    left to overlap, so a smaller share than ``persist_ratio`` commits more of the state in that pass.
    ``"gap"`` tracks a separate budget for the final pass. The first optimizer submission closes
    the window even when clipping later discards that preview. With no submission during backward,
    the window ends at entry to ``step()``. ``"search"`` searches this share separately on clipped steps.
    ``None`` uses the mode or value of ``persist_ratio``."""

    ready_preview: Literal["always", "adaptive"] = "always"
    """When Ready runs for a step whose final gradient scale can differ from the preview scale (gradient
    clipping or a loss-scale change). ``"always"`` runs it during backward at the preview scale, and a
    step that ends with another scale computes every range again inside ``step()``. ``"adaptive"`` stops
    running it during backward once four consecutive steps ended that way: their ranges wait for
    ``step()`` and are computed once, at the final scale. The first step that keeps the preview scale
    brings the backward Ready back."""

    def persist_ratios(self, scale_may_change, fused_commit_supported):
        """The shares Persist keeps in (the backward window, the final pass of a clipped or rescaled step).

        An unset ``persist_ratio`` stays 1.0 when the final gradient scale can differ from the preview scale
        (gradient clipping or a dynamic loss scale): a clipped or rescaled step moves what a fused Ready committed
        to the final scale with a pass that rounds differently from one update, and the default configuration
        matches ZeRO-Offload bit for bit. Without a fused commit (Lion) every element stays on Persist; the second
        value says whether that overrode a share the user set."""
        backward = self.persist_ratio
        if "persist_ratio" not in self.model_fields_set and scale_may_change:
            backward = 1.0
        clipped = self.persist_ratio_clipped
        ratios = (backward, backward if clipped is None else clipped)
        if fused_commit_supported or all(ratio == 1.0 for ratio in ratios):
            return ratios, False
        return (1.0, 1.0), bool(self.model_fields_set & {"persist_ratio", "persist_ratio_clipped"})
