# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""
Contract tests for Reflow, the asynchronous CPU-offload optimizer for ZeRO-3.

Reflow is meant to be a bit-exact drop-in for ZeRO-Offload (ZeRO-3 + CPU optimizer offload), so every training
test runs the same model and batches through plain ZeRO-Offload as the oracle and compares exactly.
"""

import copy
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import deepspeed
from deepspeed.runtime.zero.utils import get_norm_dtype
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.constants import FP32_FLAT_GROUPS
from deepspeed.ops.adam import DeepSpeedCPUAdam
from deepspeed.ops.lion import DeepSpeedCPULion
from deepspeed.ops.op_builder import AsyncIOBuilder, CPUAdamBuilder, CPULionBuilder
from deepspeed.ops.op_builder.cpu.reflow_cpu_adam import ReflowCPUAdamBuilder
from deepspeed.ops.op_builder.cpu.reflow_cpu_lion import ReflowCPULionBuilder
from deepspeed.runtime.config import DeepSpeedConfig
from deepspeed.runtime.reflow.reflow_cpu_adam import ReflowCPUAdam
from deepspeed.runtime.reflow.reflow_cpu_lion import ReflowCPULion
from deepspeed.runtime.reflow.reflow_stage3 import ReflowOptimizer_Stage3
from deepspeed.runtime.reflow import reflow_utils
from deepspeed.runtime.utils import combine_grad_norm_groups
from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
from deepspeed.runtime.zero.utils import ZeRORuntimeException
from deepspeed.utils import (safe_get_full_fp32_param, safe_get_full_optimizer_state, safe_get_local_grad,
                             safe_set_local_grad, safe_update_full_grad_vectorized)
from deepspeed.utils.numa import parse_range_list
from unit.common import DistributedTest
from unit.simple_model import SimpleModel


def minimal_reflow_config(reflow=None, **zero_overrides):
    """The smallest config that enables Reflow, for the checks that run when the config is parsed."""
    zero_optimization = {"stage": 3, "offload_optimizer": {"device": "cpu"}, "reflow": reflow or {}}
    zero_optimization.update(zero_overrides)
    return {"train_batch_size": 1, "bf16": {"enabled": True}, "zero_optimization": zero_optimization}


def test_reflow_block_configures_the_optimizer():
    config = DeepSpeedConfig(minimal_reflow_config({"state_update_cores": 4}))
    assert config.zero_config.reflow.state_update_cores == 4
    with pytest.raises(ValueError, match="state_update_cores"):
        DeepSpeedConfig(minimal_reflow_config({"state_update_cores": 0}))
    assert config.zero_config.reflow.bucketwise_cores_per_worker is None
    assert config.zero_config.reflow.bind_to_gpu_numa_node is False
    assert config.zero_config.reflow.h2d_chunk_size_mib == 16
    assert config.zero_config.reflow.bucketwise_worker_affinity == "thread"
    assert config.zero_config.reflow.pin_main_thread is True
    default = DeepSpeedConfig(minimal_reflow_config()).zero_config.reflow
    assert default.state_update_cores is None and default.state_update_backward_cores is None
    assert default.num_threads is None and default.bucketwise_cores_per_worker is None
    assert default.bucketwise_worker_affinity == "thread" and default.persist_ratio == "gap"
    assert DeepSpeedConfig(minimal_reflow_config({"state_update_cores":
                                                  None})).zero_config.reflow.state_update_cores is None

    for cores in (1, 4, 8):
        config = DeepSpeedConfig(minimal_reflow_config({"bucketwise_cores_per_worker": cores}))
        assert config.zero_config.reflow.bucketwise_cores_per_worker == cores

    with pytest.raises(ValueError):
        DeepSpeedConfig(minimal_reflow_config({"state_update_cores": 0}))


@pytest.mark.parametrize("size", [0, -1])
def test_reflow_rejects_nonpositive_h2d_chunks(size):
    with pytest.raises(ValueError, match="h2d_chunk_size_mib"):
        DeepSpeedConfig(minimal_reflow_config({"h2d_chunk_size_mib": size}))


def test_reflow_persist_ratio_takes_a_share_or_gap():
    assert DeepSpeedConfig(minimal_reflow_config()).zero_config.reflow.persist_ratio == "gap"
    assert DeepSpeedConfig(minimal_reflow_config({"persist_ratio": 1.0})).zero_config.reflow.persist_ratio == 1.0
    assert DeepSpeedConfig(minimal_reflow_config({"persist_ratio": 0.25})).zero_config.reflow.persist_ratio == 0.25
    assert DeepSpeedConfig(minimal_reflow_config({"persist_ratio": 0})).zero_config.reflow.persist_ratio == 0.0
    assert DeepSpeedConfig(minimal_reflow_config({"persist_ratio": "gap"})).zero_config.reflow.persist_ratio == "gap"
    assert DeepSpeedConfig(minimal_reflow_config()).zero_config.reflow.persist_ratio_clipped is None
    clipped = DeepSpeedConfig(minimal_reflow_config({"persist_ratio_clipped": 0.3})).zero_config.reflow
    assert clipped.persist_ratio == "gap" and clipped.persist_ratio_clipped == 0.3
    assert DeepSpeedConfig(minimal_reflow_config({"persist_ratio_clipped":
                                                  "gap"})).zero_config.reflow.persist_ratio_clipped == "gap"
    assert DeepSpeedConfig(minimal_reflow_config({"persist_ratio":
                                                  "search"})).zero_config.reflow.persist_ratio == "search"


@pytest.mark.parametrize(
    ("reflow", "scale_may_change", "fused_commit", "expected", "overrode"), [
        ({}, False, True, ("gap", "gap"), False),
        ({}, True, True, (1.0, 1.0), False),
        ({
            "persist_ratio": "gap"
        }, True, True, ("gap", "gap"), False),
        ({
            "persist_ratio_clipped": 0.0
        }, True, True, (1.0, 0.0), False),
        ({}, False, False, (1.0, 1.0), False),
        ({
            "persist_ratio": 0.5
        }, False, False, (1.0, 1.0), True),
    ],
    ids=["default", "scale-may-change", "asked", "clipped-share-only", "lion-default", "lion-asked"])
def test_reflow_persist_ratios_follow_the_scale_and_the_optimizer(reflow, scale_may_change, fused_commit, expected,
                                                                  overrode):
    """An unset share keeps two passes when the scale can change; a set share stays; Lion keeps every element."""
    config = DeepSpeedConfig(minimal_reflow_config(reflow)).zero_config.reflow
    assert config.persist_ratios(scale_may_change, fused_commit) == (expected, overrode)


def test_divide_host_cores_shares_the_host_node_by_node():
    nodes = {0: list(range(0, 4)) + list(range(8, 12)), 1: list(range(4, 8)) + list(range(12, 16))}
    assert reflow_utils.divide_host_cores(nodes, 1, 0) == nodes[0] + nodes[1]
    assert [reflow_utils.divide_host_cores(nodes, 2, rank) for rank in range(2)] == [nodes[0], nodes[1]]
    quarters = [reflow_utils.divide_host_cores(nodes, 4, rank) for rank in range(4)]
    assert quarters == [[0, 1, 2, 3], [8, 9, 10, 11], [4, 5, 6, 7], [12, 13, 14, 15]]
    thirds = [reflow_utils.divide_host_cores(nodes, 3, rank) for rank in range(3)]
    assert [len(share) for share in thirds] == [6, 5, 5]
    assert sorted(cpu for share in thirds for cpu in share) == list(range(16))


@pytest.mark.parametrize("rank_env,size_env", [("LOCAL_RANK", "LOCAL_SIZE"),
                                               ("OMPI_COMM_WORLD_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_SIZE")])
def test_plan_cpu_core_layout_divides_the_host_unless_bound_to_the_gpu_node(monkeypatch, rank_env, size_env):
    """Two GPUs on NUMA node 1 of a two-node host and unpinned ranks: by default the ranks share the whole host
    node by node; bound to the GPU node they share node 1 and leave node 0 idle."""
    nodes = {0: list(range(0, 4)) + list(range(8, 12)), 1: list(range(4, 8)) + list(range(12, 16))}
    monkeypatch.setattr(reflow_utils, "numa_cores_by_id", lambda: nodes)
    monkeypatch.setattr(reflow_utils, "_isolate_rank_cpu_sets", lambda cores, *args: sorted(cores))
    for variable in ("LOCAL_RANK", "LOCAL_SIZE", "LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK",
                     "OMPI_COMM_WORLD_LOCAL_SIZE"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv(size_env, "2")
    monkeypatch.setattr(
        reflow_utils,
        "resolve_gpu_numa_assignment", lambda local_rank, local_world_size: reflow_utils.GpuNumaAssignment(
            1, local_world_size, local_rank, local_world_size, local_rank))

    class Unpinned:

        def cpu_affinity(self):
            return list(range(16))

    monkeypatch.setattr(reflow_utils.psutil, "Process", lambda: Unpinned())

    def layouts(bind):
        plans = []
        for rank in range(2):
            monkeypatch.setenv(rank_env, str(rank))
            _, rank_cores, groups, _, _ = reflow_utils.plan_cpu_core_layout(1, bind_to_gpu_numa_node=bind)
            plans.append((set(rank_cores), groups))
        return plans

    shared = layouts(False)
    assert [cores for cores, _ in shared] == [set(nodes[0]), set(nodes[1])]
    assert all(len(groups) == 1 for _, groups in shared)
    local = layouts(True)
    assert [cores for cores, _ in local] == [set(nodes[1][:4]), set(nodes[1][4:])]


@pytest.mark.parametrize("field", ["persist_ratio", "persist_ratio_clipped"])
@pytest.mark.parametrize("ratio", [-0.1, 1.5, "half"])
def test_reflow_rejects_invalid_persist_ratio(ratio, field):
    with pytest.raises(ValueError, match=field):
        DeepSpeedConfig(minimal_reflow_config({field: ratio}))


def test_split_ready_range_separates_persisted_committed_and_fresh_pieces():
    assert reflow_utils.split_ready_range(0, 100, None, ()) == [(0, 100, "ready")]
    assert reflow_utils.split_ready_range(0, 100, 100, ()) == [(0, 100, "ready")]
    assert reflow_utils.split_ready_range(0, 100, 0, ()) == [(0, 100, "fused")]
    committed = [(20, 20), (50, 10), (95, 10)]
    assert reflow_utils.split_ready_range(10, 90, 30, committed) == [(10, 10, "ready"), (20, 20, "rescale"),
                                                                     (40, 10, "fused"), (50, 10, "rescale"),
                                                                     (60, 35, "fused"), (95, 5, "rescale")]
    assert reflow_utils.split_ready_range(10, 35, None, committed) == [(10, 10, "ready"), (20, 20, "rescale"),
                                                                       (40, 5, "ready")]
    assert reflow_utils.complement_ranges(100, [(0, 10), (40, 20)]) == [(10, 30), (60, 40)]
    assert reflow_utils.complement_ranges(100, [(0, 100)]) == []
    assert reflow_utils.intersect_ranges(committed, 55, 50) == [(55, 5), (95, 10)]


def test_cpu_placement_options_are_validated():
    options = {
        "main_thread_core_type": "physical",
        "worker_core_type": "physical",
        "pin_main_thread": True,
        "bucketwise_worker_affinity": "thread",
        "state_update_backward_cores": 3,
    }
    config = DeepSpeedConfig(minimal_reflow_config(options)).zero_config.reflow
    for key, value in options.items():
        assert getattr(config, key) == value
    config = DeepSpeedConfig(minimal_reflow_config({
        "bucketwise_worker_affinity": "task",
        "pin_main_thread": False
    })).zero_config.reflow
    assert config.bucketwise_worker_affinity == "task"
    assert config.pin_main_thread is False
    for key in ("main_thread_core_type", "worker_core_type", "bucketwise_worker_affinity"):
        with pytest.raises(ValueError):
            DeepSpeedConfig(minimal_reflow_config({key: "unsupported"}))
    with pytest.raises(ValueError):
        DeepSpeedConfig(minimal_reflow_config({"state_update_backward_cores": 0}))


def cpu_siblings(cpu):
    # Use the kernel's sibling list as an oracle independent of the planner's package/core IDs.
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as handle:
            return frozenset(parse_range_list(handle.read().strip()))
    except OSError:
        pytest.skip("requires readable Linux CPU topology")


def available_physical_cpus():
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("requires Linux CPU affinity")
    cpus = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in cpus:
        groups.setdefault(cpu_siblings(cpu), []).append(cpu)
    return cpus, list(groups.values())


@pytest.mark.parametrize("main_type", ["logical", "physical"])
@pytest.mark.parametrize("worker_type", ["logical", "physical"])
def test_cpu_split_respects_rank_and_numa_boundaries(main_type, worker_type):
    cpus, groups = available_physical_cpus()
    if len(groups) < 2:
        pytest.skip("requires two physical cores")
    midpoint = len(groups) // 2
    nodes = [[cpu for group in groups[:midpoint] for cpu in group],
             [cpu for group in groups[midpoint:] for cpu in group]]
    main, worker_nodes, workers = reflow_utils.split_cpu_worker_cores(cpus, nodes, 1, main_type, worker_type)
    assert set(main) <= set(cpus)
    assert set(workers) <= set(cpus) - set(main)
    assert workers
    for worker_node in worker_nodes:
        assert any(set(worker_node) <= set(node) for node in nodes)
    if main_type == "physical":
        main_keys = {cpu_siblings(cpu) for cpu in main}
        assert len(main_keys) == 1
        assert all(cpu_siblings(cpu) not in main_keys for cpu in workers)
    if worker_type == "physical":
        assert len(workers) == len({cpu_siblings(cpu) for cpu in workers})


def test_physical_rank_partition_preserves_siblings_and_remainders():
    cpus, groups = available_physical_cpus()
    if len(groups) < 3:
        pytest.skip("requires three physical cores")
    assignments = [reflow_utils.partition_physical_cpus(cpus, 3, rank) for rank in range(3)]
    assert set().union(*map(set, assignments)) == set(cpus)
    physical_assignments = [{cpu_siblings(cpu) for cpu in assignment} for assignment in assignments]
    for rank, physical in enumerate(physical_assignments):
        for other in physical_assignments[rank + 1:]:
            assert physical.isdisjoint(other)
    counts = [len(physical) for physical in physical_assignments]
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_cpu_split_keeps_a_worker_when_main_reservation_is_too_large(count):
    cpus, _ = available_physical_cpus()
    if len(cpus) < count:
        pytest.skip("requires enough available CPUs")
    rank_cpus = cpus[:count]
    main, _, workers = reflow_utils.split_cpu_worker_cores(rank_cpus, [rank_cpus], 3)
    assert main and workers
    assert len(main) == min(3, max(1, count - 1))
    if count == 1:
        assert main == workers == rank_cpus
    else:
        assert set(main).isdisjoint(workers)
        assert set(main) | set(workers) == set(rank_cpus)


def test_oversubscribed_ranks_share_only_available_cpus():
    cpus, groups = available_physical_cpus()
    if len(groups) < 2:
        pytest.skip("requires two physical cores")
    node = [groups[0][0], groups[1][0]]
    assigned = [reflow_utils.heuristic_rank_cores([node], rank, 4) for rank in range(4)]
    assert assigned == [[node[0]], [node[1]], [node[0]], [node[1]]]
    physical_cpus = groups[0] + groups[1]
    assigned = [reflow_utils.partition_physical_cpus(physical_cpus, 4, rank) for rank in range(4)]
    assert assigned == [groups[0], groups[1], groups[0], groups[1]]


def test_physical_main_reservation_shares_a_single_core():
    _, groups = available_physical_cpus()
    main, _, workers = reflow_utils.split_cpu_worker_cores(groups[0], [groups[0]], 3, "physical", "logical")
    assert set(main) == set(workers) == set(groups[0])


def test_requires_stage3_and_cpu_optimizer_offload():
    # Reflow only extends the stage-3 CPU-offload path; anything else would silently train without it.
    with pytest.raises(ValueError, match="Reflow requires ZeRO stage 3"):
        DeepSpeedConfig(minimal_reflow_config(stage=2))

    with pytest.raises(ValueError, match="Reflow requires optimizer offload"):
        DeepSpeedConfig(minimal_reflow_config(offload_optimizer=None))


@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_accepts_partial_optimizer_offload(ratio):
    # The sub-groups kept on the device step with torch Adam inside step(), as they do without Reflow.
    config = minimal_reflow_config(offload_optimizer={"device": "cpu", "ratio": ratio})
    assert DeepSpeedConfig(config).zero_config.offload_optimizer.ratio == ratio


@pytest.mark.parametrize("nvme_target", ["offload_optimizer", "offload_param"])
def test_rejects_partial_optimizer_offload_with_nvme(nvme_target):
    # A sub-group kept on the device needs its master and parameters on it; NVMe swaps either away.
    config = minimal_reflow_config(offload_optimizer={"device": "cpu", "ratio": 0.5})
    config["zero_optimization"][nvme_target] = {"device": "nvme", "nvme_path": "/tmp"}
    if nvme_target == "offload_optimizer":
        config["zero_optimization"][nvme_target]["ratio"] = 0.5
    with pytest.raises(ValueError, match="CPU offload only"):
        DeepSpeedConfig(config)


def test_rejects_deepcompile():
    config = minimal_reflow_config()
    config["compile"] = {"deepcompile": True}
    with pytest.raises(ValueError, match="not supported with DeepCompile"):
        DeepSpeedConfig(config)


def test_rejects_muon_config():
    # Reflow's CPU step would replace Muon's orthogonalized update with Adam, so the combination must fail loudly.
    config = minimal_reflow_config()
    config["optimizer"] = {"type": "Muon", "params": {"lr": 1e-3}}
    with pytest.raises(ValueError, match="does not support the Muon optimizer"):
        DeepSpeedConfig(config)


@pytest.mark.parametrize("precision_config", [
    {
        "bf16": {
            "enabled": True,
            "bf16_master_weights_and_grads": True
        }
    },
    {
        "bf16": {
            "enabled": True,
            "bf16_master_weights_and_grads": True,
            "bf16_optimizer_states": True
        }
    },
    {
        "bf16": {
            "enabled": False
        },
        "fp16": {
            "enabled": True,
            "fp16_master_weights_and_grads": True
        }
    },
])
def test_accepts_low_precision_master_weights_and_states(precision_config):
    # The weights are their own master; the kernels read a master of the gradient dtype.
    config = minimal_reflow_config()
    config.update(precision_config)
    parsed = DeepSpeedConfig(config)
    assert parsed.bfloat16_config.bf16_master_weights_and_grads or parsed.float16_config.fp16_master_weights_and_grads


@pytest.mark.parametrize("model_dtype, grad_dtype", [("bf16", "fp32"), ("bf16", "fp16"), ("fp16", "fp32"),
                                                     ("fp32", "bf16")])
def test_rejects_mismatched_gradient_accumulation_dtype(model_dtype, grad_dtype):
    config = minimal_reflow_config()
    config["bf16"]["enabled"] = model_dtype == "bf16"
    config["fp16"] = {"enabled": model_dtype == "fp16"}
    config["data_types"] = {"grad_accum_dtype": grad_dtype}
    with pytest.raises(ValueError, match="data_types.grad_accum_dtype to match"):
        DeepSpeedConfig(config)

    config["data_types"]["grad_accum_dtype"] = model_dtype
    assert DeepSpeedConfig(config).grad_accum_dtype == model_dtype

    del config["zero_optimization"]["reflow"]
    config["data_types"]["grad_accum_dtype"] = grad_dtype
    assert DeepSpeedConfig(config).grad_accum_dtype == grad_dtype


@pytest.mark.parametrize("precision", ["fp16", "bf16", "fp32", "autocast"])
@pytest.mark.parametrize("device", ["cpu", "nvme"])
def test_accepts_every_model_dtype_and_supported_optimizer_offload(precision, device):
    # FP32 masters/states must not exclude FP16, BF16 or FP32 compute, autocast, or NVMe state swapping.
    config = minimal_reflow_config(offload_optimizer={"device": device})
    config["bf16"] = {"enabled": precision == "bf16"}
    config["fp16"] = {"enabled": precision == "fp16"}
    if precision == "autocast":
        config["torch_autocast"] = {"enabled": True, "dtype": "bfloat16"}
    parsed = DeepSpeedConfig(config)
    assert parsed.zero_config.offload_optimizer.device == device
    assert parsed.float16_config.enabled == (precision == "fp16")
    assert parsed.bfloat16_config.enabled == (precision == "bf16")
    assert parsed.torch_autocast_enabled == (precision == "autocast")


def test_precision_restrictions_do_not_apply_without_reflow():
    config = minimal_reflow_config()
    del config["zero_optimization"]["reflow"]
    config["bf16"] = {"enabled": False}
    assert not DeepSpeedConfig(config).bfloat16_config.enabled
    config["bf16"] = {"enabled": True, "bf16_master_weights_and_grads": True}
    assert DeepSpeedConfig(config).bfloat16_config.bf16_master_weights_and_grads


def test_heuristic_numa_split_with_uneven_rank_count():
    nodes = [list(range(8)), list(range(8, 16))]
    assigned = [set(reflow_utils.heuristic_rank_cores(nodes, rank, 3)) for rank in range(3)]
    assert assigned == [set(range(4)), set(range(8, 16)), set(range(4, 8))]
    assigned = [set(reflow_utils.heuristic_rank_cores([list(range(11))], rank, 3)) for rank in range(3)]
    assert assigned == [set(range(4)), set(range(4, 8)), set(range(8, 11))]


# The oracle runs are bf16 ZeRO-3 on a GPU accelerator; Reflow is not validated on the CPU accelerator.
# Skipping here, rather than inside the test, keeps a CPU-only run from starting the distributed workers.
needs_gpu_accelerator = pytest.mark.skipif(get_accelerator().device_name() == "cpu",
                                           reason="Reflow training tests need a GPU accelerator.")


def skip_unless_reflow_builder(builder):
    if not deepspeed.ops.__compatible_ops__.get(builder.NAME, False):
        pytest.skip(f"{builder.__name__} is not compatible on this system.")


def skip_if_reflow_training_unsupported(optimizer_kind="adam"):
    skip_unless_reflow_builder(ReflowCPULionBuilder if optimizer_kind == "lion" else ReflowCPUAdamBuilder)
    if not get_accelerator().is_bf16_supported():
        pytest.skip("bf16 is not supported on this accelerator.")


@pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
def test_training_compatibility_checks_selected_reflow_builder(optimizer_kind, monkeypatch):
    monkeypatch.setitem(deepspeed.ops.__compatible_ops__, ReflowCPUAdamBuilder.NAME, optimizer_kind == "lion")
    monkeypatch.setitem(deepspeed.ops.__compatible_ops__, ReflowCPULionBuilder.NAME, optimizer_kind == "adam")
    with pytest.raises(pytest.skip.Exception):
        skip_if_reflow_training_unsupported(optimizer_kind)


def make_batches(hidden_dim, count, dtype=torch.bfloat16):
    device = get_accelerator().current_device_name()
    batches = []
    for _ in range(count):
        inputs = torch.randn(2, hidden_dim, device=device, dtype=dtype)
        labels = torch.randint(0, hidden_dim, (2, ), device=device)
        batches.append((inputs, labels))
    return batches


def get_offload_clip_config(reflow, gradient_clipping, sub_group_size=None):
    offload_optimizer = {"device": "cpu", "pin_memory": True}
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "bf16": {
            "enabled": True
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": 0.1
            }
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": offload_optimizer,
        },
        "gradient_clipping": gradient_clipping,
    }
    if sub_group_size is not None:
        config["zero_optimization"]["sub_group_size"] = sub_group_size
    if reflow:
        config["zero_optimization"]["reflow"] = {}
    return config


def train_with_offload(model, config, batches):
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    losses = []
    grad_norms = []
    for inputs, labels in batches:
        loss = engine(inputs, labels)
        # Shrink the grads so the 1e-6 term in the clip factor (norm + 1e-6) / clip is not negligible and
        # per-element grads sit near Adam's eps, where the update size depends on the grad scale.
        engine.backward(loss * 1e-7)
        engine.step()
        losses.append(loss.detach().clone())
        grad_norms.append(float(engine.get_global_grad_norm()))
    engine.destroy()
    return losses, grad_norms


def assert_collected_equal(expected, actual, keys=None):
    """Two ``train_and_collect`` results: no skipped step, and every tensor under ``keys`` (default: losses, FP32
    params and the Adam moments) bit-identical."""
    assert expected["skipped_steps"] == actual["skipped_steps"] == 0
    for key in ("losses", "fp32_params", *FUSED_STATE_KEYS) if keys is None else keys:
        for index, (want, got) in enumerate(zip(expected[key], actual[key])):
            assert torch.equal(got, want), f"{key}[{index}] differs"


def assert_collected_close(expected, actual, tolerances):
    """Like assert_collected_equal, within the (rtol, atol) that ``tolerances`` gives per key."""
    for key, (rtol, atol) in tolerances.items():
        for index, (want, got) in enumerate(zip(expected[key], actual[key])):
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol, msg=lambda m: f"{key}[{index}]: {m}")


FUSED_STATE_KEYS = ("exp_avg", "exp_avg_sq")


def master_and_moments(params):
    """The FP32 master, exp_avg and exp_avg_sq of every parameter, as full tensors."""
    return ([safe_get_full_fp32_param(p).clone()
             for p in params], [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in params],
            [safe_get_full_optimizer_state(p, "exp_avg_sq").clone() for p in params])


def assert_same_training(expected, actual):
    expected_losses, expected_norms = expected
    actual_losses, actual_norms = actual
    assert actual_norms == expected_norms
    for step, (want, got) in enumerate(zip(expected_losses, actual_losses)):
        assert torch.equal(got, want), f"loss differs at step {step}: {got} vs {want}"


@pytest.mark.parametrize("clip_ratio", [0.5, 1.0, 100.0])
@needs_gpu_accelerator
class TestReflowGradClipMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_losses_and_grad_norms_match(self, clip_ratio):
        # A clip threshold equal to the grad norm is the boundary case: ZeRO-Offload still clips there
        # because it clips whenever (norm + 1e-6) / clip > 1.
        skip_if_reflow_training_unsupported()

        hidden_dim = 16
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        batches = make_batches(hidden_dim, count=4)

        # The first step's grad norm does not depend on the clip threshold, so measure it unclipped.
        _, unclipped_norms = train_with_offload(copy.deepcopy(initial_model),
                                                get_offload_clip_config(reflow=False, gradient_clipping=0.0),
                                                batches[:1])
        gradient_clipping = unclipped_norms[0] * clip_ratio

        expected = train_with_offload(copy.deepcopy(initial_model),
                                      get_offload_clip_config(reflow=False, gradient_clipping=gradient_clipping),
                                      batches)
        actual = train_with_offload(copy.deepcopy(initial_model),
                                    get_offload_clip_config(reflow=True, gradient_clipping=gradient_clipping), batches)
        assert_same_training(expected, actual)


@pytest.mark.parametrize("gas, adaptive_fused", [(1, False), (2, False), (1, True)])
@needs_gpu_accelerator
class TestReflowAutoTPClipping(DistributedTest):
    world_size = 2

    def test_replicated_kv_matches_unsharded_training(self, gas, adaptive_fused):
        # Counting each TP rank's K/V gradients would overclip the update.
        skip_if_reflow_training_unsupported()
        from deepspeed.module_inject.layers import set_autotp_mode

        transformers = pytest.importorskip("transformers")
        hidden, heads = 32, 4
        kv_rows = 2 * (hidden // heads)
        device = get_accelerator().current_device_name()
        generator = torch.Generator().manual_seed(42)
        batches = [torch.randint(0, 64, (2, 16), generator=generator).to(device) for _ in range(gas)]
        optimizer_params = {"lr": 0.03, "eps": 0.05, "weight_decay": 0.0}

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=1,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            model = transformers.GPTBigCodeForCausalLM(config)
            c_attn = model.transformer.h[0].attn.c_attn
            for param in model.parameters():
                param.requires_grad_(param is c_attn.weight or param is c_attn.bias)
            return model

        reference = build_model().to(device)
        reference_qkv = reference.transformer.h[0].attn.c_attn
        reference_params = [reference_qkv.weight, reference_qkv.bias]
        for tokens in batches:
            loss = reference(input_ids=tokens, labels=tokens).loss * 100
            (loss / gas).backward()
        norm = torch.linalg.vector_norm(torch.cat([param.grad.flatten().double() for param in reference_params]))
        clip = float(norm) * 0.5
        torch.nn.utils.clip_grad_norm_(reference_params, clip)
        torch.optim.AdamW(reference_params, **optimizer_params).step()

        baseline_kv = []
        for reflow in (False, True):
            config = get_offload_clip_config(reflow, clip)
            config["bf16"]["enabled"] = False
            config["gradient_accumulation_steps"] = gas
            config["optimizer"]["params"] = optimizer_params.copy()
            config["tensor_parallel"] = {"autotp_size": 2}
            if adaptive_fused:
                config["zero_optimization"]["reduce_bucket_size"] = 128
                if reflow:
                    config["zero_optimization"]["reflow"] = {"persist_ratio": "gap", "persist_ratio_clipped": "gap"}

            engine, optimizer, _, _ = deepspeed.initialize(model=build_model(), config=config)
            try:
                assert engine.autotp_size() == 2
                assert isinstance(optimizer, ReflowOptimizer_Stage3) == reflow
                if reflow and adaptive_fused:
                    # Simulate an ample gap on rank 0 and no gap on rank 1 before the clipped backward.
                    budget = 10**6 if dist.get_rank() == 0 else 0
                    optimizer._reflow_persist_budgets = {False: budget, True: budget}
                    optimizer._reflow_plan_fused_window()
                for tokens in batches:
                    loss = engine(input_ids=tokens, labels=tokens).loss * 100
                    engine.backward(loss)
                    engine.step()
                torch.testing.assert_close(float(engine.get_global_grad_norm()), float(norm), rtol=1e-4, atol=1e-5)
                qkv = engine.module.transformer.h[0].attn.c_attn
                for param, expected in zip((qkv.weight, qkv.bias), reference_params):
                    updated = safe_get_full_fp32_param(param)[-kv_rows:]
                    torch.testing.assert_close(updated, expected.detach()[-kv_rows:], rtol=1e-4, atol=1e-5)
                    if adaptive_fused:
                        states = [updated] + [
                            safe_get_full_optimizer_state(param, name)[-kv_rows:] for name in FUSED_STATE_KEYS
                        ]
                        # This mixed-GPU setup can round K/V gradients slightly differently across ranks even
                        # in ZeRO-Offload. Check each replica against its own two-pass baseline.
                        if reflow:
                            for got, want in zip(states, baseline_kv.pop(0)):
                                torch.testing.assert_close(got, want, rtol=0, atol=0)
                        else:
                            baseline_kv.append([value.clone() for value in states])
                if reflow and adaptive_fused:
                    assert all(int(state["step"]) == 1 for state in optimizer.optimizer.state.values())
            finally:
                engine.destroy()
                set_autotp_mode(training=False)


@needs_gpu_accelerator
class TestReflowBatchedNormAccumulation(DistributedTest):
    world_size = 1

    def test_matches_base_per_parameter_loop(self):
        # One launch for every parameter's square must give each subgroup the base loop's sum bit for bit, with
        # the base's zero placeholders skipped, and leave any other non-tensor entry to the base loop.
        skip_if_reflow_training_unsupported()
        torch.manual_seed(8721)
        model = SimpleModel(hidden_dim=16, nlayers=4)
        config = get_variant_config(True, "adam")
        config["zero_optimization"]["sub_group_size"] = 1
        engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            optimizer = opt
            norm_dtype = get_norm_dtype()
            placeholder = None
            for params in optimizer.fp16_groups:
                for param in params:
                    norm = torch.rand((), dtype=norm_dtype, device=engine.device) * 3.0
                    optimizer.norm_for_param_grads[optimizer.get_param_id(param)] = norm
                    placeholder = placeholder or optimizer.get_param_id(param)
            optimizer.norm_for_param_grads[placeholder] = 0.0
            counts = [False] * len(optimizer.fp16_groups)
            batched = optimizer._local_grad_norms_squared(counts)
            expected = [optimizer._local_grad_norm_squared(params, False) for params in optimizer.fp16_groups]
            assert len(batched) == len(expected) > 1
            for actual, reference in zip(batched, expected):
                reference = torch.tensor(float(reference), dtype=torch.float64)
                assert torch.equal(torch.tensor(actual, dtype=torch.float64), reference)

            optimizer.norm_for_param_grads[placeholder] = 0.5
            assert optimizer._local_grad_norms_squared(counts) is None
        finally:
            engine.destroy()


@needs_gpu_accelerator
class TestReflowGradNormWithPerParamPartitionGroups(DistributedTest):
    world_size = [1, 2]

    def test_losses_and_grad_norms_match(self):
        # Some params partition over a process group of their own (as AutoEP expert params do), so the grad norm
        # must be reduced per subgroup group. The groups have the same members here, which keeps plain ZeRO-Offload a
        # valid oracle while still exercising the per-group reduction.
        skip_if_reflow_training_unsupported()

        hidden_dim = 16
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        batches = make_batches(hidden_dim, count=4)

        def model_with_own_partition_group():
            model = copy.deepcopy(initial_model)
            own_group = dist.new_group(ranks=list(range(dist.get_world_size())))
            for param in model.linears[0].parameters():
                param.ds_zero_partition_process_group = own_group
            return model

        # One param per subgroup, so no subgroup mixes partition groups.
        _, unclipped_norms = train_with_offload(
            model_with_own_partition_group(),
            get_offload_clip_config(reflow=False, gradient_clipping=0.0, sub_group_size=1), batches[:1])
        gradient_clipping = unclipped_norms[0] * 0.5

        expected = train_with_offload(
            model_with_own_partition_group(),
            get_offload_clip_config(reflow=False, gradient_clipping=gradient_clipping, sub_group_size=1), batches)
        actual = train_with_offload(
            model_with_own_partition_group(),
            get_offload_clip_config(reflow=True, gradient_clipping=gradient_clipping, sub_group_size=1), batches)
        assert_same_training(expected, actual)


def get_variant_config(reflow, variant):
    offload_optimizer = {"device": "cpu", "pin_memory": True}
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_clipping": 0.0,
        "bf16": {
            "enabled": True
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": 1e-3
            }
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": offload_optimizer,
        },
    }
    if variant == "lion":
        config["optimizer"] = {"type": "Lion", "params": {"lr": 1e-4}}
    elif variant == "offload_param":
        config["zero_optimization"]["offload_param"] = {"device": "cpu", "pin_memory": True}
    elif variant == "client_optimizer":
        # The client passes a DeepSpeedCPUAdam instead, which Reflow remaps to ReflowCPUAdam.
        del config["optimizer"]
    if reflow:
        config["zero_optimization"]["reflow"] = {}
    return config


def train_and_collect(model,
                      config,
                      batches,
                      client_optimizer=None,
                      on_initialize=None,
                      state_keys=(),
                      before_step=None):
    """Train ``model`` on ``batches``; collect the losses, the FP32 master and the optimizer state under ``state_keys``.
    ``on_initialize(engine)`` runs after initialize, ``before_step(engine, step)`` between a step's backward and its
    step()."""
    engine, _, _, _ = deepspeed.initialize(model=model,
                                           model_parameters=model.parameters(),
                                           optimizer=client_optimizer,
                                           config=config)
    try:
        if on_initialize is not None:
            on_initialize(engine)
        losses = []
        for step, (inputs, labels) in enumerate(batches):
            loss = engine(inputs, labels)
            engine.backward(loss)
            if before_step is not None:
                before_step(engine, step)
            engine.step()
            losses.append(loss.detach().clone())
        result = {
            "losses": losses,
            "fp32_params": [safe_get_full_fp32_param(param).clone() for param in engine.module.parameters()],
            "skipped_steps": engine.skipped_steps,
            "cpu_optimizer": type(engine.optimizer.optimizer),
            "optimizer": engine.optimizer,  # for the checks on its plan and measurements after training
        }
        for key in state_keys:
            result[key] = [safe_get_full_optimizer_state(param, key).clone() for param in engine.module.parameters()]
        return result
    finally:
        engine.destroy()


@pytest.mark.parametrize("variant", ["lion", "offload_param", "client_optimizer"])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@needs_gpu_accelerator
class TestReflowVariantsMatchZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_matches_zero_offload(self, variant, precision):
        skip_if_reflow_training_unsupported(variant)
        hidden_dim = 16
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        num_steps = 4
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        batches = make_batches(hidden_dim, count=num_steps, dtype=dtype)

        def run(reflow):
            model = copy.deepcopy(initial_model)
            client_optimizer = None
            if variant == "client_optimizer":
                client_optimizer = DeepSpeedCPUAdam(model.parameters(), lr=1e-3)
            config = get_variant_config(reflow, variant)
            if precision == "fp16":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128}
            return train_and_collect(model, config, batches, client_optimizer)

        expected = run(reflow=False)
        actual = run(reflow=True)

        # Without this check, a run that silently fell back to plain ZeRO-Offload would pass every comparison below.
        expected_cpu_optimizer = ReflowCPULion if variant == "lion" else ReflowCPUAdam
        assert issubclass(actual["cpu_optimizer"], expected_cpu_optimizer)
        assert actual["skipped_steps"] == expected["skipped_steps"]
        for step, (want, got) in enumerate(zip(expected["losses"], actual["losses"])):
            assert torch.equal(got, want), f"loss differs at step {step}: {got} vs {want}"
        for index, (want, got) in enumerate(zip(expected["fp32_params"], actual["fp32_params"])):
            assert torch.equal(got, want), f"fp32 param {index} differs"


@pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
@needs_gpu_accelerator
class TestReflowSmallLossScaleMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_fp16_training_matches_zero_offload(self, optimizer_kind):
        skip_if_reflow_training_unsupported(optimizer_kind)
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        batches = make_batches(16, count=4, dtype=torch.float16)

        def run(reflow):
            model = copy.deepcopy(initial_model)
            config = get_variant_config(reflow, optimizer_kind)
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": 0.5}
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            try:
                assert optimizer.loss_scale == 0.5
                losses = []
                for batch in batches:
                    loss = engine(*batch)
                    engine.backward(loss)
                    engine.step()
                    losses.append(loss.detach().clone())
                params = [safe_get_full_fp32_param(param).clone() for param in engine.module.parameters()]
                moments = [
                    safe_get_full_optimizer_state(param, "exp_avg").clone() for param in engine.module.parameters()
                ]
                variances = ([
                    safe_get_full_optimizer_state(param, "exp_avg_sq").clone() for param in engine.module.parameters()
                ] if optimizer_kind == "adam" else [])
                return losses, params, moments, variances, engine.skipped_steps, type(optimizer.optimizer)
            finally:
                engine.destroy()

        expected = run(False)
        actual = run(True)
        assert issubclass(actual[-1], ReflowCPUAdam if optimizer_kind == "adam" else ReflowCPULion)
        assert expected[-2] == actual[-2] == 0
        for expected_group, actual_group in zip(expected[:4], actual[:4]):
            for want, got in zip(expected_group, actual_group):
                assert torch.equal(got, want)


@pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
@needs_gpu_accelerator
class TestReflowMultipleOptimizerGroupsMatchZeroOffload(DistributedTest):
    world_size = 1

    def test_group_hyperparameters_stay_isolated(self, optimizer_kind):
        # Large groups keep bucket workers active long enough to overlap across optimizer groups.
        skip_if_reflow_training_unsupported(optimizer_kind)

        hidden_dim = 2049
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=4)
        batches = make_batches(hidden_dim, count=4)

        def run(reflow):
            model = copy.deepcopy(initial_model)
            first_group = list(model.linears[0].parameters()) + list(model.linears[1].parameters())
            second_group = list(model.linears[2].parameters()) + list(model.linears[3].parameters())
            groups = [{
                "params": first_group,
                "lr": 1e-3,
                "weight_decay": 0.1
            }, {
                "params": second_group,
                "lr": 0.1,
                "weight_decay": 0.0
            }]
            if optimizer_kind == "adam":
                optimizer = DeepSpeedCPUAdam(groups, adamw_mode=True)
            else:
                optimizer = DeepSpeedCPULion(groups)
            config = get_variant_config(reflow, "client_optimizer")
            if reflow:
                config["zero_optimization"]["reflow"]["bucketwise_cores_per_worker"] = 1
            return train_and_collect(model, config, batches, optimizer)

        expected = run(reflow=False)
        actual = run(reflow=True)
        expected_cpu_optimizer = ReflowCPUAdam if optimizer_kind == "adam" else ReflowCPULion
        assert issubclass(actual["cpu_optimizer"], expected_cpu_optimizer)
        for step, (want, got) in enumerate(zip(expected["losses"], actual["losses"])):
            assert torch.equal(got, want), f"loss differs at step {step}: {got} vs {want}"
        for index, (want, got) in enumerate(zip(expected["fp32_params"], actual["fp32_params"])):
            assert torch.equal(got, want), f"fp32 param {index} differs"


def apply_case(config, case, reflow):
    """One training variant of the *MatchesZeroOffload tests, applied to a ZeRO-Offload or a Reflow config."""
    if case == "clipping":
        config["gradient_clipping"] = 0.05
    elif case == "accumulation":
        config["gradient_accumulation_steps"] = 2
    elif case == "autocast":
        config["torch_autocast"] = {"enabled": True, "dtype": "bfloat16"}
    elif case == "fp16":
        config["bf16"] = {"enabled": False}
        config["fp16"] = {"enabled": True, "loss_scale": 0.5}
    elif case == "fp32":
        config["bf16"] = {"enabled": False}
    elif case == "bf16_master":
        config["bf16"]["bf16_master_weights_and_grads"] = True
    elif case == "groups":
        # Two parameter groups with their own hyperparameters, from a client optimizer.
        del config["optimizer"]
    elif case == "fused" and reflow:
        config["zero_optimization"]["reflow"]["persist_ratio"] = 0.5
    return config


def two_group_cpu_adam(model):
    """A client DeepSpeedCPUAdam over two parameter groups with their own learning rate and weight decay."""
    params = list(model.parameters())
    return DeepSpeedCPUAdam([{
        "params": params[:3],
        "lr": 1e-3,
        "weight_decay": 0.1
    }, {
        "params": params[3:],
        "lr": 0.1,
        "weight_decay": 0.0
    }],
                            adamw_mode=True)


def compare_with_zero_offload(initial_model,
                              batches,
                              make_config,
                              make_client_optimizer=None,
                              state_keys=FUSED_STATE_KEYS,
                              **kwargs):
    """Train copies of ``initial_model`` on ``batches`` through ZeRO-Offload and through Reflow, configured by
    ``make_config(reflow)``; returns (expected, actual) as train_and_collect collects them."""
    results = []
    for reflow in (False, True):
        model = copy.deepcopy(initial_model)
        client_optimizer = make_client_optimizer(model) if make_client_optimizer is not None else None
        results.append(
            train_and_collect(model,
                              make_config(reflow),
                              batches,
                              client_optimizer=client_optimizer,
                              state_keys=state_keys,
                              **kwargs))
    return results


@pytest.mark.parametrize("case", ["plain", "clipping", "fused", "accumulation", "autocast", "lion"])
@needs_gpu_accelerator
class TestReflowFP32ModelMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_matches_zero_offload(self, case):
        """FP32 parameters: the gradients reach the CPU in FP32 and the Ready output is FP32, through the same
        kernels. Plain, clipped (the final pass), fused commits, gradient accumulation, torch_autocast and Lion."""
        optimizer_kind = "lion" if case == "lion" else "adam"
        skip_if_reflow_training_unsupported(optimizer_kind)
        hidden_dim = 64
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        batches = make_batches(hidden_dim, count=8 if case == "accumulation" else 4, dtype=torch.float32)

        def make_config(reflow):
            config = apply_case(get_variant_config(reflow, optimizer_kind), "fp32", reflow)
            return apply_case(config, case, reflow)

        expected, actual = compare_with_zero_offload(initial_model,
                                                     batches,
                                                     make_config,
                                                     state_keys=("exp_avg", ) if case == "lion" else FUSED_STATE_KEYS)
        expected_cpu_optimizer = ReflowCPULion if case == "lion" else ReflowCPUAdam
        assert issubclass(actual["cpu_optimizer"], expected_cpu_optimizer)
        assert all(param.dtype == torch.float32 for param in actual["fp32_params"])
        if case == "fused":
            assert any(start is not None for start in actual["optimizer"]._reflow_fused_from)
        keys = ("losses", "fp32_params", "exp_avg") if case == "lion" else None
        assert_collected_equal(expected, actual, keys=keys)


@pytest.mark.parametrize("case", ["bf16_master", "bf16_master_clipping", "bf16_states", "fp16_master"])
@needs_gpu_accelerator
class TestReflowLowPrecisionMasterMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_matches_zero_offload(self, case):
        """The weights are their own low-precision master, with FP32 or BF16 moments: the kernels read the master
        of the gradient dtype and round it on the store as ZeRO-Offload's CPU optimizer does. Such a run keeps
        every element on Persist, so a clipped step stays a rerun inside step() and nothing is rolled back.
        ZeRO-Offload takes a low-precision master with CPU Adam only, so Lion is not among the cases."""
        skip_if_reflow_training_unsupported("adam")
        if case == "fp16_master" and not get_accelerator().is_fp16_supported():
            pytest.skip("the accelerator does not support FP16")
        hidden_dim = 64
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        dtype = torch.float16 if case == "fp16_master" else torch.bfloat16
        batches = make_batches(hidden_dim, count=4, dtype=dtype)

        def make_config(reflow):
            config = get_variant_config(reflow, "adam")
            if case == "fp16_master":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128, "fp16_master_weights_and_grads": True}
            else:
                config["bf16"] = {
                    "enabled": True,
                    "bf16_master_weights_and_grads": True,
                    "bf16_optimizer_states": case == "bf16_states"
                }
            if case == "bf16_master_clipping":
                config["gradient_clipping"] = 0.05
            return config

        expected, actual = compare_with_zero_offload(initial_model, batches, make_config)
        assert issubclass(actual["cpu_optimizer"], ReflowCPUAdam)
        assert all(param.dtype == dtype for param in actual["fp32_params"])
        # The hp-param API gathers the moments in the master dtype; the CPU optimizer keeps them as configured.
        state_dtype = torch.bfloat16 if case == "bf16_states" else torch.float32
        moments = actual["optimizer"].optimizer.state.values()
        assert {state["exp_avg"].dtype for state in moments if "exp_avg" in state} == {state_dtype}
        assert not actual["optimizer"]._reflow_fused_enabled
        if case == "bf16_master_clipping":
            # ZeRO-Offload clips the BF16 gradient in place, rounding the scaled gradient to BF16; Reflow applies the
            # clip factor in FP32 inside the kernel, so the two agree within the master's rounding.
            tolerance = (2e-2, 2e-3)
            assert_collected_close(expected, actual,
                                   {key: tolerance
                                    for key in ("losses", "fp32_params", *FUSED_STATE_KEYS)})
        else:
            assert_collected_equal(expected, actual)


def get_partial_offload_config(reflow, ratio, case="plain"):
    """offload_optimizer.ratio over several sub-groups: hidden 64 and nlayers 4 split at sub_group_size 2000 into
    five sub-groups on one rank as on two, of which the lowest int((1 - ratio) * 5) stay on the device."""
    config = get_variant_config(reflow, "adam")
    config["optimizer"]["params"]["lr"] = 0.1
    config["zero_optimization"]["sub_group_size"] = 2000
    config["zero_optimization"]["offload_optimizer"]["ratio"] = ratio
    return apply_case(config, case, reflow)


PARTIAL_OFFLOAD_CASES = [(0.5, "plain"), (0.5, "clipping"), (0.5, "accumulation"), (0.5, "fused"), (0.25, "fused"),
                         (0.5, "fp16"), (0.5, "fp32"), (0.5, "bf16_master"), (0.5, "groups"), (0.0, "plain")]


@pytest.mark.parametrize("ratio, case",
                         PARTIAL_OFFLOAD_CASES,
                         ids=[f"{case}-{ratio}" for ratio, case in PARTIAL_OFFLOAD_CASES])
@needs_gpu_accelerator
class TestReflowPartialOffloadMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_matches_zero_offload(self, ratio, case):
        """offload_optimizer.ratio below 1: the lowest sub-groups stay on the device, where torch Adam steps them
        inside step() from a gradient slot on the device, as ZeRO-Offload does; Ready and Persist cover the CPU
        sub-groups, and the Persist shares count their elements only."""
        skip_if_reflow_training_unsupported()
        if case == "fp16" and not get_accelerator().is_fp16_supported():
            pytest.skip("the accelerator does not support FP16")
        hidden_dim = 64
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=4)
        dtype = {"fp16": torch.float16, "fp32": torch.float32}.get(case, torch.bfloat16)
        batches = make_batches(hidden_dim, count=8 if case == "accumulation" else 4, dtype=dtype)
        expected, actual = compare_with_zero_offload(
            initial_model,
            batches,
            lambda reflow: get_partial_offload_config(reflow, ratio, case),
            make_client_optimizer=two_group_cpu_adam if case == "groups" else None)
        assert issubclass(actual["cpu_optimizer"], ReflowCPUAdam)
        optimizer = actual["optimizer"]
        num_sub_groups = len(optimizer.fp16_groups)
        on_device = set(range(int((1 - ratio) * num_sub_groups)))
        assert 0 < len(on_device) <= num_sub_groups
        assert set(optimizer._reflow_device_sub_groups) == on_device
        assert {i for i, device in optimizer.subgroup_to_device.items() if device != "cpu"} == on_device
        assert list(optimizer._reflow_ready_sub_groups) == sorted(set(range(num_sub_groups)) - on_device)
        assert all(optimizer.fp32_partitioned_groups_flat[i].device.type != "cpu" for i in on_device)
        # The Persist shares count the CPU elements only, and the CPU optimizer holds no state of a device sub-group.
        counts = optimizer._reflow_fusable_counts
        assert all(counts[i] == 0 for i in on_device)
        assert all(counts[i] == optimizer.fp32_partitioned_groups_flat[i].numel()
                   for i in optimizer._reflow_ready_sub_groups)
        assert all(optimizer._reflow_fused_from[i] is None for i in on_device)
        if case == "fused":
            assert any(optimizer._reflow_fused_from[i] is not None for i in optimizer._reflow_ready_sub_groups)
        device_masters = {id(optimizer.fp32_partitioned_groups_flat[i]) for i in on_device}
        assert not device_masters & set(map(id, optimizer.optimizer.state))
        assert set(map(id, optimizer.backup_optimizer.state)) == device_masters
        assert_collected_equal(expected, actual)


@pytest.mark.parametrize("rejected", ["lion", "bias_correction"])
@needs_gpu_accelerator
class TestReflowPartialOffloadRejections(DistributedTest):
    world_size = 1

    def test_rejected_at_initialize(self, rejected):
        """ZeRO-Offload steps the device sub-groups with torch Adam, which always applies bias correction; so does
        Reflow."""
        skip_if_reflow_training_unsupported(rejected if rejected == "lion" else "adam")
        config = get_partial_offload_config(True, 0.5)
        if rejected == "lion":
            config["optimizer"] = {"type": "Lion", "params": {"lr": 1e-4}}
            match = "Adam/AdamW only, not ReflowCPULion"
        else:
            config["optimizer"]["params"]["bias_correction"] = False
            match = "bias_correction"
        model = SimpleModel(hidden_dim=64, nlayers=4)
        with pytest.raises(ValueError, match=match):
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)


@pytest.mark.parametrize("gradient_clipping, persist_ratio", [(0.0, 1.0), (0.0, 0.5), (1.0, 1.0)])
@needs_gpu_accelerator
class TestReflowHyperparametersChangedBetweenBackwardAndStep(DistributedTest):
    world_size = [1, 2]

    def test_step_recomputes_with_the_new_values(self, gradient_clipping, persist_ratio):
        """A schedule applied after backward and before step(): ZeRO-Offload reads the new values inside step(),
        Reflow's previews used the old ones, so step() has to compute every range again with the new values."""
        skip_if_reflow_training_unsupported("adam")
        hidden_dim = 1024
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        batches = make_batches(hidden_dim, count=4)
        discards = []

        def make_config(reflow):
            config = get_offload_clip_config(reflow, gradient_clipping)
            # Several reduce buckets per layer, so Ready previews run during backward on every rank.
            config["zero_optimization"]["reduce_bucket_size"] = 200000
            if reflow:
                config["zero_optimization"]["reflow"]["persist_ratio"] = persist_ratio
            return config

        def count_discards(engine):
            # The steps whose previews step() discarded for changed hyperparameters.
            if isinstance(engine.optimizer, ReflowOptimizer_Stage3):
                discard = engine.optimizer._reflow_discard_hyperparams_previews
                engine.optimizer._reflow_discard_hyperparams_previews = lambda changed: (discards.append(changed),
                                                                                         discard(changed))[1]

        def change_schedule(engine, step):
            if isinstance(engine.optimizer, ReflowOptimizer_Stage3):
                # The last bucket's Ready is built on the enqueue thread; make sure every preview of this step saw
                # the old values before the schedule changes them.
                engine.optimizer._bucketwise_drain_enq_executor()
            for group in engine.optimizer.param_groups:
                group["lr"] = 0.1 * 0.5**(step + 1)
                group["weight_decay"] = 0.01 * (step + 1)

        expected, actual = compare_with_zero_offload(initial_model,
                                                     batches,
                                                     make_config,
                                                     on_initialize=count_discards,
                                                     before_step=change_schedule)
        # Every step changed the values after its backward, and fused commits ran when the share asked for them.
        assert len(discards) == len(batches)
        fused = any(start is not None for start in actual["optimizer"]._reflow_fused_from)
        assert fused == (persist_ratio < 1.0)
        if fused:
            # Rolling back the commits made with the old values is exact to rounding, not bit for bit.
            tolerance = (1e-5, 1e-6)
            assert_collected_close(expected, actual, {
                "losses": (1e-3, 1e-3),
                "fp32_params": tolerance,
                "exp_avg": tolerance,
                "exp_avg_sq": tolerance
            })
        else:
            assert_collected_equal(expected, actual)


@needs_gpu_accelerator
class TestReflowSharedOptimizerWorker(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("optimizer_kind, dtype, clip", [("adam", torch.bfloat16, 0.01),
                                                             ("lion", torch.float16, 0.)])
    def test_training_across_h2d_chunk_boundaries(self, optimizer_kind, dtype, clip):
        skip_if_reflow_training_unsupported(optimizer_kind)
        torch.manual_seed(1234)
        # A single weight is larger than one 1 MiB transfer. Later forwards consume both pieces.
        model = SimpleModel(hidden_dim=768, nlayers=2)
        batches = make_batches(768, count=4, dtype=dtype)

        state_keys = ("exp_avg", "exp_avg_sq") if optimizer_kind == "adam" else ("exp_avg", )

        def run(reflow):
            config = get_variant_config(reflow, optimizer_kind)
            config["gradient_clipping"] = clip
            if dtype == torch.float16:
                config["bf16"]["enabled"] = False
                config["fp16"] = {"enabled": True, "loss_scale": 16}
            if reflow:
                config["zero_optimization"]["reflow"]["h2d_chunk_size_mib"] = 1
            return train_and_collect(copy.deepcopy(model), config, batches, state_keys=state_keys)

        expected, actual = run(False), run(True)
        assert expected["skipped_steps"] == actual["skipped_steps"] == 0
        for key in ("losses", "fp32_params", *state_keys):
            for want, got in zip(expected[key], actual[key]):
                assert torch.equal(want, got)

    def test_failed_ready_restores_cpu_partition(self):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = torch.nn.Linear(16, 16, bias=False)
        config = get_variant_config(True, "offload_param")
        config["gradient_clipping"] = 0.
        config["optimizer"]["params"]["lr"] = 0.25
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            partition = model.weight.ds_tensor
            expected = partition.clone()
            inputs = torch.randn(2, 16, dtype=torch.bfloat16, device=engine.device)
            native = optimizer.optimizer.ds_opt_adam
            ready = native.reflow_adam_update_params_halfgrad

            def fail_after_write(*args):
                ready(*args)
                raise RuntimeError("injected failure after CPU Ready store")

            with patch.object(native, "reflow_adam_update_params_halfgrad", fail_after_write):
                engine.backward(engine(inputs).sum())
                with pytest.raises(RuntimeError, match="injected failure after CPU Ready store"):
                    engine.step()
            assert torch.equal(partition, expected)
        finally:
            engine.destroy()

    @pytest.mark.parametrize("chained", [False, True])
    def test_state_committing_work_finishes_after_cancel(self, chained):
        # A fused Ready that is cancelled still publishes every range: a partial commit could not be told
        # apart from a complete one. A params-only Ready stays cancellable.
        skip_if_reflow_training_unsupported()
        accelerator = get_accelerator()
        if accelerator.device_name() != "cuda":
            pytest.skip("requires CUDA Ready transfers")
        torch.manual_seed(8719)
        model = SimpleModel(hidden_dim=16)
        config = get_variant_config(True, "adam")
        engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            cpu_opt = opt.optimizer
            native = cpu_opt.ds_opt_adam
            stream = accelerator.Stream()
            size, chunk = 262151, 65536
            master, grad, momentum, variance = fused_kernel_inputs(size, torch.bfloat16)
            args = (cpu_opt.opt_id, 1, 0.1, 0.8, 0.99, 1e-8, 0.01, True)
            expected = [tensor.clone() for tensor in (master, momentum, variance)]
            reference = torch.empty(size, dtype=torch.bfloat16)
            native.reflow_adam_fused_step_halfgrad(*args, expected[0], grad, expected[1], expected[2], reference, 0.5,
                                                   False, native.CommitLog(), 0)

            destinations = [torch.full((size, ), -77, device=engine.device, dtype=torch.bfloat16) for _ in range(2)]
            source = torch.empty(size, dtype=torch.bfloat16, pin_memory=True)
            log = native.CommitLog()
            fused = native.ReadyWork(destinations[0], stream, chunk, True)
            native.reflow_adam_fused_step_halfgrad(*args, master, grad, momentum, variance, source, 0.5, False, log, 0,
                                                   fused, 0)
            plain = native.ReadyWork(destinations[1], stream, chunk)
            plain_source = torch.empty(size, dtype=torch.bfloat16, pin_memory=True)
            native.reflow_adam_update_params_halfgrad(*args, master.clone(), grad, momentum.clone(), variance.clone(),
                                                      plain_source, 0.5, False, False, plain, 0)
            stream.wait_stream(accelerator.current_stream())
            if chained:
                # Once a successor has been taken, cancelling its params-only head must not
                # leave the slower writers' portion of a fused commit unfinished.
                def take_next():
                    plain.cancel()
                    return next(pending, None)

                pending = iter([fused])
                plain.run(take_next)
            else:
                for job in (fused, plain):
                    job.cancel()
                    job.run(lambda: None)
            stream.synchronize()
            assert torch.equal(destinations[0].cpu(), reference)
            for got, want in zip((master, momentum, variance), expected):
                assert torch.equal(got, want)
            assert log.spans() == [(0, size)]
            if not chained:
                assert (destinations[1].cpu() == -77).all()
        finally:
            engine.destroy()

    @pytest.mark.parametrize("optimizer_kind,dtype", [("adam", torch.bfloat16), ("lion", torch.float16)])
    @pytest.mark.parametrize("outcome", ["complete", "cancel", "failure"])
    def test_team_publishes_only_finished_ranges(self, optimizer_kind, dtype, outcome):
        # The next Ready can have different scalars and an unrelated destination. Each DMA
        # must see every writer's data and leave gaps and a cancelled successor untouched.
        skip_if_reflow_training_unsupported(optimizer_kind)
        accelerator = get_accelerator()
        if accelerator.device_name() != "cuda":
            pytest.skip("requires CUDA Ready transfers")
        torch.manual_seed(8719)
        model = SimpleModel(hidden_dim=16)
        config = get_variant_config(True, optimizer_kind)
        engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            cpu_opt = opt.optimizer
            native = cpu_opt.ds_opt_adam if optimizer_kind == "adam" else cpu_opt.ds_opt_lion
            update = getattr(native, f"reflow_{optimizer_kind}_update_params_halfgrad")
            stream = accelerator.Stream()
            size, chunk = 262151, 65536
            master, grad, momentum, variance = fused_kernel_inputs(size, dtype)
            jobs, destinations, expected = [], [], []
            for step, start in enumerate((0, 5, 16), 1):
                dst = torch.full((size + 32, ), -77, device=engine.device, dtype=dtype)
                source = torch.empty(size + 32, dtype=dtype, pin_memory=True)[start:start + size]
                reference = torch.empty_like(source, pin_memory=False)
                job = native.ReadyWork(dst, stream, chunk)
                args = [cpu_opt.opt_id, step, 0.1 / step, 0.8, 0.99]
                if optimizer_kind == "adam":
                    args.extend((1e-8, 0.01, True, master, grad, momentum, variance))
                else:
                    args.extend((0.01, master, grad, momentum))
                flags = [0.5 * step, False]
                if optimizer_kind == "adam":
                    flags.append(step == 2)
                update(*args, reference, *flags)
                update(*args, source, *flags, job, start)
                want = torch.full((size + 32, ), -77, dtype=dtype)
                want[start:start + size].copy_(reference)
                jobs.append(job)
                destinations.append(dst)
                expected.append(want)

            stream.wait_stream(accelerator.current_stream())

            def next_job():
                nonlocal admissions
                admissions += 1
                if admissions == 1:
                    return jobs[1]
                if outcome == "failure":
                    raise RuntimeError("injected Ready admission failure")
                if outcome == "cancel":
                    jobs[0].cancel()
                    return jobs[2]
                return None

            admissions = 0
            if outcome == "failure":
                with pytest.raises(RuntimeError, match="injected Ready admission failure"):
                    jobs[0].run(next_job)
            else:
                jobs[0].run(next_job)
            if outcome == "failure":
                assert admissions == 2  # A failed admission must be propagated exactly once.
            stream.synchronize()
            for dst, want, start in zip(destinations[:2], expected[:2], (0, 5)):
                got = dst.cpu()
                if outcome == "complete":
                    assert torch.equal(got, want)
                else:
                    assert (got[:start] == -77).all() and (got[start + size:] == -77).all()
                    for offset in range(start, start + size, chunk):
                        end = min(offset + chunk, start + size)
                        actual = got[offset:end]
                        assert torch.equal(actual, want[offset:end]) or (actual == -77).all()
            assert (destinations[2].cpu() == -77).all()
        finally:
            engine.destroy()

    @pytest.mark.parametrize("optimizer_kind,dtype", [("adam", torch.bfloat16), ("lion", torch.float16)])
    def test_team_gates_each_range_on_its_own_copy_event(self, optimizer_kind, dtype):
        skip_if_reflow_training_unsupported(optimizer_kind)
        accelerator = get_accelerator()
        if accelerator.device_name() != "cuda":
            pytest.skip("requires CUDA Ready transfers")
        torch.manual_seed(8720)
        model = SimpleModel(hidden_dim=16)
        config = get_variant_config(True, optimizer_kind)
        engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            cpu_opt = opt.optimizer
            native = cpu_opt.ds_opt_adam if optimizer_kind == "adam" else cpu_opt.ds_opt_lion
            update = getattr(native, f"reflow_{optimizer_kind}_update_params_halfgrad")
            h2d_stream, copy_stream = accelerator.Stream(), accelerator.Stream()
            size, chunk = 262151, 65536
            master, grad, momentum, variance = fused_kernel_inputs(size, dtype)
            jobs, destinations, expected = [], [], []
            # Only the second range of the second job needs this copy. Publishing the entire
            # job when its first range is ready would read the stale gradient.
            device_grad = grad.to(engine.device)
            delayed_grad = torch.zeros_like(grad, pin_memory=True)
            early = native.ReadyEvent(copy_stream)
            early.record(copy_stream)
            early.synchronize()
            late = native.ReadyEvent(copy_stream)
            for step, start in enumerate((0, 5), 1):
                length = 2 * size if step == 2 else size
                dst = torch.full((length + 32, ), -77, device=engine.device, dtype=dtype)
                source = torch.empty(size + 32, dtype=dtype, pin_memory=True)[start:start + size]
                reference = torch.empty_like(source, pin_memory=False)
                job = native.ReadyWork(dst, h2d_stream, chunk)
                args = [cpu_opt.opt_id, step, 0.1 / step, 0.8, 0.99]
                moments = [momentum]
                flags = [0.5 * step, False]
                if optimizer_kind == "adam":
                    args.extend((1e-8, 0.01, True))
                    moments.append(variance)
                    flags.append(step == 2)
                else:
                    args.append(0.01)
                update(*args, master, grad, *moments, reference, *flags)
                update(*args, master, grad, *moments, source, *flags, job, start, early)
                want = torch.full((length + 32, ), -77, dtype=dtype)
                want[start:start + size].copy_(reference)
                if step == 2:
                    second = torch.empty_like(source, pin_memory=True)
                    update(*args, master, delayed_grad, *moments, second, *flags, job, start + size, late)
                    want[start + size:start + length].copy_(reference)
                jobs.append(job)
                destinations.append(dst)
                expected.append(want)
            # The destinations are filled on the compute stream; the writers copy on the H2D stream.
            h2d_stream.wait_stream(accelerator.current_stream())
            copy_stream.wait_stream(accelerator.current_stream())
            with accelerator.stream(copy_stream):
                torch.cuda._sleep(2_000_000_000)  #ignore-cuda
                delayed_grad.copy_(device_grad, non_blocking=True)
                late.record(copy_stream)
            assert not late.query()
            pending = iter(jobs)
            next(pending).run(lambda: next(pending, None))
            h2d_stream.synchronize()
            for dst, want in zip(destinations, expected):
                assert torch.equal(dst.cpu(), want)
        finally:
            engine.destroy()

    def test_cancelled_chunk_keeps_prior_h2d_and_range_gaps(self):
        # Cancellation can happen after a prefix has reached the copy stream but before
        # the rest is ready. The returned event must still protect that prefix's source.
        skip_if_reflow_training_unsupported()
        config = get_variant_config(True, "adam")
        config["zero_optimization"]["reflow"]["h2d_chunk_size_mib"] = 1
        model = SimpleModel(hidden_dim=16)
        engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        event = None
        try:
            chunk = (1 << 20) // 2
            ranges = [(3, chunk + 11), (chunk + 32, chunk + 7)]
            host = torch.zeros(2 * chunk + 64, dtype=torch.bfloat16, pin_memory=True)
            device = torch.full_like(host, -1, device=engine.device)
            opt._bucketwise_h2d_stream.wait_stream(get_accelerator().current_stream())
            prepared = []

            def prepare(offset, size, source):
                prepared.append((offset, size))
                source.fill_(len(prepared))
                return len(prepared) < 4

            event = opt._copy_ready_ranges(device, host, ranges, prepare=prepare)
            assert event is not None
            assert prepared == [(3, chunk), (3 + chunk, 11), (chunk + 32, chunk), (2 * chunk + 32, 7)]
            expected = torch.full_like(host, -1)
            expected[3:chunk + 3] = 1
            expected[chunk + 3:chunk + 14] = 2
            expected[chunk + 32:2 * chunk + 32] = 3
        finally:
            unpin = get_accelerator().unpin_memory

            def unpin_after_copy(buffer):
                if event is not None:
                    assert event.query(), "teardown released pinned memory before the last Ready copy completed"
                return unpin(buffer)

            with patch.object(get_accelerator(), "unpin_memory", unpin_after_copy):
                engine.destroy()
        assert torch.equal(device.cpu(), expected)

    @pytest.mark.parametrize("invalid", [False, True])
    def test_norm_progresses_while_ready_is_running(self, invalid):
        # A running preview must allow the clipping/overflow decision to proceed, yet its
        # late weight publication must never overwrite the clipped or restored weights.
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=16, nlayers=4)
        batches = make_batches(16, count=3)

        def run(reflow):
            config = get_offload_clip_config(reflow, gradient_clipping=0.01, sub_group_size=512)
            config["zero_optimization"]["reduce_bucket_size"] = 128
            net = copy.deepcopy(model)
            engine, opt, _, _ = deepspeed.initialize(model=net, model_parameters=net.parameters(), config=config)
            snapshots = []
            try:
                for index, (inputs, labels) in enumerate(batches):
                    loss = engine(inputs, labels)
                    if index == 1 and invalid:
                        loss = loss * float("inf")
                    if reflow and index == 1:
                        native = opt.optimizer.ds_opt_adam
                        ready = native.reflow_adam_update_params_halfgrad
                        started, norm_finished = threading.Event(), threading.Event()

                        def delayed_ready(*args):
                            started.set()
                            if not norm_finished.wait(10):
                                norm_finished.set()
                                raise RuntimeError("gradient norm waited for a running Ready")
                            return ready(*args)

                        def observe_norm(*args):
                            norm = combine_grad_norm_groups(*args)
                            norm_finished.set()
                            return norm

                        with patch.object(native, "reflow_adam_update_params_halfgrad", delayed_ready), \
                                patch("deepspeed.runtime.reflow.reflow_stage3.combine_grad_norm_groups", observe_norm):
                            engine.backward(loss)
                            assert started.wait(10)
                            engine.step()
                    else:
                        engine.backward(loss)
                        engine.step()
                    for param in net.parameters():
                        snapshots.extend([
                            param.ds_tensor.detach().clone(),
                            safe_get_full_fp32_param(param).clone(),
                            safe_get_full_optimizer_state(param, "exp_avg").clone(),
                            safe_get_full_optimizer_state(param, "exp_avg_sq").clone(),
                        ])
                steps = [int(opt.optimizer.state[p]["step"]) for p in opt.fp32_partitioned_groups_flat]
                return snapshots, steps, engine.skipped_steps
            finally:
                engine.destroy()

        expected, expected_steps, expected_skips = run(False)
        actual, steps, skips = run(True)
        assert steps == expected_steps and skips == expected_skips == int(invalid)
        for want, got in zip(expected, actual):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    @pytest.mark.parametrize("disjoint_teams", [False, True])
    def test_delayed_commit(self, disjoint_teams):
        # Same-core Ready must wait for Persist. A Ready on disjoint CPUs with a
        # committed master must be able to finish while a later subgroup is stalled.
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=512, nlayers=3)
        batches = make_batches(512, count=3)
        config = get_variant_config(False, "adam")
        config["zero_optimization"].update(sub_group_size=262144, reduce_bucket_size=262144)
        expected = train_and_collect(copy.deepcopy(model), config, batches)
        cpus, _ = available_physical_cpus()
        if disjoint_teams and len(cpus) < 4:
            pytest.skip("requires a main CPU and three optimizer CPU teams")
        config["zero_optimization"]["reflow"] = {
            "main_thread_cores": 1,
            "bucketwise_cores_per_worker": 1,
            "state_update_cores": 1,
            "state_update_backward_cores": 1,
        }
        last_commit_cpus, conflicting_cpus = set(), set()
        started, disjoint_ready, release = threading.Event(), threading.Event(), threading.Event()
        workers = {"params": set(), "state": set()}
        engine = None
        try:
            os.sched_setaffinity(0, sorted(cpus)[:4 if disjoint_teams else 1])
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            native = optimizer.optimizer.ds_opt_adam
            ready, persist = native.reflow_adam_update_params_halfgrad, native.reflow_adam_update_state_halfgrad
            last_master = optimizer.fp32_partitioned_groups_flat[0].data_ptr()

            def record_ready(*args, **kwargs):
                workers["params"].add(threading.get_native_id())
                if started.is_set() and not release.is_set():
                    mask = os.sched_getaffinity(0)
                    conflicting_cpus.update(mask & last_commit_cpus)
                    if mask.isdisjoint(last_commit_cpus):
                        disjoint_ready.set()
                return ready(*args, **kwargs)

            def delay_last_commit(*args, **kwargs):
                workers["state"].add(threading.get_native_id())
                if args[8].data_ptr() == last_master and not started.is_set():
                    last_commit_cpus.update(os.sched_getaffinity(0))
                    started.set()
                    assert release.wait(30), "next backward did not finish with Persist outstanding"
                return persist(*args, **kwargs)

            with patch.object(native, "reflow_adam_update_params_halfgrad", record_ready), \
                    patch.object(native, "reflow_adam_update_state_halfgrad", delay_last_commit):
                for step, batch in enumerate(batches):
                    if step == 1:
                        assert started.wait(30)
                    loss = engine(*batch)
                    engine.backward(loss)
                    if step == 1:
                        if disjoint_teams:
                            assert disjoint_ready.wait(20), "independent Ready was blocked by the later subgroup"
                        release.set()
                    engine.step()
                    assert torch.equal(loss.detach(), expected["losses"][step])
                for param, want in zip(model.parameters(), expected["fp32_params"]):
                    assert torch.equal(safe_get_full_fp32_param(param), want)
                assert not conflicting_cpus
                if not disjoint_teams:
                    assert workers["params"] == workers["state"]
                    assert len(workers["state"]) == 1
        finally:
            release.set()
            if engine is not None:
                engine.destroy()
            os.sched_setaffinity(0, cpus)


@pytest.mark.parametrize("worker_affinity", ["task", "thread"])
@pytest.mark.parametrize("worker_type", ["logical", "physical"])
@needs_gpu_accelerator
class TestReflowCPUPlacementMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_training_and_cpu_placement(self, worker_affinity, worker_type):
        # Catch skipped masks from double round-robin selection, changing masks in thread mode,
        # SMT overlap with the pinned main core, and leaked affinity after engine.destroy().
        skip_if_reflow_training_unsupported()
        # Use launcher-style affinity so coverage doesn't depend on which NUMA nodes the GPUs span.
        # Two worker cores per rank keep every mask reachable even in this short training run.
        original_cpus, groups = available_physical_cpus()
        available = [None] * dist.get_world_size()
        dist.all_gather_object(available, groups)
        reserved = set()
        for rank, candidates in enumerate(available):
            selected = [group for group in candidates if not reserved.intersection(group)][:3]
            if len(selected) < 3:
                pytest.skip("requires three distinct physical cores per rank")
            for group in selected:
                reserved.update(cpu_siblings(group[0]))
            if rank == dist.get_rank():
                rank_groups = selected
        rank_cpus = {cpu for group in rank_groups for cpu in group}
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=1024, nlayers=4)
        batches = make_batches(1024, count=8)
        expected = train_and_collect(copy.deepcopy(initial_model), get_variant_config(False, "adam"), batches)
        config = get_variant_config(True, "adam")
        config["zero_optimization"]["sub_group_size"] = 1_000_000
        config["zero_optimization"]["reflow"] = {
            "main_thread_cores": 1,
            "main_thread_core_type": "physical",
            "worker_core_type": worker_type,
            "bucketwise_cores_per_worker": 1,
            "bucketwise_worker_affinity": worker_affinity,
            "state_update_cores": 2,
            "state_update_backward_cores": 3,
        }
        param_masks = {}
        state_masks = set()
        pinned_cpus = set()
        originals = {}
        native = None

        def observe(engine):
            nonlocal native
            pinned_cpus.update(os.sched_getaffinity(0))
            native = engine.optimizer.optimizer.ds_opt_adam
            for phase in ("params", "state"):
                name = f"reflow_adam_update_{phase}_halfgrad"
                original = getattr(native, name)
                originals[name] = original

                def recorded(*args, _phase=phase, _original=original, **kwargs):
                    mask = frozenset(os.sched_getaffinity(0))
                    if _phase == "params":
                        param_masks.setdefault(threading.get_native_id(), set()).add(mask)
                    else:
                        state_masks.add(mask)
                    return _original(*args, **kwargs)

                setattr(native, name, recorded)

        try:
            os.sched_setaffinity(0, rank_cpus)
            actual = train_and_collect(copy.deepcopy(initial_model), config, batches, on_initialize=observe)
            assert set(os.sched_getaffinity(0)) == rank_cpus
        finally:
            os.sched_setaffinity(0, original_cpus)
            if native is not None:
                for name, original in originals.items():
                    setattr(native, name, original)
        main_keys = {cpu_siblings(cpu) for cpu in pinned_cpus}
        assert len(main_keys) == 1
        assert pinned_cpus == set().union(*main_keys) & rank_cpus
        all_masks = set().union(*param_masks.values())
        used_cpus = set().union(*all_masks)
        assert all_masks and all(len(mask) == 1 for mask in all_masks)
        for mask in all_masks | state_masks:
            assert mask <= rank_cpus - pinned_cpus
            assert {cpu_siblings(cpu) for cpu in mask}.isdisjoint(main_keys)
            if worker_type == "physical":
                assert len(mask) == len({cpu_siblings(cpu) for cpu in mask})
        assert state_masks
        assert all(len(mask) <= 3 for mask in state_masks)
        if worker_affinity == "thread":
            assert all(len(masks) == 1 for masks in param_masks.values())
        if worker_affinity == "task":
            remaining = rank_cpus - pinned_cpus
            if worker_type == "physical":
                remaining = {min(group) for group in rank_groups if not pinned_cpus.intersection(group)}
            assert used_cpus == remaining
        for want, got in zip(expected["losses"], actual["losses"]):
            assert torch.equal(got, want)
        for want, got in zip(expected["fp32_params"], actual["fp32_params"]):
            assert torch.equal(got, want)


@pytest.mark.parametrize(
    "rank_affinity", ["shared", "launcher", "partial", "insufficient", "small_shared", "one_cpu", "oversubscribed"])
@needs_gpu_accelerator
class TestReflowRankCoreBinding(DistributedTest):
    world_size = 2

    def test_rank_main_and_worker_cpus_are_disjoint(self, rank_affinity):
        # A shared container cpuset must be split, while launcher-assigned rank cpus must be retained.
        skip_if_reflow_training_unsupported()
        if not hasattr(os, "sched_getaffinity"):
            pytest.skip("requires Linux CPU affinity")
        original = set(os.sched_getaffinity(0))
        available = [None] * dist.get_world_size()
        dist.all_gather_object(available, sorted(original))
        shared = sorted(set.intersection(*(set(cpus) for cpus in available)))
        if len(shared) < 16:
            pytest.skip("requires at least 16 CPUs available to both ranks")
        shared = shared[:16]
        rank = dist.get_rank()
        rank_cpus = set(shared[rank * 8:(rank + 1) * 8])
        if rank_affinity == "shared":
            input_cpus = set(shared)
        elif rank_affinity == "partial":
            input_cpus = set(shared[:12] if rank == 0 else shared[4:])
        elif rank_affinity == "insufficient":
            input_cpus = set(shared[rank * 3:(rank + 1) * 3])
            rank_cpus = input_cpus
        elif rank_affinity == "small_shared":
            input_cpus = set(shared[:4])
            rank_cpus = set(shared[rank * 2:(rank + 1) * 2])
        elif rank_affinity == "one_cpu":
            input_cpus = {shared[rank]}
            rank_cpus = input_cpus
        elif rank_affinity == "oversubscribed":
            input_cpus = {shared[0]}
            rank_cpus = input_cpus
        else:
            input_cpus = rank_cpus
        engine = None
        native = None
        originals = {}
        worker_masks = []
        state_masks = []
        try:
            os.sched_setaffinity(0, input_cpus)
            torch.manual_seed(1234)
            model = SimpleModel(hidden_dim=16, nlayers=2)
            config = get_variant_config(reflow=True, variant="adam")
            config["zero_optimization"]["reduce_bucket_size"] = 1_000_000
            if rank_affinity == "partial":
                with pytest.raises(ValueError, match="partially overlapping rank CPU affinities"):
                    deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
                return
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            main_cpus = set(os.sched_getaffinity(0))
            native = optimizer.optimizer.ds_opt_adam
            for phase in ("params", "state"):
                name = f"reflow_adam_update_{phase}_halfgrad"
                originals[name] = getattr(native, name)

                def recorded(*args, _phase=phase, _original=originals[name], **kwargs):
                    mask = set(os.sched_getaffinity(0))
                    if _phase == "params":
                        worker_masks.append(mask)
                    else:
                        state_masks.append(mask)
                    return _original(*args, **kwargs)

                setattr(native, name, recorded)
            batches = make_batches(16, count=2)
            for inputs, labels in batches:
                loss = engine(inputs, labels)
                engine.backward(loss)
                engine.step()
            optimizer.state_dict()
            expected_main = set(sorted(rank_cpus)[:min(3, max(1, len(rank_cpus) - 1))])
            expected_workers = rank_cpus - expected_main or rank_cpus
            assert main_cpus == expected_main
            assert worker_masks
            assert all(mask == expected_workers for mask in worker_masks)
            assert state_masks
            assert all(mask == expected_workers for mask in state_masks)
            placements = [None] * dist.get_world_size()
            dist.all_gather_object(placements, (main_cpus, rank_cpus))
            if rank_affinity == "oversubscribed":
                assert placements[0][1] == placements[1][1]
            else:
                assert placements[0][1].isdisjoint(placements[1][1])
            assert all(main <= cpus for main, cpus in placements)
        finally:
            if native is not None:
                for name, original_fn in originals.items():
                    setattr(native, name, original_fn)
            if engine is not None:
                engine.destroy()
            restored_cpus = set(os.sched_getaffinity(0))
            os.sched_setaffinity(0, original)
            if engine is not None:
                assert restored_cpus == input_cpus


class TestReflowOptimizerRequiresOptIn(DistributedTest):
    world_size = 1
    non_daemonic_procs = True

    def test_regular_optimizer_without_reflow_config(self):
        model = SimpleModel(hidden_dim=16, nlayers=2)
        optimizer = torch.optim.Adam(model.parameters())
        config = {"train_micro_batch_size_per_gpu": 1, "zero_optimization": {"stage": 0}}
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        try:
            assert engine.basic_optimizer is optimizer
        finally:
            engine.destroy()

    @pytest.mark.parametrize("optimizer_type, builder", [(ReflowCPUAdam, ReflowCPUAdamBuilder),
                                                         (ReflowCPULion, ReflowCPULionBuilder)])
    def test_rejects_reflow_optimizer_without_reflow_config(self, optimizer_type, builder):
        skip_unless_reflow_builder(builder)
        model = SimpleModel(hidden_dim=16, nlayers=2)
        optimizer = optimizer_type(model.parameters())
        config = {"train_micro_batch_size_per_gpu": 1, "zero_optimization": {"stage": 0}}
        with pytest.raises(ZeRORuntimeException, match="require zero_optimization.reflow"):
            deepspeed.initialize(model=model, optimizer=optimizer, config=config)


class TestReflowPrecisionValidation(DistributedTest):
    world_size = 1
    non_daemonic_procs = True

    @pytest.mark.parametrize("optimizer_type", [DeepSpeedCPUAdam, DeepSpeedCPULion])
    def test_remap_keeps_the_client_state_dtype_choice(self, optimizer_type):
        builder = CPULionBuilder if optimizer_type is DeepSpeedCPULion else CPUAdamBuilder
        if not deepspeed.ops.__compatible_ops__.get(builder.NAME, False):
            pytest.skip("the CPU optimizer builder is not supported on this accelerator")
        skip_if_reflow_training_unsupported("lion" if optimizer_type is DeepSpeedCPULion else "adam")
        model = SimpleModel(hidden_dim=16, nlayers=2)
        optimizer = optimizer_type(model.parameters(), fp32_optimizer_states=False)
        config = get_variant_config(reflow=True, variant="client_optimizer")
        engine, zero_optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        try:
            assert zero_optimizer.optimizer.fp32_optimizer_states is False
        finally:
            engine.destroy()

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_initializes_half_precision_zero_init_model(self, precision):
        if precision == "fp16" and not get_accelerator().is_fp16_supported():
            pytest.skip("the accelerator does not support FP16")
        skip_unless_reflow_builder(ReflowCPUAdamBuilder)
        config = get_variant_config(reflow=True, variant="offload_param")
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        if precision == "fp16":
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": 128}
        with deepspeed.zero.Init(config_dict_or_path=config, dtype=dtype):
            model = SimpleModel(hidden_dim=16, nlayers=2)
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            assert all(param.dtype == dtype for param in engine.module.parameters())
            assert isinstance(optimizer.optimizer, ReflowCPUAdam)
            assert optimizer.optimizer.fp32_optimizer_states
        finally:
            engine.destroy()

    def test_initializes_fp32_zero_init_model(self):
        # zero.Init bypasses the engine's model cast; FP32 parameters take the FP32-gradient kernels.
        skip_unless_reflow_builder(ReflowCPUAdamBuilder)
        config = get_variant_config(reflow=True, variant="offload_param")
        config["bf16"] = {"enabled": False}
        with deepspeed.zero.Init(config_dict_or_path=config, dtype=torch.float32):
            model = SimpleModel(hidden_dim=16, nlayers=2)
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            assert all(param.dtype == torch.float32 for param in engine.module.parameters())
            assert isinstance(optimizer.optimizer, ReflowCPUAdam)
            inputs, labels = make_batches(16, count=1, dtype=torch.float32)[0]
            engine.backward(engine(inputs, labels))
            engine.step()
        finally:
            engine.destroy()


@needs_gpu_accelerator
class TestReflowUnsupportedGradientAccess(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_rejects_mixed_fp32_and_half_parameters(self, precision):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        config = get_variant_config(True, "adam")
        if precision == "fp16":
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": 128}
        config["data_types"] = {"keep_in_fp32_modules": ["linears.0"]}
        with pytest.raises(ValueError, match="model parameters of one dtype"):
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)


@needs_gpu_accelerator
class TestReflowLocalGradientAccess(DistributedTest):
    world_size = [1, 2]
    non_daemonic_procs = True

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    @pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
    @pytest.mark.parametrize("accumulation_steps", [1, 2])
    @pytest.mark.parametrize("clip", [0.0, 0.1])
    def test_local_gradients_and_updates_match_zero(self, precision, optimizer_kind, accumulation_steps, clip):
        skip_if_reflow_training_unsupported(optimizer_kind)
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        batches = make_batches(16, count=2 * accumulation_steps, dtype=dtype)

        def run(reflow):
            model = copy.deepcopy(initial_model)
            config = get_variant_config(reflow, optimizer_kind)
            config["data_types"] = {"grad_accum_dtype": precision}
            config["gradient_accumulation_steps"] = accumulation_steps
            config["gradient_clipping"] = clip
            config["zero_optimization"]["reduce_bucket_size"] = 128
            if precision == "fp16":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128}
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            snapshots = []
            try:
                for step in range(2):
                    for micro in range(accumulation_steps):
                        inputs, labels = batches[step * accumulation_steps + micro]
                        engine.backward(engine(inputs, labels))
                        if micro == accumulation_steps - 1:
                            param = next(engine.module.parameters())
                            gradient = safe_get_local_grad(param).clone()
                            safe_set_local_grad(param, (-gradient * 0.5).to(dtype))
                            updated_gradient = safe_get_local_grad(param).clone()
                        engine.step()
                    params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                    states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                    variances = (
                        [safe_get_full_optimizer_state(p, "exp_avg_sq").clone()
                         for p in engine.module.parameters()] if optimizer_kind == "adam" else [])
                    steps = [int(state["step"]) for state in engine.optimizer.optimizer.state.values()]
                    snapshots.append(
                        (gradient, updated_gradient, params, states, variances, steps, engine.get_global_grad_norm()))
                return snapshots
            finally:
                engine.destroy()

        expected = run(False)
        actual = run(True)
        for want, got in zip(expected, actual):
            assert torch.equal(want[0], got[0])
            assert torch.equal(want[1], got[1])
            assert want[5:] == got[5:]
            for expected_group, actual_group in zip(want[2:5], got[2:5]):
                for expected_tensor, actual_tensor in zip(expected_group, actual_group):
                    assert torch.equal(expected_tensor, actual_tensor)

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_modification_between_microsteps_accumulates(self, precision):
        # The reference zeros this parameter's first gradient in autograd, before ZeRO sees it.
        skip_if_reflow_training_unsupported()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        batches = make_batches(16, count=2, dtype=dtype)

        def run(reflow):
            model = copy.deepcopy(initial_model)
            phase = [0]
            if not reflow:
                model.linears[0].weight.register_hook(lambda grad: torch.zeros_like(grad) if phase[0] == 0 else grad)
            config = get_variant_config(reflow, "adam")
            config["data_types"] = {"grad_accum_dtype": precision}
            config["gradient_accumulation_steps"] = 2
            if precision == "fp16":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128}
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            try:
                for micro_step, (inputs, labels) in enumerate(batches):
                    phase[0] = micro_step
                    engine.backward(engine(inputs, labels))
                    if reflow and micro_step == 0:
                        param = engine.module.linears[0].weight
                        local_grad = safe_get_local_grad(param)
                        safe_set_local_grad(param, torch.zeros_like(local_grad, dtype=dtype))
                        assert torch.count_nonzero(safe_get_local_grad(param)) == 0
                    engine.step()
                params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                return params, states
            finally:
                engine.destroy()

        expected = run(False)
        actual = run(True)
        for expected_group, actual_group in zip(expected, actual):
            for want, got in zip(expected_group, actual_group):
                assert torch.equal(want, got)


@needs_gpu_accelerator
class TestReflowFullGradientUpdate(DistributedTest):
    world_size = [1, 2]
    non_daemonic_procs = True

    @pytest.mark.parametrize("optimizer_kind,precision,clip", [("adam", "bf16", 0.0), ("lion", "fp16", 0.1)])
    def test_edits_drive_ready_persist_and_overflow(self, optimizer_kind, precision, clip):
        skip_if_reflow_training_unsupported(optimizer_kind)
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        torch.manual_seed(8719)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        batches = make_batches(16, count=8, dtype=dtype)

        def run(reflow):
            model = copy.deepcopy(initial_model)
            config = get_variant_config(reflow, optimizer_kind)
            config["gradient_accumulation_steps"] = 2
            config["gradient_clipping"] = clip
            config["zero_optimization"]["reduce_bucket_size"] = 128
            if precision == "fp16":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128}
            engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            params = list(engine.module.parameters())
            results = []
            try:
                for step in range(4):
                    for micro in range(2):
                        inputs, labels = batches[2 * step + micro]
                        loss = engine(inputs, labels)
                        engine.backward(loss)
                        if micro == 1:

                            def edit(grad, param):
                                assert grad.shape == param.ds_shape and grad.dtype == torch.float32
                                if step in (1, 2) and param is params[0]:
                                    return grad.fill_(float("inf"))
                                # Reverse across rank boundaries and return values that need rounding.
                                value = grad.flip((0, )).add_(0.0137)
                                return value if reflow else value.to(dtype)

                            safe_update_full_grad_vectorized(params, edit)
                            if step == 1:
                                safe_update_full_grad_vectorized([params[0]], lambda g, p: torch.zeros_like(g))
                            results.extend(safe_get_local_grad(p).clone() for p in params)
                        engine.step()
                    results.extend([loss.detach(), engine.get_global_grad_norm(), engine.skipped_steps])
                    results.extend(int(opt.optimizer.state[p]["step"]) for p in opt.fp32_partitioned_groups_flat)
                    for param in params:
                        results.append(safe_get_full_fp32_param(param).clone())
                        results.append(safe_get_full_optimizer_state(param, "exp_avg").clone())
                        if optimizer_kind == "adam":
                            results.append(safe_get_full_optimizer_state(param, "exp_avg_sq").clone())
                assert engine.skipped_steps == 1
                return results
            finally:
                engine.destroy()

        torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)

    def test_padded_and_unused_gradients_between_microsteps(self):
        skip_if_reflow_training_unsupported()

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.arange(9, dtype=torch.float32).reshape(3, 3))
                self.bias = torch.nn.Parameter(torch.ones(1))

            def forward(self, inputs, bias_scale):
                loss = (self.weight * inputs).sum()
                return loss if bias_scale is None else loss + self.bias.sum() * bias_scale

        def run(reflow):
            model = Model()
            config = get_variant_config(reflow, "adam")
            config["gradient_accumulation_steps"] = 2
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            params = list(engine.module.parameters())
            try:
                inputs = torch.arange(9, device=engine.device, dtype=torch.bfloat16).reshape(3, 3)
                for step in range(2):
                    for micro in range(2):
                        editing = step == 1 and micro == 0
                        # The ZeRO reference obtains the edited gradients directly from its loss.
                        data = inputs.t() if editing and not reflow else inputs
                        bias_scale = 4 if step == 0 else (1 if editing and not reflow else None)
                        engine.backward(engine(data, bias_scale))
                        if editing and reflow:

                            def edit(grad, param):
                                if param is engine.module.bias:
                                    assert grad.shape == (1, ) and grad.item() == 0
                                    return grad.fill_(0.5)
                                torch.testing.assert_close(grad, inputs.float() / 2, rtol=0, atol=0)
                                return grad.t().cpu()

                            safe_update_full_grad_vectorized(params, edit)
                        engine.step()
                return ([safe_get_full_fp32_param(p).clone()
                         for p in params], [safe_get_full_optimizer_state(p, "exp_avg").clone()
                                            for p in params], engine.get_global_grad_norm())
            finally:
                engine.destroy()

        torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)

    @pytest.mark.world_size(2)
    def test_update_on_owning_partition_group(self):
        # Only rank zero edits its expert shard. A world collective in the API would hang its peer.
        skip_if_reflow_training_unsupported()
        rank = dist.get_rank()
        singleton_groups = [dist.new_group(ranks=[r]) for r in range(dist.get_world_size())]
        torch.manual_seed(8719)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        inputs, labels = make_batches(16, 1)[0]

        def run(reflow):
            model = copy.deepcopy(initial_model)
            weight = model.linears[0].weight
            weight.ds_zero_partition_process_group = singleton_groups[rank]
            config = get_variant_config(reflow, "adam")
            config["zero_optimization"]["sub_group_size"] = 1
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            try:
                engine.backward(engine(inputs, labels))
                if rank == 0:
                    safe_update_full_grad_vectorized([weight], lambda g, p: g.flip((0, )))
                engine.step()
                master = safe_get_full_fp32_param(weight).clone()
                momentum = safe_get_full_optimizer_state(weight, "exp_avg").clone()
                return master, momentum
            finally:
                engine.destroy()

        torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)

    def test_rank_local_callback_failure_can_retry_without_backward(self):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(8719)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        inputs, labels = make_batches(16, 1)[0]

        def run(reflow):
            model = copy.deepcopy(initial_model)
            config = get_variant_config(reflow, "adam")
            config["zero_optimization"]["reduce_bucket_size"] = 128
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            params = list(engine.module.parameters())
            try:
                engine.backward(engine(inputs, labels))
                if reflow:

                    def edit(grad, param):
                        if param is params[1] and dist.get_rank() == 0:
                            raise ValueError("invalid gradient edit")
                        return grad.neg_()

                    with pytest.raises((ValueError, RuntimeError)):
                        safe_update_full_grad_vectorized(params, edit)
                    safe_update_full_grad_vectorized(params[1:], lambda g, p: g.neg_())
                else:
                    safe_update_full_grad_vectorized(params, lambda g, p: g.neg_())
                engine.step()
                return ([safe_get_full_fp32_param(p).clone()
                         for p in params], [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in params])
            finally:
                engine.destroy()

        torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@needs_gpu_accelerator
class TestReflowLocalGradientInvalid(DistributedTest):
    world_size = [1, 2]
    non_daemonic_procs = True

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    @pytest.mark.parametrize("restore", [False, True])
    def test_replaced_invalid_gradient_matches_zero(self, precision, restore):
        skip_if_reflow_training_unsupported()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        torch.manual_seed(1234)
        initial_model = SimpleModel(hidden_dim=16, nlayers=2)
        inputs, labels = make_batches(16, count=1, dtype=dtype)[0]

        def run(reflow):
            model = copy.deepcopy(initial_model)
            config = get_variant_config(reflow, "adam")
            config["data_types"] = {"grad_accum_dtype": precision}
            if precision == "fp16":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128}
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            try:
                engine.backward(engine(inputs, labels))
                engine.step()
                engine.backward(engine(inputs, labels))
                param = next(engine.module.parameters())
                if dist.get_rank() == 0:
                    original = safe_get_local_grad(param).to(dtype)
                    safe_set_local_grad(param, torch.full_like(original, float("inf")))
                    if restore:
                        safe_set_local_grad(param, original)
                engine.step()
                params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                return engine.skipped_steps, params, states
            finally:
                engine.destroy()

        expected = run(False)
        actual = run(True)
        assert actual[0] == expected[0] == (0 if restore else 1)
        for expected_group, actual_group in zip(expected[1:], actual[1:]):
            for want, got in zip(expected_group, actual_group):
                assert torch.equal(want, got)


@pytest.mark.parametrize("nvme_parameter", [False, True])
def test_reflow_overflow_keeps_nvme_restore_paths(nvme_parameter):
    # NVMe parameters must be re-swapped from the unchanged master; swapped optimizer
    # subgroups never published a preview and must not attempt a master copy.
    optimizer = SimpleNamespace(fp16_partitioned_groups_flat=[None if nvme_parameter else torch.zeros(4)],
                                fp32_partitioned_groups_flat=[torch.ones(4)],
                                _partitioned_params_swap_out=Mock(),
                                _swappable_optimizer_subgroup=Mock(return_value=not nvme_parameter),
                                _copy_pinned_master_to_device=Mock(),
                                _unflatten_partitioned_parameters=Mock())
    ReflowOptimizer_Stage3._restore_fp16_params_from_master(optimizer, 0)
    if nvme_parameter:
        optimizer._partitioned_params_swap_out.assert_called_once_with(0)
    else:
        optimizer._partitioned_params_swap_out.assert_not_called()
    optimizer._copy_pinned_master_to_device.assert_not_called()
    optimizer._unflatten_partitioned_parameters.assert_not_called()


def delay_reflow_gradient_copies(engine, cycles=200_000_000):
    copy_tensor = torch.Tensor.copy_

    def delayed_offload_copy(dst, src, *args, **kwargs):
        if (dst.device.type == "cpu" and isinstance(src, torch.Tensor) and src.device == engine.device
                and get_accelerator().current_stream() == engine.optimizer.copy_grad_stream):
            # Delay the actual DMA, including a boundary copy submitted after the GPU accumulation event.
            torch.cuda._sleep(cycles)  #ignore-cuda
        return copy_tensor(dst, src, *args, **kwargs)

    return patch.object(torch.Tensor, "copy_", delayed_offload_copy)


@needs_gpu_accelerator
class TestReflowGradientStorage(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("pin_memory", [False, True])
    def test_no_discarded_model_sized_gradient(self, pin_memory):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        numel = sum(param.numel() for param in model.parameters())
        config = get_variant_config(reflow=True, variant="adam")
        config["zero_optimization"]["offload_optimizer"]["pin_memory"] = pin_memory
        config["zero_optimization"]["sub_group_size"] = 128

        # The parent's per-dtype zero allocation used to live only until the subclass returned from setup.
        # A whole-model allocation is fine if the optimizer actually uses that storage for its gradient slots.
        flat_allocations = set()
        zeros = torch.zeros

        def track_zeros(*args, **kwargs):
            tensor = zeros(*args, **kwargs)
            if tensor.device.type == "cpu" and tensor.dtype == torch.bfloat16 and tensor.numel() == numel:
                flat_allocations.add(tensor.untyped_storage().data_ptr())
            return tensor

        with patch.object(torch, "zeros", track_zeros):
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
        try:
            slots = [t for group in optimizer._cpu_grad_double_buffers for t in group]
            assert all(get_accelerator().is_pinned(t) == pin_memory for t in slots)
            assert flat_allocations.issubset({t.untyped_storage().data_ptr() for t in slots})
        finally:
            engine.destroy()

    def test_destroy_finishes_gradient_copy_before_unpinning(self):
        skip_if_reflow_training_unsupported()
        accelerator = get_accelerator()
        if accelerator.device_name() != "cuda":
            pytest.skip("Requires a CUDA copy stream for the delayed DMA")
        model = torch.nn.Linear(32, 1, bias=False)
        config = get_variant_config(True, "adam")
        config["gradient_accumulation_steps"] = 2
        config["zero_optimization"]["reduce_bucket_size"] = 32
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        copies_done = accelerator.Event()
        slots = {buf.data_ptr() for group in optimizer._cpu_grad_double_buffers for buf in group}
        unpin = accelerator.unpin_memory
        completed_at_release = []

        def check_release(buffer):
            if buffer.data_ptr() in slots:
                completed_at_release.append(copies_done.query())
                # Keep the native allocator safe even when testing a regressed release order.
                copies_done.synchronize()
            return unpin(buffer)

        try:
            loss = engine(torch.ones((1, 32), device=engine.device, dtype=torch.bfloat16)).float().sum()
            with delay_reflow_gradient_copies(engine, cycles=600_000_000):
                engine.backward(loss)
        finally:
            copies_done.record(optimizer.copy_grad_stream)
            with patch.object(accelerator, "unpin_memory", check_release):
                engine.destroy()
        assert completed_at_release and all(completed_at_release)

    @pytest.mark.parametrize("contiguous_gradients", [True, False])
    def test_pinned_restore_bounds_device_scratch(self, contiguous_gradients):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(8719)
        model = torch.nn.Linear(1025, 1024, bias=False)
        config = get_variant_config(True, "adam")
        config["zero_optimization"].update(contiguous_gradients=contiguous_gradients, reduce_bucket_size=(1 << 20) + 1)
        config["zero_optimization"]["reflow"]["h2d_chunk_size_mib"] = 1
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            master = optimizer.fp32_partitioned_groups_flat[0].detach()
            dst = optimizer.fp16_partitioned_groups_flat[0]
            expected = master.to(dst.device).to(dst.dtype)
            dst.zero_()
            accelerator = get_accelerator()
            accelerator.synchronize()
            accelerator.reset_peak_memory_stats()
            baseline = accelerator.memory_allocated()
            # Isolate the restore from the rest of a skipped step. A subgroup is larger than the
            # configured transfer size and its final chunk is short.
            optimizer._restore_fp16_params_from_master(0)
            peak = accelerator.max_memory_allocated() - baseline
            assert torch.equal(dst, expected)
            assert peak <= (0 if contiguous_gradients else 1 << 20)
        finally:
            engine.destroy()


@needs_gpu_accelerator
class TestReflowRejectsUnsupportedClientOptimizer(DistributedTest):
    world_size = 1

    def test_raises_instead_of_training_with_adam(self):
        # MuonWithAuxAdam's class name contains "Adam", so it used to be rebuilt as ReflowCPUAdam and silently train
        # every parameter with Adam.
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        muon_params = [param for param in model.parameters() if param.ndim >= 2]
        adam_params = [param for param in model.parameters() if param.ndim < 2]
        for param in muon_params:
            param.use_muon = True
        for param in adam_params:
            param.use_muon = False
        client_optimizer = MuonWithAuxAdam([
            dict(params=muon_params, use_muon=True, lr=1e-3),
            dict(params=adam_params, use_muon=False, lr=1e-3),
        ])
        config = get_variant_config(reflow=True, variant="client_optimizer")
        # Without this, ZeRO-Offload rejects every non-DeepSpeed CPU optimizer before Reflow sees it.
        config["zero_force_ds_cpu_optimizer"] = False
        with pytest.raises(ZeRORuntimeException, match="does not support the Muon optimizer"):
            deepspeed.initialize(model=model, optimizer=client_optimizer, config=config)

    def test_rejects_radam_instead_of_training_with_adam(self):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        client_optimizer = torch.optim.RAdam(model.parameters(), lr=1e-3)
        config = get_variant_config(reflow=True, variant="client_optimizer")
        config["zero_force_ds_cpu_optimizer"] = False
        with pytest.raises(ZeRORuntimeException, match="cannot remap the client optimizer RAdam"):
            deepspeed.initialize(model=model, optimizer=client_optimizer, config=config)

    def test_rejects_scheduler_bound_to_replaced_optimizer(self):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        client_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(client_optimizer, step_size=1)
        config = get_variant_config(reflow=True, variant="client_optimizer")
        config["zero_force_ds_cpu_optimizer"] = False
        with pytest.raises(ZeRORuntimeException, match="already bound to an LR scheduler"):
            deepspeed.initialize(model=model, optimizer=client_optimizer, lr_scheduler=scheduler, config=config)


@pytest.mark.parametrize("failure_source, single", [("accumulate", False), ("enqueue", False), ("accumulate", True)])
@needs_gpu_accelerator
class TestReflowAsyncWorkerFailures(DistributedTest):
    world_size = [1, 2]
    non_daemonic_procs = True

    def test_step_reports_worker_error(self, failure_source, single, monkeypatch):
        # A failed CPU accumulation or enqueue must abort the public step on every rank.
        skip_if_reflow_training_unsupported()
        message = f"injected {failure_source} failure"

        def fail(*args):
            raise RuntimeError(message)

        if failure_source == "accumulate":
            failure_patch = patch.object(ReflowCPUAdam, "bf16_accumulate", classmethod(fail))
        else:
            failure_patch = patch.object(reflow_utils, "clip_range_to_valid_partition", fail)

        model = SimpleModel(hidden_dim=16, nlayers=2)
        config = get_offload_clip_config(reflow=True, gradient_clipping=0.0)
        # Three micro-steps exercise the CPU accumulation worker between the first and boundary steps.
        config["gradient_accumulation_steps"] = 3
        if single:
            monkeypatch.setenv("REFLOW_SINGLE_GRAD_BUFFER", "1")
            config["zero_optimization"]["offload_param"] = {"device": "cpu", "pin_memory": True}
        batches = make_batches(16, count=3)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            if single:
                assert engine.optimizer._single_grad_buffer
            with failure_patch:
                for step, (inputs, labels) in enumerate(batches):
                    loss = engine(inputs, labels)
                    engine.backward(loss)
                    if step < 2:
                        engine.step()
                    else:
                        with pytest.raises(RuntimeError, match=message):
                            engine.step()
        finally:
            engine.destroy()


@pytest.mark.parametrize("worker_fails, read_before_save", [(True, False), (True, True), (False, True)])
class TestReflowCheckpointWorkerFailures(DistributedTest):
    world_size = [1, 2] if get_accelerator().device_count() > 1 else 1
    non_daemonic_procs = True

    def test_checkpoint_reports_worker_failure(self, worker_fails, read_before_save, tmpdir):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        config = get_offload_clip_config(reflow=True, gradient_clipping=0.0)
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        save_dir = tmpdir / f"checkpoint_{dist.get_world_size()}"
        message = "injected asynchronous state commit failure"
        failing_rank = worker_fails and dist.get_rank() == 0

        def commit():
            if failing_rank:
                raise RuntimeError(message)

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                # Inject the real Future at the async commit boundary to reproduce the checkpoint bug;
                # CPU-only execution cannot run Reflow's GPU backward/copy path.
                optimizer._last_state_update_future = executor.submit(commit)
                read_error = None
                if read_before_save and dist.get_rank() == 0:
                    try:
                        optimizer.state_dict()
                    except RuntimeError as error:
                        read_error = error

                if worker_fails:
                    with pytest.raises(RuntimeError) as save_error:
                        engine.save_checkpoint(str(save_dir), tag="test")
                    if failing_rank:
                        assert str(save_error.value) == message
                    assert not save_dir.exists()
                    if read_before_save and failing_rank:
                        assert str(read_error) == message
                    if failing_rank:
                        # A consumed future must not hide its failure from a later serialization attempt.
                        for read in (optimizer.state_dict, optimizer.get_lean_optimizer_state):
                            with pytest.raises(RuntimeError, match=message):
                                read()
                else:
                    assert read_error is None
                    assert engine.save_checkpoint(str(save_dir), tag="test")
                    assert (save_dir / "latest").read_text(encoding="utf-8") == "test"
        finally:
            engine.destroy()


class TestReflowFailedCommitStateAccess(DistributedTest):
    world_size = [1, 2]
    non_daemonic_procs = True

    def test_parameter_and_state_access_report_failed_commit(self):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                       model_parameters=model.parameters(),
                                                       config=get_variant_config(True, "adam"))
        try:
            if dist.get_rank() == 0:
                failed_commit = Future()
                failed_commit.set_exception(RuntimeError("injected asynchronous state commit failure"))
                optimizer._last_state_update_future = failed_commit
            param = next(engine.module.parameters())
            for read in (lambda: safe_get_full_fp32_param(param),
                         lambda: safe_get_full_optimizer_state(param, "exp_avg")):
                with pytest.raises(RuntimeError, match="asynchronous"):
                    read()
        finally:
            engine.destroy()

    @needs_gpu_accelerator
    def test_failed_native_commit_aborts_next_step(self):
        # Fail partway through a shared Persist batch. Readers on every rank, including
        # readers of a later subgroup, must be released and the next step must abort.
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=768, nlayers=3)
        config = get_offload_clip_config(True, gradient_clipping=0., sub_group_size=262144)
        config["zero_optimization"]["reduce_bucket_size"] = 262144
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            native = optimizer.optimizer.ds_opt_adam
            persist = native.reflow_adam_update_state_halfgrad
            target = optimizer.fp32_partitioned_groups_flat[1].data_ptr()

            def commit(*args, **kwargs):
                if dist.get_rank() == 0 and args[8].data_ptr() == target:
                    raise RuntimeError("injected subgroup commit failure")
                return persist(*args, **kwargs)

            first, second = make_batches(768, count=2)
            with patch.object(native, "reflow_adam_update_state_halfgrad", commit):
                engine.backward(engine(*first))
                engine.step()
                engine.backward(engine(*second))
                with pytest.raises(RuntimeError,
                                   match="injected subgroup commit failure|worker failed on another rank"):
                    engine.step()
        finally:
            engine.destroy()


@pytest.mark.parametrize("save_ratio, load_ratio", [(1.0, 1.0), (0.5, 0.5), (0.5, 1.0), (0.5, 0.0)])
@needs_gpu_accelerator
class TestReflowCheckpointResume(DistributedTest):
    world_size = [1, 2]
    non_daemonic_procs = True

    def test_resume_matches_uninterrupted_training(self, tmpdir, save_ratio, load_ratio):
        """A checkpoint right after step() holds the outstanding Persist commit and, with offload_optimizer.ratio
        below 1, the state of the device sub-groups, so a run with any ratio loads it; the same ratio continues bit
        for bit."""
        skip_if_reflow_training_unsupported()
        hidden_dim = 64
        torch.manual_seed(1234)
        batches = make_batches(hidden_dim, count=3)
        save_dir = str(tmpdir / "resume")

        def initialize(ratio):
            torch.manual_seed(1234)
            model = SimpleModel(hidden_dim=hidden_dim, nlayers=4)
            config = get_partial_offload_config(True, ratio, "clipping")
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            return engine

        def snapshot(engine):
            return [tensor for group in master_and_moments(engine.module.parameters()) for tensor in group]

        def continue_training(engine):
            snapshots = []
            for inputs, labels in batches[1:]:
                loss = engine(inputs, labels)
                engine.backward(loss)
                engine.step()
                snapshots.append(snapshot(engine) + [loss.detach().clone()])
            return snapshots

        engine = initialize(save_ratio)
        try:
            inputs, labels = batches[0]
            engine.backward(engine(inputs, labels))
            engine.step()
            assert engine.save_checkpoint(save_dir, tag="first")
            saved = snapshot(engine)
            expected = continue_training(engine)
        finally:
            engine.destroy()

        engine = initialize(load_ratio)
        try:
            loaded_path, _ = engine.load_checkpoint(save_dir, tag="first")
            assert loaded_path is not None
            # Every sub-group's master and moments are back, wherever its optimizer keeps them now.
            for want, got in zip(saved, snapshot(engine)):
                assert torch.equal(want, got)
            actual = continue_training(engine)
        finally:
            engine.destroy()
        for expected_step, actual_step in zip(expected, actual):
            for want, got in zip(expected_step, actual_step):
                if save_ratio == load_ratio:
                    assert torch.equal(want, got)
                else:
                    # The sub-groups that changed optimizer continue with the other optimizer's rounding.
                    assert torch.isfinite(got).all()


def get_state_read_config(reflow, gradient_accumulation_steps, warmup_lr):
    offload_optimizer = {"device": "cpu", "pin_memory": True}
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "gradient_clipping": 0.0,
        "bf16": {
            "enabled": True
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": 1e-3
            }
        },
        "zero_optimization": {
            "stage": 3,
            # Split every weight into its own subgroup, so the chained async commits keep running after step()
            # returns and overlap the next micro-steps and the LR scheduler step.
            "sub_group_size": 2_000_000,
            "offload_optimizer": offload_optimizer,
        },
    }
    if warmup_lr:
        # The LR changes after every optimizer step, so a commit that reads it late would use the next step's LR.
        config["scheduler"] = {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": 0.0,
                "warmup_max_lr": 1e-3,
                "warmup_num_steps": 10
            }
        }
    if reflow:
        config["zero_optimization"]["reflow"] = {}
    return config


def read_state_right_after_each_step(model, config, batches):
    # Read as soon as an optimizer step returns, which is when a training script would save a checkpoint.
    engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    snapshots = []
    for inputs, labels in batches:
        loss = engine(inputs, labels)
        engine.backward(loss)
        at_boundary = engine.is_gradient_accumulation_boundary()
        engine.step()
        if not at_boundary:
            continue
        flat_groups = [group.clone() for group in optimizer.state_dict()[FP32_FLAT_GROUPS]]
        fp32_params = [safe_get_full_fp32_param(lp).clone() for lp in engine.module.parameters()]
        exp_avgs = [safe_get_full_optimizer_state(lp, "exp_avg").clone() for lp in engine.module.parameters()]
        snapshots.append((flat_groups, fp32_params, exp_avgs))
    engine.destroy()
    return snapshots


@pytest.mark.parametrize("gradient_accumulation_steps, warmup_lr", [(1, False), (2, False), (3, False), (4, False),
                                                                    (8, False), (1, True)])
@needs_gpu_accelerator
class TestReflowStateReadAfterStep(DistributedTest):
    world_size = [1, 2]

    def test_matches_zero_offload(self, gradient_accumulation_steps, warmup_lr):
        # Reflow commits the FP32 master and optimizer state in background workers after step() returns, while the
        # next micro-steps run. Checkpoints and safe_get_* reads right after step() must see the committed values, and
        # the commit must not be disturbed by the next micro-steps' grads or by an LR scheduler step. The model is
        # large enough that the commit outlasts the read.
        skip_if_reflow_training_unsupported()

        hidden_dim = 2048
        torch.manual_seed(1234)
        batches = make_batches(hidden_dim, count=2 * gradient_accumulation_steps)

        expected = read_state_right_after_each_step(
            SimpleModel(hidden_dim=hidden_dim, nlayers=4),
            get_state_read_config(reflow=False,
                                  gradient_accumulation_steps=gradient_accumulation_steps,
                                  warmup_lr=warmup_lr), batches)
        torch.manual_seed(1234)
        actual = read_state_right_after_each_step(
            SimpleModel(hidden_dim=hidden_dim, nlayers=4),
            get_state_read_config(reflow=True,
                                  gradient_accumulation_steps=gradient_accumulation_steps,
                                  warmup_lr=warmup_lr), batches)

        for step, (expected_step, actual_step) in enumerate(zip(expected, actual)):
            for name, expected_tensors, actual_tensors in zip(("state_dict fp32 groups", "fp32 params", "exp_avg"),
                                                              expected_step, actual_step):
                for index, (want, got) in enumerate(zip(expected_tensors, actual_tensors)):
                    assert torch.equal(got, want), f"{name}[{index}] differs after step {step}"


@needs_gpu_accelerator
class TestReflowAccumulationBufferReuse(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("gradient_accumulation_steps", [4, 8])
    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_matches_zero_offload(self, gradient_accumulation_steps, precision):
        # Repeated updates with many parameters in one subgroup catch scratch buffers reused before CPU reads finish.
        skip_if_reflow_training_unsupported()
        hidden_dim = 128
        torch.manual_seed(1234)
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        batches = make_batches(hidden_dim, count=4 * gradient_accumulation_steps, dtype=dtype)

        def config_for(reflow):
            config = get_state_read_config(reflow=reflow,
                                           gradient_accumulation_steps=gradient_accumulation_steps,
                                           warmup_lr=False)
            config["zero_optimization"]["reduce_bucket_size"] = 1_000_000
            if precision == "fp16":
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 128}
            return config

        expected = read_state_right_after_each_step(SimpleModel(hidden_dim=hidden_dim, nlayers=8), config_for(False),
                                                    batches)
        torch.manual_seed(1234)
        actual = read_state_right_after_each_step(SimpleModel(hidden_dim=hidden_dim, nlayers=8), config_for(True),
                                                  batches)
        for expected_step, actual_step in zip(expected, actual):
            for expected_tensors, actual_tensors in zip(expected_step, actual_step):
                for want, got in zip(expected_tensors, actual_tensors):
                    assert torch.equal(got, want)

    @pytest.mark.parametrize("gas, precision, ratio, clip", [(1, "bf16", 1., 0.1), (2, "fp16", 0., 0.),
                                                             (4, "bf16", "gap", 0.), (8, "fp16", 0.5, 0.1)])
    def test_single_buffer_matches_double_buffer(self, gas, precision, ratio, clip, monkeypatch):
        skip_if_reflow_training_unsupported()
        if precision == "fp16" and not get_accelerator().is_fp16_supported():
            pytest.skip("requires FP16 support")
        torch.manual_seed(1234)
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        model = ConditionalGradientModel(width=32) if gas == 4 else SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=3 * gas, dtype=dtype)

        def run(single):
            monkeypatch.setenv("REFLOW_SINGLE_GRAD_BUFFER", "1" if single else "0")
            # Some parameter partitions exceed this bucket and must still accumulate bitwise exactly.
            config = get_fused_commit_config(True, ratio, precision, gradient_clipping=clip, reduce_bucket_size=256)
            config["gradient_accumulation_steps"] = gas
            config["zero_optimization"]["offload_param"] = {"device": "cpu", "pin_memory": True}
            if gas == 8:
                config["zero_optimization"]["reflow"]["bucketwise_cores_per_worker"] = 8
            engine, opt, _, _ = deepspeed.initialize(model=copy.deepcopy(model), config=config)
            tensors, metadata = [], []
            try:
                assert opt._single_grad_buffer == single
                if single:
                    assert all(len(slots) == 1 for slots in opt._cpu_grad_double_buffers)
                for index, (inputs, labels) in enumerate(batches):
                    loss = engine(inputs, index % gas < 2 if gas == 4 else labels)
                    tensors.append(loss.detach().clone())
                    engine.backward(loss)
                    boundary = engine.is_gradient_accumulation_boundary()
                    if gas == 4 and index == 1:
                        weight = engine.module.always.weight
                        safe_set_local_grad(weight,
                                            torch.full((weight.partition_numel(), ), 0.125, device=engine.device))
                    if gas == 8 and index == 2 * gas - 1:
                        weight = engine.module.linears[0].weight
                        safe_set_local_grad(
                            weight, torch.full((weight.partition_numel(), ), float("nan"), device=engine.device))
                    if boundary or (gas > 2 and index % gas == 1):
                        tensors.extend(safe_get_local_grad(p).clone() for p in engine.module.parameters())
                    if ratio == "gap" and boundary and index >= gas:
                        # Give each rank a stable deadline relative to its own previous Persist job.
                        _, future, started = opt._reflow_last_commit
                        if future is not None:
                            started, elapsed, _ = future.result()
                            opt._reflow_window_first_task_at = started + (0.5 * elapsed if dist.get_rank() else 0)
                    engine.step()
                    if boundary:
                        metadata.append((float(engine.get_global_grad_norm()), engine.skipped_steps))
                        metadata.append(tuple(int(state["step"]) for state in opt.optimizer.state.values()))
                        for group in master_and_moments(engine.module.parameters()):
                            tensors.extend(group)
                if single and gas > 2:
                    scratch = opt._grad_scratch
                    assert scratch
                    assert all(chunk.numel() <= 256 and get_accelerator().is_pinned(chunk) for chunk in scratch)
                if ratio == "gap":
                    assert (opt._reflow_persist_budgets[False] > 0) == bool(dist.get_rank())
                assert engine.skipped_steps == int(gas == 8)
                return tensors, metadata
            finally:
                engine.destroy()

        expected, expected_metadata = run(False)
        actual, actual_metadata = run(True)
        assert actual_metadata == expected_metadata
        for want, got in zip(expected, actual):
            torch.testing.assert_close(got, want, atol=0, rtol=0, equal_nan=True)


class TestReflowAccumulationBufferReuseDistributed(TestReflowAccumulationBufferReuse):
    world_size = 2


@pytest.mark.parametrize("gas, single, multi_worker", [(1, True, False), (3, False, False), (6, True, False),
                                                       (3, True, True)])
@needs_gpu_accelerator
class TestReflowPersistReuseDeadline(DistributedTest):
    world_size = 1

    def test_deadline_precedes_blocking_gradient_slot_reuse(self, gas, single, multi_worker, monkeypatch):
        skip_if_reflow_training_unsupported()
        if not hasattr(os, "sched_getaffinity"):
            pytest.skip("requires Linux CPU affinity")
        config = get_state_read_config(reflow=True, gradient_accumulation_steps=gas, warmup_lr=False)
        if single:
            monkeypatch.setenv("REFLOW_SINGLE_GRAD_BUFFER", "1")
            config["zero_optimization"]["offload_param"] = {"device": "cpu", "pin_memory": True}
        torch.manual_seed(1234)
        if multi_worker:
            config["zero_optimization"]["reflow"] = {
                "bucketwise_cores_per_worker": 1,
                "state_update_cores": 1,
                "state_update_backward_cores": 1,
            }
        stage_conflict = single and gas > 1
        hidden_dim = 16 if stage_conflict else 32
        model = SimpleModel(hidden_dim=hidden_dim, nlayers=3 if stage_conflict else 2)
        batches = make_batches(hidden_dim, count=2 * gas)
        engine, opt, _, _ = deepspeed.initialize(model=model, config=config)
        release = threading.Event()
        entered = threading.Event()
        masks = {}
        try:
            assert opt._single_grad_buffer == single
            if multi_worker and opt._bucketwise_single_worker:
                pytest.skip("requires multiple optimizer worker cores")
            if stage_conflict:
                # Leave multiple Persist slices and some fused ranges in the same subgroup.
                opt._reflow_persist_budgets[False] = sum(opt._reflow_fusable_counts) * 4 // 5
                opt._reflow_plan_fused_window()
            native = opt.optimizer.ds_opt_adam
            state_update = native.reflow_adam_update_state_halfgrad

            def blocked_update(*args, **kwargs):
                first = not masks
                masks.setdefault(opt._state_commit_overlaps_forward, os.sched_getaffinity(0))
                if first and stage_conflict:
                    return state_update(*args, **kwargs)
                entered.set()
                assert release.wait(timeout=10)
                return state_update(*args, **kwargs)

            monkeypatch.setattr("deepspeed.runtime.reflow.reflow_stage3._STATE_COMMIT_SLICE_ELEMS",
                                256 if stage_conflict else 512)
            monkeypatch.setattr(native, "reflow_adam_update_state_halfgrad", blocked_update)
            for inputs, labels in batches[:gas]:
                engine.backward(engine(inputs, labels))
                engine.step()

            assert entered.wait(timeout=10)
            future = opt._last_state_update_future
            result = future.result
            deadlines = []
            main_thread = threading.get_ident()

            def join(*args, **kwargs):
                if threading.get_ident() == main_thread:
                    deadlines.append(opt._reflow_window_first_task_at)
                    release.set()
                return result(*args, **kwargs)

            monkeypatch.setattr(future, "result", join)
            start = gas
            if stage_conflict:
                slot = opt._cpu_grad_double_buffers[0][0]
                previous = slot.clone()
                ranges, consumed = opt._persist_grad_reads[0]
                unread = reflow_utils.intersect_ranges(ranges, consumed, slot.numel() - consumed)
                assert consumed and unread
                engine.backward(engine(*batches[start]))
                opt.copy_grad_stream.synchronize()
                assert not release.is_set() and not future.done()
                assert any(not work[0].done() for work in opt._grad_scratch_inflight.values())
                assert opt._reflow_window_first_task_at is not None
                for offset, size in unread:
                    assert torch.equal(slot[offset:offset + size], previous[offset:offset + size])
                # Both an already-consumed prefix and a fused tail are free before the subgroup completes.
                assert not torch.equal(slot[:consumed], previous[:consumed])
                tail = sum(unread[-1])
                assert not torch.equal(slot[tail:], previous[tail:])
                if gas == 6:
                    # Every intermediate backward must finish while Persist holds the first scratch consumer.
                    # A blocking checkout used to join the oldest chunk after four outstanding chunks.
                    scratch_future = next(iter(opt._grad_scratch_inflight.values()))[0]
                    scratch_result = scratch_future.result

                    def reuse(*args, **kwargs):
                        release.set()
                        return scratch_result(*args, **kwargs)

                    monkeypatch.setattr(scratch_future, "result", reuse)
                    for _ in range(1, gas - 1):
                        engine.step()
                        start += 1
                        engine.backward(engine(*batches[start]))
                        assert not release.is_set()
                    assert not scratch_future.done()
                release.set()
                engine.step()
                start += 1
            for inputs, labels in batches[start:]:
                engine.backward(engine(inputs, labels))
                engine.step()
            assert deadlines and deadlines[0] is not None
            expected = opt._state_update_cpu_affinity_mask if multi_worker else opt._worker_cpu_affinity_mask
            assert masks == {True: expected, False: expected}
            assert all(int(state["step"]) == 2 for state in opt.optimizer.state.values())
        finally:
            release.set()
            engine.destroy()


@needs_gpu_accelerator
class TestReflowReductionBucketReuse(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("precision, reduce_scatter, accumulation_steps, mixed_sizes", [("bf16", True, 1, False),
                                                                                            ("fp16", True, 4, False),
                                                                                            ("bf16", False, 1, False),
                                                                                            ("bf16", True, 4, True)])
    def test_slow_gradient_copy_keeps_its_source(self, precision, reduce_scatter, accumulation_steps, mixed_sizes):
        skip_if_reflow_training_unsupported()
        if get_accelerator().device_name() != "cuda":
            pytest.skip("Requires a CUDA copy stream for the delayed DMA")
        width = 32768
        # Backward reduces the two small weights before the large one rewrites the bucket, including its tail.
        widths = [8 * width, width, width] if mixed_sizes else [width] * 4

        class WeightedSum(torch.nn.ModuleList):

            def forward(self, inputs):
                return sum(layer(inputs[:, :layer.in_features]).float().sum() * 2**i for i, layer in enumerate(self))

        torch.manual_seed(8719)
        model = WeightedSum([torch.nn.Linear(n, 1, bias=False) for n in widths])
        config = get_variant_config(True, "adam")
        config["gradient_accumulation_steps"] = accumulation_steps
        config["optimizer"]["params"]["betas"] = [0.5, 0.75]
        config["zero_optimization"].update(contiguous_gradients=True,
                                           reduce_scatter=reduce_scatter,
                                           overlap_comm=True,
                                           reduce_bucket_size=8 * width if mixed_sizes else width)
        config["zero_optimization"]["offload_optimizer"]["pin_memory"] = True
        if precision == "fp16":
            config.pop("bf16")
            config["fp16"] = {"enabled": True, "loss_scale": 1}
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            inputs = torch.ones((1, max(widths)), dtype=dtype, device=engine.device)
            for step in range(2):
                for micro_step in range(accumulation_steps):
                    loss = engine(inputs)
                    if step == 1 and micro_step in (0, accumulation_steps - 1):
                        with delay_reflow_gradient_copies(engine):
                            engine.backward(loss)
                    else:
                        engine.backward(loss)
                    if step == 1 and micro_step == accumulation_steps - 1:
                        for i, param in enumerate(model.parameters()):
                            grad = safe_get_local_grad(param)
                            assert torch.equal(grad, torch.full_like(grad, 2**i))
                    engine.step()
            expected_norm = sum(n * 4**i for i, n in enumerate(widths))**0.5
            assert float(engine.get_global_grad_norm()) == pytest.approx(expected_norm, rel=1e-7)
            for i, param in enumerate(model.parameters()):
                moment = safe_get_full_optimizer_state(param, "exp_avg")
                assert torch.equal(moment, torch.full_like(moment, 0.75 * 2**i))
        finally:
            engine.destroy()


class ConditionalGradientModel(torch.nn.Module):

    def __init__(self, width=16):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.always = torch.nn.Linear(width, width)
        self.optional = torch.nn.Linear(width, width)

    def forward(self, inputs, use_optional):
        result = self.always(inputs)
        if use_optional:
            result = result + self.optional(inputs)
        return self.scale.float() * result.float().square().mean()


@needs_gpu_accelerator
class TestReflowConditionalGradients(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
    @pytest.mark.parametrize("accumulation_steps", [2, 4])
    def test_matches_zero_offload_across_accumulation_windows(self, optimizer_kind, accumulation_steps):
        skip_if_reflow_training_unsupported(optimizer_kind)
        if accumulation_steps == 2:
            schedule = [(True, True), (True, False), (False, False), (False, True), (True, True)]
        else:
            schedule = [(True, True, True, False), (False, False, False, False), (False, False, True, True),
                        (True, True, True, True)]

        def run(reflow):
            torch.manual_seed(1234)
            model = ConditionalGradientModel()
            config = get_variant_config(reflow, optimizer_kind)
            config["data_types"] = {"grad_accum_dtype": "bf16"}
            config["gradient_accumulation_steps"] = accumulation_steps
            config["zero_optimization"]["reduce_bucket_size"] = 1000
            config["zero_optimization"]["sub_group_size"] = 1
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            snapshots = []
            try:
                for step, uses in enumerate(schedule):
                    for micro_step, use_optional in enumerate(uses):
                        torch.manual_seed(900 + step * accumulation_steps + micro_step)
                        inputs = torch.randn(2, 16, device=engine.device, dtype=torch.bfloat16)
                        engine.backward(engine(inputs, use_optional))
                        engine.step()
                    params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                    states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                    steps = [int(optimizer.optimizer.state[p]["step"]) for p in optimizer.fp32_partitioned_groups_flat]
                    snapshots.append((params, states, steps))
                return snapshots
            finally:
                engine.destroy()

        expected = run(False)
        actual = run(True)
        for step, (reference, result) in enumerate(zip(expected, actual)):
            assert reference[2] == result[2], (f"optimizer steps differ at step {step} rank {dist.get_rank()}: "
                                               f"expected {reference[2]}, got {result[2]}")
            for expected_group, actual_group in zip(reference[:2], result[:2]):
                for want, got in zip(expected_group, actual_group):
                    assert torch.equal(got, want), f"parameter or optimizer state differs at step {step}"

    def test_norm_after_replacing_an_earlier_microstep_gradient(self):
        skip_if_reflow_training_unsupported()

        def run(reflow):
            torch.manual_seed(1234)
            model = ConditionalGradientModel()
            weight = model.optional.weight
            # Zero the same first contribution in the reference before ZeRO partitions it.
            if not reflow:
                weight.register_hook(lambda grad: torch.zeros_like(grad) if micro_step == 0 else grad)
            config = get_variant_config(reflow, "adam")
            config["data_types"] = {"grad_accum_dtype": "bf16"}
            config["gradient_accumulation_steps"] = 3
            config["gradient_clipping"] = 0.01
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            try:
                for micro_step, use_optional in enumerate((True, True, False)):
                    torch.manual_seed(900 + micro_step)
                    inputs = torch.randn(2, 16, device=engine.device, dtype=torch.bfloat16)
                    engine.backward(engine(inputs, use_optional))
                    if reflow and micro_step == 0:
                        safe_set_local_grad(weight, torch.zeros_like(safe_get_local_grad(weight)))
                    engine.step()
                return engine.get_global_grad_norm(), safe_get_full_optimizer_state(weight, "exp_avg").clone()
            finally:
                engine.destroy()

        expected_norm, expected_moment = run(False)
        actual_norm, actual_moment = run(True)
        assert actual_norm == expected_norm
        assert torch.equal(actual_moment, expected_moment)

    def test_skipped_step_does_not_reuse_invalid_gradient(self):
        skip_if_reflow_training_unsupported()
        schedule = [(True, False), (True, True), (False, False), (False, True)]

        def run(reflow):
            torch.manual_seed(1234)
            model = ConditionalGradientModel()
            config = get_variant_config(reflow, "adam")
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": 128}
            config["data_types"] = {"grad_accum_dtype": "fp16"}
            config["gradient_accumulation_steps"] = 2
            config["zero_optimization"]["sub_group_size"] = 256
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            snapshots = []
            try:
                for step, uses in enumerate(schedule):
                    for micro_step, use_optional in enumerate(uses):
                        torch.manual_seed(900 + step * 2 + micro_step)
                        inputs = torch.randn(2, 16, device=engine.device, dtype=torch.float16)
                        loss = engine(inputs, use_optional)
                        if step == 1 and micro_step == 0 and dist.get_rank() == 0:
                            loss = loss * float("inf")
                        engine.backward(loss)
                        engine.step()
                    params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                    states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                    steps = [int(optimizer.optimizer.state[p]["step"]) for p in optimizer.fp32_partitioned_groups_flat]
                    with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                        low_params = [p.detach().clone() for p in engine.module.parameters()]
                    snapshots.append((params, states, steps, engine.skipped_steps, low_params))
                return snapshots
            finally:
                engine.destroy()

        for step, (expected, actual) in enumerate(zip(run(False), run(True))):
            assert expected[2:4] == actual[2:4], f"step counters differ at step {step}"
            for kind, (expected_group,
                       actual_group) in enumerate(zip((expected[4], *expected[:2]), (actual[4], *actual[:2]))):
                for index, (want, got) in enumerate(zip(expected_group, actual_group)):
                    if not torch.equal(got, want):
                        max_index = (got - want).abs().argmax().item()
                        raise AssertionError(
                            f"kind {kind} index {index} differs at step {step} rank {dist.get_rank()}: "
                            f"low={want.flatten()[max_index].item()},{got.flatten()[max_index].item()} "
                            f"master={expected[0][index].flatten()[max_index].item()},"
                            f"{actual[0][index].flatten()[max_index].item()}")

    def test_zero_grad_discards_pending_invalid_gradient(self):
        skip_if_reflow_training_unsupported()

        def run(reflow):
            torch.manual_seed(1234)
            model = ConditionalGradientModel()
            config = get_variant_config(reflow, "adam")
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": 128}
            config["data_types"] = {"grad_accum_dtype": "fp16"}
            config["zero_optimization"]["reduce_bucket_size"] = 256
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            try:
                torch.manual_seed(900)
                inputs = torch.randn(2, 16, device=engine.device, dtype=torch.float16)
                engine.backward(engine(inputs, True) * float("inf"))
                optimizer.zero_grad()
                engine.backward(engine(inputs, False))
                engine.step()
                params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                return params, states, engine.skipped_steps
            finally:
                engine.destroy()

        expected, actual = run(False), run(True)
        assert expected[2] == actual[2] == 0
        for expected_group, actual_group in zip(expected[:2], actual[:2]):
            for want, got in zip(expected_group, actual_group):
                assert torch.equal(got, want)


class ReentrantGradientModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(16, 16)
        self.shared = torch.nn.Linear(16, 16)
        self.output = torch.nn.Linear(16, 1)

    def forward(self, inputs):
        hidden = self.input(inputs).tanh()
        for _ in range(2):
            hidden = checkpoint(self.shared, hidden, use_reentrant=True).tanh()
        return self.output(hidden).float().square().mean()


@needs_gpu_accelerator
class TestReflowReentrantGradients(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
    @pytest.mark.parametrize("gradient_accumulation_steps, clip, precision, offload_params",
                             [(1, 0., "bf16", False), (1, 1000., "bf16", False), (2, 0.1, "bf16", False),
                              (1, 0.0001, "fp16", False), (1, 0., "fp16", False),
                              pytest.param(4, 0.1, "bf16", True, id="cpu-partitions-bf16"),
                              pytest.param(1, 0., "fp16", True, id="cpu-partitions-fp16")])
    def test_matches_zero_offload(self, optimizer_kind, gradient_accumulation_steps, clip, precision, offload_params,
                                  monkeypatch):
        skip_if_reflow_training_unsupported(optimizer_kind)

        def run(reflow):
            torch.manual_seed(1234)
            model = ReentrantGradientModel()
            config = get_variant_config(reflow, optimizer_kind)
            if offload_params:
                config["zero_optimization"]["offload_param"] = {"device": "cpu", "pin_memory": True}
                monkeypatch.setenv("REFLOW_SINGLE_GRAD_BUFFER", "1" if reflow else "0")
            config["data_types"] = {"grad_accum_dtype": precision}
            dtype = torch.bfloat16
            if precision == "fp16":
                dtype = torch.float16
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "initial_scale_power": 3, "loss_scale_window": 1, "hysteresis": 1}
            config["gradient_accumulation_steps"] = gradient_accumulation_steps
            config["gradient_clipping"] = clip
            config["zero_optimization"]["reduce_bucket_size"] = 256
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            snapshots = []
            try:
                if reflow and offload_params:
                    assert engine.optimizer._single_grad_buffer
                for step in range(3):
                    for micro_step in range(gradient_accumulation_steps):
                        torch.manual_seed(900 + step * gradient_accumulation_steps + micro_step)
                        inputs = torch.randn(2, 16, device=engine.device, dtype=dtype)
                        loss = engine(inputs)
                        if precision == "fp16" and step == 1 and dist.get_rank() == 0:
                            loss = loss * float("inf")
                        engine.backward(loss)
                        engine.step()
                    with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                        published = [p.detach().clone() for p in engine.module.parameters()]
                    params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                    states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                    snapshots.append((published, params, states, engine.get_global_grad_norm(),
                                      engine.optimizer.loss_scale, engine.skipped_steps))
                return snapshots
            finally:
                engine.destroy()

        for step, (expected, actual) in enumerate(zip(run(False), run(True))):
            assert actual[3:] == expected[3:], f"gradient norm, loss scale or skipped steps differ at step {step}"
            for expected_group, actual_group in zip(expected[:3], actual[:3]):
                for want, got in zip(expected_group, actual_group):
                    assert torch.equal(got, want), (f"parameter or optimizer state differs at step {step}: "
                                                    f"max diff {(got - want).abs().max().item()}")

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_unclipped_checkpoint_ready_preserves_forward_weights(self, precision):
        # Ready may finish in backward, but recomputation still owns the published weights.
        skip_if_reflow_training_unsupported()

        class CheckpointedLayers(torch.nn.Sequential):

            def forward(self, inputs):
                inputs = checkpoint(self[0], inputs, use_reentrant=True).tanh()
                inputs = checkpoint(self[1], inputs, use_reentrant=True).tanh()
                return checkpoint(self[0], inputs, use_reentrant=True).float().square().mean()

        def run(reflow):
            torch.manual_seed(731)
            model = CheckpointedLayers(torch.nn.Linear(16, 16, bias=False), torch.nn.Linear(16, 16, bias=False))
            config = get_offload_clip_config(reflow, gradient_clipping=0., sub_group_size=1)
            dtype = torch.bfloat16
            if precision == "fp16":
                dtype = torch.float16
                config["bf16"] = {"enabled": False}
                config["fp16"] = {"enabled": True, "loss_scale": 0.5}
            config["zero_optimization"]["reduce_bucket_size"] = 32
            engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            snapshots = []
            try:
                for step in range(3):
                    if reflow and step:
                        # A short overlap window must still allow a reversible checkpoint preview.
                        opt._reflow_persist_budgets[False] = 0
                        opt._reflow_plan_fused_window()
                    inputs = torch.randn(2, 16, dtype=dtype, device=engine.device, requires_grad=True)
                    loss = engine(inputs)
                    if step == 1 and dist.get_rank() == 0:
                        loss = loss * float("inf")
                    with ExitStack() as patches:
                        if reflow:
                            weights = [param.ds_tensor.clone() for param in model.parameters()]
                            native = opt.optimizer.ds_opt_adam
                            ready = native.reflow_adam_update_params_halfgrad
                            ready_finished = threading.Event()
                            processed = []

                            def observe_ready(*args):
                                result = ready(*args)
                                processed.append(args[8].numel())
                                ready_finished.set()
                                return result

                            patches.enter_context(
                                patch.object(native, "reflow_adam_update_params_halfgrad", observe_ready))
                        engine.backward(loss)
                        if reflow:
                            assert ready_finished.wait(10), "checkpoint Ready was held until step()"
                        if step == 2:
                            # Replace the gradient of the weight that already has a staged Ready.
                            weight = model[1].weight
                            safe_set_local_grad(weight, torch.full_like(safe_get_local_grad(weight), 0.125))
                        if reflow:
                            # The local setter joins outstanding previews. A premature copy
                            # is now visible regardless of worker ordering.
                            get_accelerator().synchronize()
                            for param, original in zip(model.parameters(), weights):
                                assert torch.equal(param.ds_tensor, original)
                        engine.step()
                        if reflow and step == 0:
                            # The tied weight receives two gradients but needs only one Ready.
                            assert sum(processed) == sum(weight.numel() for weight in weights)
                    for param in model.parameters():
                        snapshots.extend([
                            param.ds_tensor.clone(),
                            safe_get_full_fp32_param(param).clone(),
                            safe_get_full_optimizer_state(param, "exp_avg").clone(),
                            safe_get_full_optimizer_state(param, "exp_avg_sq").clone()
                        ])
                steps = [int(opt.optimizer.state[p]["step"]) for p in opt.fp32_partitioned_groups_flat]
                return snapshots, steps, engine.skipped_steps
            finally:
                engine.destroy()

        expected, expected_steps, expected_skips = run(False)
        actual, steps, skips = run(True)
        assert steps == expected_steps and skips == expected_skips == 1
        for want, got in zip(expected, actual):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    @pytest.mark.parametrize("dynamic, failure", [(False, "kernel"), (True, "kernel"), (True, "executor")])
    def test_deferred_ready_failure_aborts_before_persist(self, dynamic, failure):
        # A rank-local error published after the norm decision must abort all ranks
        # before any state, master weight or optimizer step counter is committed.
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = ReentrantGradientModel()
        config = get_offload_clip_config(True, gradient_clipping=0.0001)
        if dynamic:
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "initial_scale_power": 3, "loss_scale_window": 1}
        # Keep repeated uses in separate reduction buckets, as in the ZeRO-3 oracle above.
        config["zero_optimization"]["reduce_bucket_size"] = 256
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            dtype = torch.float16 if dynamic else torch.bfloat16
            inputs = torch.randn(2, 16, device=engine.device, dtype=dtype)
            engine.backward(engine(inputs))
            engine.step()
            optimizer.state_dict()
            masters = optimizer.fp32_partitioned_groups_flat
            snapshots = [(p.detach().clone(), copy.deepcopy(optimizer.optimizer.state[p])) for p in masters]
            engine.backward(engine(inputs))
            native = optimizer.optimizer.ds_opt_adam
            ready = native.reflow_adam_update_params_halfgrad

            scale_before = optimizer.loss_scale
            if dynamic:
                iteration_before = optimizer.loss_scaler.cur_iter

            def fail_on_one_rank(*args, **kwargs):
                if dist.get_rank() == 0 and float(args[13]) > optimizer.loss_scale:
                    raise RuntimeError("injected final Ready failure")
                return ready(*args, **kwargs)

            if failure == "executor" and dist.get_rank() == 0:
                # An executor can fail a Future before the Ready kernel gets a chance to report it.
                failed = Future()
                failed.set_exception(RuntimeError("injected final Ready failure"))
                failure_patch = patch.object(optimizer._bucketwise_update_executor, "submit", return_value=failed)
            else:
                failure_patch = patch.object(native, "reflow_adam_update_params_halfgrad", fail_on_one_rank)
            with failure_patch:
                with pytest.raises(RuntimeError, match="injected final Ready failure|worker failed on another rank"):
                    engine.step()
            assert optimizer.loss_scale == scale_before
            if dynamic:
                assert optimizer.loss_scaler.cur_iter == iteration_before
            for param, (master, state) in zip(masters, snapshots):
                assert torch.equal(param, master)
                now = optimizer.optimizer.state[param]
                assert now["step"] == state["step"]
                for key in ("exp_avg", "exp_avg_sq"):
                    assert torch.equal(now[key], state[key])
        finally:
            engine.destroy()


@needs_gpu_accelerator
class TestReflowNVMeConditionalGradients(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
    @pytest.mark.parametrize("nvme_target", ["offload_optimizer", "offload_param"])
    def test_matches_zero_offload(self, tmpdir, optimizer_kind, nvme_target):
        skip_if_reflow_training_unsupported(optimizer_kind)
        if not deepspeed.ops.__compatible_ops__.get(AsyncIOBuilder.NAME, False):
            pytest.skip("NVMe offload requires the async_io extension")
        # Parameter I/O requires at least 1 MiB per BF16 weight. Optimizer I/O uses the FP32 subgroup.
        width = 768 if nvme_target == "offload_param" else 384

        def run(reflow):
            torch.manual_seed(1234)
            model = ConditionalGradientModel(width)
            config = get_variant_config(reflow, optimizer_kind)
            config["data_types"] = {"grad_accum_dtype": "bf16"}
            config["gradient_accumulation_steps"] = 2
            config["zero_optimization"]["reduce_bucket_size"] = 1_000_000
            config["zero_optimization"][nvme_target] = {
                "device": "nvme",
                "nvme_path": str(tmpdir.join("reflow" if reflow else "zero"))
            }
            if nvme_target == "offload_param":
                # One large weight per subgroup keeps the pinned swap pools small for both runs.
                zero_config = config["zero_optimization"]
                zero_config["sub_group_size"] = width * width
                zero_config[nvme_target].update(max_in_cpu=0, buffer_size=width * width, buffer_count=2)
                zero_config["offload_optimizer"]["pin_memory"] = False
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            snapshots = []
            try:
                if nvme_target == "offload_param":
                    assert any(p.ds_tensor.final_location == "nvme" for p in engine.module.parameters())
                else:
                    assert any(optimizer._swappable_optimizer_subgroup(i) for i in range(len(optimizer.fp16_groups)))
                for step, uses in enumerate(((True, True), (True, False), (False, False), (False, True))):
                    for micro_step, use_optional in enumerate(uses):
                        torch.manual_seed(900 + step * 2 + micro_step)
                        inputs = torch.randn(2, width, device=engine.device, dtype=torch.bfloat16)
                        engine.backward(engine(inputs, use_optional))
                        engine.step()
                    params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                    states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                    # Reading through the public gather also checks the weights Ready published to the swap file.
                    weights = []
                    for param in engine.module.parameters():
                        with deepspeed.zero.GatheredParameters([param]):
                            weights.append(param.detach().cpu().clone())
                    snapshots.append((params, states, weights))
                return snapshots
            finally:
                engine.destroy()

        for step, (expected, actual) in enumerate(zip(run(False), run(True))):
            for expected_group, actual_group in zip(expected, actual):
                for want, got in zip(expected_group, actual_group):
                    assert torch.equal(got, want), f"NVMe parameter or optimizer state differs at step {step}"

    @pytest.mark.parametrize("optimizer_kind", ["adam", "lion"])
    @pytest.mark.parametrize("vectorized", [False, True], ids=["local", "full"])
    def test_local_gradient_access_matches_zero(self, tmpdir, optimizer_kind, vectorized):
        skip_if_reflow_training_unsupported(optimizer_kind)
        if not deepspeed.ops.__compatible_ops__.get(AsyncIOBuilder.NAME, False):
            pytest.skip("NVMe offload requires the async_io extension")
        width = 384

        def run(reflow):
            torch.manual_seed(1234)
            model = ConditionalGradientModel(width)
            config = get_variant_config(reflow, optimizer_kind)
            config["data_types"] = {"grad_accum_dtype": "bf16"}
            config["gradient_clipping"] = 0.1
            config["zero_optimization"]["offload_optimizer"] = {
                "device": "nvme",
                "nvme_path": str(tmpdir.join("local_reflow" if reflow else "local_zero"))
            }
            engine, optimizer, _, _ = deepspeed.initialize(model=model,
                                                           model_parameters=model.parameters(),
                                                           config=config)
            try:
                param = engine.module.always.weight
                group = optimizer.grad_position[optimizer.get_param_id(param)][0]
                assert optimizer._swappable_optimizer_subgroup(group)
                torch.manual_seed(900)
                inputs = torch.randn(2, width, device=engine.device, dtype=torch.bfloat16)
                engine.backward(engine(inputs, True))
                gradient = safe_get_local_grad(param).clone()
                if vectorized:
                    safe_update_full_grad_vectorized([param], lambda g, p: (-0.5 * g).to(torch.bfloat16))
                else:
                    safe_set_local_grad(param, (-0.5 * gradient).to(torch.bfloat16))
                engine.step()
                params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
                states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
                return gradient, params, states
            finally:
                engine.destroy()

        expected = run(False)
        actual = run(True)
        assert torch.equal(expected[0], actual[0])
        for expected_group, actual_group in zip(expected[1:], actual[1:]):
            for want, got in zip(expected_group, actual_group):
                assert torch.equal(want, got)


class TestReflowMaximizeClientInitialization(DistributedTest):
    world_size = 1
    non_daemonic_procs = True

    @pytest.mark.parametrize('optimizer_type', [torch.optim.Adam, torch.optim.AdamW])
    def test_preserves_group_directions(self, optimizer_type):
        skip_if_reflow_training_unsupported()
        model = SimpleModel(hidden_dim=16, nlayers=2)
        params = list(model.parameters())
        optimizer = optimizer_type([{'params': params[:2]}, {'params': params[2:], 'maximize': False}], maximize=True)
        config = get_variant_config(reflow=True, variant='client_optimizer')
        config['zero_force_ds_cpu_optimizer'] = False
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        try:
            actual = engine.optimizer.optimizer
            assert isinstance(actual, ReflowCPUAdam)
            assert [group['maximize'] for group in actual.param_groups] == [True, False]
        finally:
            engine.destroy()


@pytest.mark.parametrize("offload_ratio", [1.0, 0.5])
@needs_gpu_accelerator
class TestReflowMaximizeTraining(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize('adamw_mode', [False, True])
    def test_matches_minimizing_negative_loss(self, adamw_mode, offload_ratio):
        """Negating the loss supplies an independent ascent oracle using the existing descent optimizer; with
        offload_optimizer.ratio below 1 the torch Adam of the device sub-groups takes maximize from the group too."""
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        hidden_dim, nlayers = (16, 2) if offload_ratio == 1.0 else (64, 4)
        initial = SimpleModel(hidden_dim=hidden_dim, nlayers=nlayers)
        batches = make_batches(hidden_dim, count=5)
        results = []
        for reflow in (False, True):
            model = copy.deepcopy(initial)
            if offload_ratio == 1.0:
                config = get_variant_config(reflow, 'client_optimizer')
            else:
                config = get_partial_offload_config(reflow, offload_ratio, "groups")
            config['zero_force_ds_cpu_optimizer'] = False
            if reflow:
                optimizer_type = torch.optim.AdamW if adamw_mode else torch.optim.Adam
                optimizer = optimizer_type(model.parameters(), lr=0.01, weight_decay=0.1, maximize=True)
            else:
                optimizer = DeepSpeedCPUAdam(model.parameters(), lr=0.01, weight_decay=0.1, adamw_mode=adamw_mode)
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
            try:
                losses = []
                for inputs, labels in batches:
                    loss = engine(inputs, labels)
                    engine.backward(loss if reflow else -loss)
                    engine.step()
                    losses.append(loss.detach().clone())
                results.append((losses, [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]))
            finally:
                engine.destroy()
        for expected, actual in zip(results[0][0], results[1][0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for expected, actual in zip(results[0][1], results[1][1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("pin_memory", [False, True])
@pytest.mark.parametrize("offload_param", [False, True])
@needs_gpu_accelerator
class TestReflowInvalidGradient(DistributedTest):
    world_size = [1, 2]

    def test_invalid_step_preserves_parameters_and_state(self, precision, invalid_value, pin_memory, offload_param):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        config = get_variant_config(reflow=True, variant="offload_param" if offload_param else "adam")
        config["zero_optimization"]["offload_optimizer"]["pin_memory"] = pin_memory
        # Submit Ready during backward so overflow must restore an actual parameter preview.
        config["zero_optimization"]["reduce_bucket_size"] = 128
        if precision == "fp16":
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": 128}
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        batches = make_batches(16, count=2, dtype=dtype)
        model = SimpleModel(hidden_dim=16, nlayers=2)
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            loss = engine(*batches[0])
            engine.backward(loss)
            engine.step()
            before_params = [safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()]
            before_states = [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()]
            before_steps = [int(state["step"]) for state in optimizer.optimizer.state.values()]
            with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                before_low_precision = [p.detach().clone() for p in engine.module.parameters()]
            skipped_steps = engine.skipped_steps
            loss = engine(*batches[1])
            if dist.get_rank() == 0:
                loss = loss * invalid_value
            engine.backward(loss)
            with patch.object(optimizer,
                              "_copy_pinned_master_to_device",
                              wraps=optimizer._copy_pinned_master_to_device) as pinned_copy:
                engine.step()
            assert bool(pinned_copy.call_count) == (pin_memory and not offload_param)
            assert engine.skipped_steps == skipped_steps + 1
            assert [int(state["step"]) for state in optimizer.optimizer.state.values()] == before_steps
            for param, before_param, before_state in zip(engine.module.parameters(), before_params, before_states):
                assert torch.equal(safe_get_full_fp32_param(param), before_param)
                assert torch.equal(safe_get_full_optimizer_state(param, "exp_avg"), before_state)
            with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                for param, before_param in zip(engine.module.parameters(), before_low_precision):
                    assert torch.equal(param, before_param)
        finally:
            engine.destroy()


# --------------------------------------------------------------------------- #
# Fused commit (persist_ratio below 1.0)
# --------------------------------------------------------------------------- #
FUSED_ADAM_ARGS = (0.1, 0.8, 0.99, 1e-8, 0.01)  # lr, beta1, beta2, eps, weight_decay


def fused_kernel_inputs(size, dtype, seed=8719):
    torch.manual_seed(seed)
    master = torch.randn(size)
    grad = torch.randn(size, dtype=dtype)
    momentum = torch.randn(size)
    variance = torch.rand(size)
    return master, grad, momentum, variance


def two_pass_reference(native, args, grad, scale, maximize, master, momentum, variance, out_dtype):
    """Ready then Persist on clones of the state: the result a fused commit has to reproduce."""
    state = [tensor.clone() for tensor in (master, momentum, variance)]
    ready_out = torch.empty(grad.numel(), dtype=out_dtype)
    native.reflow_adam_update_params_halfgrad(*args, state[0], grad, state[1], state[2], ready_out, scale, False,
                                              maximize)
    native.reflow_adam_update_state_halfgrad(*args, state[0], grad, state[1], state[2], scale, False, maximize)
    return ready_out, state


@pytest.fixture
def native_adam():
    """The Reflow CPU Adam module with one optimizer registered for the test."""
    skip_unless_reflow_builder(ReflowCPUAdamBuilder)
    native = ReflowCPUAdamBuilder().load()
    yield native


@pytest.fixture(params=[True, False], ids=["adamw", "adam"])
def fused_adam(native_adam, request):
    opt_id = 9021
    native_adam.reflow_create_adam(opt_id, *FUSED_ADAM_ARGS, request.param, False, -1)
    try:
        yield native_adam, (opt_id, 3, *FUSED_ADAM_ARGS, True)
    finally:
        native_adam.reflow_destroy_adam(opt_id)


class TestReflowFusedCommitKernels:

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("maximize", [False, True])
    def test_fused_commit_matches_ready_then_persist(self, fused_adam, dtype, maximize):
        native, args = fused_adam
        # Four commit blocks plus a scalar tail; the partition offset only moves the logged spans.
        size, base, scale = 262151, 5, 0.5
        master, grad, momentum, variance = fused_kernel_inputs(size, dtype)
        ready_out, expected = two_pass_reference(native, args, grad, scale, maximize, master, momentum, variance,
                                                 dtype)

        fused_out = torch.empty(size, dtype=dtype)
        log = native.CommitLog()
        native.reflow_adam_fused_step_halfgrad(*args, master, grad, momentum, variance, fused_out, scale, maximize,
                                               log, base)
        assert torch.equal(fused_out, ready_out)
        for got, want in zip((master, momentum, variance), expected):
            assert torch.equal(got, want)
        assert log.spans() == [(base, size)]

    def test_fused_commit_leaves_blocks_with_invalid_gradients_to_persist(self, fused_adam):
        native, args = fused_adam
        block = 65536
        size, base, scale = 4 * block + 1000, 2 * block + 7, 1.0
        master, grad, momentum, variance = fused_kernel_inputs(size, torch.bfloat16)
        invalid = (70000, size - 1)
        grad[invalid[0]] = float("nan")
        grad[invalid[1]] = float("inf")
        original = [tensor.clone() for tensor in (master, momentum, variance)]
        ready_out, persisted = two_pass_reference(native, args, grad, scale, False, master, momentum, variance,
                                                  torch.bfloat16)

        fused_out = torch.empty(size, dtype=torch.bfloat16)
        log = native.CommitLog()
        native.reflow_adam_fused_step_halfgrad(*args, master, grad, momentum, variance, fused_out, scale, False, log,
                                               base)
        # The low-precision output is the params-only result everywhere, NaN included.
        assert torch.equal(fused_out.view(torch.int16), ready_out.view(torch.int16))
        committed = torch.zeros(size, dtype=torch.bool)
        for start, count in log.spans():
            committed[start - base:start - base + count] = True
        assert not committed[list(invalid)].any()
        assert (~committed).sum() <= 2 * block
        for got, want, before in zip((master, momentum, variance), persisted, original):
            assert torch.equal(got[committed], want[committed])
            assert torch.equal(got[~committed], before[~committed])

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("maximize", [False, True])
    def test_rescale_moves_a_committed_step_to_the_new_scale(self, fused_adam, dtype, maximize):
        native, args = fused_adam
        size, old_scale, new_scale = 70001, 0.5, 2.0
        master, grad, momentum, variance = fused_kernel_inputs(size, dtype)
        fresh = [tensor.clone() for tensor in (master, momentum, variance)]
        fresh_out = torch.empty(size, dtype=dtype)
        native.reflow_adam_fused_step_halfgrad(*args, fresh[0], grad, fresh[1], fresh[2], fresh_out, new_scale,
                                               maximize, native.CommitLog(), 0)

        out = torch.empty(size, dtype=dtype)
        native.reflow_adam_fused_step_halfgrad(*args, master, grad, momentum, variance, out, old_scale, maximize,
                                               native.CommitLog(), 0)
        native.reflow_adam_rescale_halfgrad(*args, master, grad, momentum, variance, out, old_scale, new_scale,
                                            maximize)
        for got, want in zip((master, momentum, variance), fresh):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out.float(), fresh_out.float(), rtol=1e-2, atol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("maximize", [False, True])
    def test_rollback_restores_the_state_before_a_committed_step(self, fused_adam, dtype, maximize):
        native, args = fused_adam
        size, scale = 70001, 0.5
        master, grad, momentum, variance = fused_kernel_inputs(size, dtype)
        original = [tensor.clone() for tensor in (master, momentum, variance)]
        out = torch.empty(size, dtype=dtype)
        native.reflow_adam_fused_step_halfgrad(*args, master, grad, momentum, variance, out, scale, maximize,
                                               native.CommitLog(), 0)
        native.reflow_adam_rollback_halfgrad(*args, master, grad, momentum, variance, scale, maximize)
        for got, want in zip((master, momentum, variance), original):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)

    def test_fp32_gradients_take_the_arithmetic_of_promoted_half_gradients(self, fused_adam):
        """The same gradient values as BF16 and as FP32 give the same master and moments, and the FP32 Ready output
        is the value the BF16 output rounds: the kernels promote a half gradient exactly, so an FP32 one changes
        only the loads and the stores."""
        native, args = fused_adam
        size, scale = 70001, 0.5
        master, grad, momentum, variance = fused_kernel_inputs(size, torch.bfloat16)
        half = [tensor.clone() for tensor in (master, momentum, variance)]
        full = [tensor.clone() for tensor in (master, momentum, variance)]
        half_out = torch.empty(size, dtype=torch.bfloat16)
        full_out = torch.empty(size, dtype=torch.float32)
        native.reflow_adam_fused_step_halfgrad(*args, half[0], grad, half[1], half[2], half_out, scale, False,
                                               native.CommitLog(), 0)
        native.reflow_adam_fused_step_halfgrad(*args, full[0], grad.float(), full[1], full[2], full_out, scale, False,
                                               native.CommitLog(), 0)
        assert torch.equal(full_out.to(torch.bfloat16), half_out)
        for got, want in zip(full, half):
            assert torch.equal(got, want)

    @pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
    def test_low_precision_master_rounds_the_fp32_master_result(self, fused_adam, state_dtype):
        """BF16 weights that are their own master: the kernels compute in FP32 from the same values and round the
        master on the store, so Ready gives the same weights and Persist the FP32-master result rounded to BF16."""
        native, args = fused_adam
        size, scale = 70001, 0.5
        master, grad, momentum, variance = fused_kernel_inputs(size, torch.bfloat16)
        momentum, variance = momentum.to(state_dtype), variance.to(state_dtype)
        low = master.to(torch.bfloat16)
        ready_ref, persisted_ref = two_pass_reference(native, args, grad, scale, False, low.float(), momentum.clone(),
                                                      variance.clone(), torch.bfloat16)
        low_state = [low, momentum.clone(), variance.clone()]
        ready_out = torch.empty(size, dtype=torch.bfloat16)
        native.reflow_adam_update_params_halfgrad(*args, low_state[0], grad, low_state[1], low_state[2], ready_out,
                                                  scale, False, False)
        assert torch.equal(ready_out, ready_ref)
        native.reflow_adam_update_state_halfgrad(*args, low_state[0], grad, low_state[1], low_state[2], scale, False,
                                                 False)
        assert torch.equal(low_state[0], persisted_ref[0].to(torch.bfloat16))
        for got, want in zip(low_state[1:], persisted_ref[1:]):
            assert torch.equal(got, want)

    def test_accumulate_adds_fp32_gradient_slots(self, native_adam):
        dst, src = torch.randn(70001), torch.randn(70001)
        expected = dst + src
        native_adam.reflow_bf16_accumulate(dst, src)
        assert torch.equal(dst, expected)

    def test_commit_log_merges_adjacent_spans_and_erases_undone_ones(self, native_adam):
        log = native_adam.CommitLog()
        for start, size in ((10, 5), (0, 10), (20, 3), (30, 0)):
            log.record(start, size)
        preview = log.spans()
        assert preview == [(0, 15), (20, 3)]
        # A later shard can fill a gap after rescaling has read the preview.
        log.record(15, 5)
        assert log.spans() == [(0, 23)]
        assert preview == [(0, 15), (20, 3)]
        log.erase(12, 10)
        assert log.spans() == [(0, 12), (22, 1)]
        log.clear()
        assert log.spans() == []

    def test_low_precision_optimizer_state_commits_and_rolls_back_within_its_rounding(self, fused_adam):
        """BF16 moments take the same fused pass; undoing a step from rounded moments carries their rounding."""
        native, args = fused_adam
        size, scale = 70000, 1.0
        master, grad, momentum, variance = fused_kernel_inputs(size, torch.bfloat16)
        momentum, variance = momentum.to(torch.bfloat16), variance.to(torch.bfloat16)
        original = [tensor.clone() for tensor in (master, momentum, variance)]
        ready_out, persisted = two_pass_reference(native, args, grad, scale, False, master, momentum, variance,
                                                  torch.bfloat16)
        fused_out = torch.empty(size, dtype=torch.bfloat16)
        log = native.CommitLog()
        native.reflow_adam_fused_step_halfgrad(*args, master, grad, momentum, variance, fused_out, scale, False, log,
                                               0)
        assert torch.equal(fused_out, ready_out)
        for got, want in zip((master, momentum, variance), persisted):
            assert torch.equal(got, want)
        assert log.spans() == [(0, size)]
        native.reflow_adam_rollback_halfgrad(*args, master, grad, momentum, variance, scale, False)
        # The undone update is recomputed from the rounded moments, so the master carries about a percent of
        # the update's magnitude and the moments their own rounding.
        torch.testing.assert_close(master, original[0], rtol=1e-2, atol=1e-2)
        for got, want in zip((momentum, variance), original[1:]):
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


def test_rescale_pass_starts_every_shard_from_the_committed_scale(native_adam):
    """Each shard of a full-partition rescale moves the committed spans from the scale they were committed at."""
    fake = SimpleNamespace(_reflow_commit_logs=[None],
                           _reflow_fused_jobs={},
                           optimizer=SimpleNamespace(ds_opt_adam=native_adam))
    track = ReflowOptimizer_Stage3._reflow_track_fused_job

    def work_item(scale):
        return {
            "sub_group_id": 0,
            "grad_buffer_index": 1,
            "target_step": 3,
            "lr": 0.1,
            "betas": (0.8, 0.99),
            "eps": 1e-8,
            "weight_decay": 0.01,
            "bias_correction": True,
            "maximize": False,
            "combined_scale": 0.5 if scale is None else scale,
        }

    backward = work_item(0.5)
    track(fake, backward, rescale=False)
    backward["commit_log"].record(0, 100)
    shards = [work_item(0.25) for _ in range(3)]
    for shard in shards:
        track(fake, shard, rescale=True)
    assert [shard["rescale_from"] for shard in shards] == [0.5, 0.5, 0.5]
    assert all(shard["committed"] == [(0, 100)] for shard in shards)
    ReflowOptimizer_Stage3._reflow_finish_rescale_pass(fake, 0.25)
    assert fake._reflow_fused_jobs[0]["combined_scale"] == 0.25
    later = work_item(0.25)
    track(fake, later, rescale=False)
    assert "rescale_from" not in later and fake._reflow_fused_jobs[0]["combined_scale"] == 0.25


def test_persist_ratio_search_keeps_the_fastest_share():
    """The search credits an interval to a share after two steps on it, keeps the fastest, then re-probes neighbours."""
    fake = SimpleNamespace(_reflow_search=ReflowOptimizer_Stage3._reflow_new_search(exploit_steps=6),
                           _reflow_search_clipped=None,
                           _reflow_last_step_clipped=False,
                           _reflow_search_step=ReflowOptimizer_Stage3._reflow_search_step)
    observe = ReflowOptimizer_Stage3._reflow_search_observe
    search = fake._reflow_search
    seconds = {1.0: 3.8, 0.5: 3.0, 0.25: 2.9, 0.0: 2.8}
    visited = []
    for _ in range(9):  # two steps per candidate (the time is given, so no unmeasured first step), then exploit
        visited.append(search["current"])
        observe(fake, now=0.0, iteration_time=seconds[search["current"]])
    assert visited == [1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0]
    assert search["current"] == 0.0 and not search["probe"] and search["exploit_left"] == 6
    for _ in range(6):
        observe(fake, now=0.0, iteration_time=seconds[0.0])
    # After the exploit span the neighbours of the kept share are measured again (0.25 and 0.0).
    assert search["probe"] == [2, 3] and search["current"] == 0.25
    for _ in range(4):
        observe(fake, now=0.0, iteration_time=seconds[search["current"]] + (0.5 if search["current"] == 0.0 else 0.0))
    assert search["current"] == 0.25 and search["exploit_left"] == 6


def test_persist_ratio_clipped_search_moves_only_on_clipped_steps_while_the_backward_share_is_kept():
    new_search = ReflowOptimizer_Stage3._reflow_new_search
    fake = SimpleNamespace(_reflow_search=new_search(exploit_steps=100),
                           _reflow_search_clipped=new_search(exploit_steps=100),
                           _reflow_last_step_clipped=False,
                           _reflow_search_step=ReflowOptimizer_Stage3._reflow_search_step)
    observe = ReflowOptimizer_Stage3._reflow_search_observe
    backward, clipped = fake._reflow_search, fake._reflow_search_clipped
    # Every step clips, but the clipped share waits while the backward share is still being probed.
    for _ in range(8):
        fake._reflow_last_step_clipped = True
        observe(fake, now=0.0, iteration_time=3.0)
    assert not backward["probe"] and clipped["probe"] == [0, 1, 2, 3] and clipped["steps_on_current"] == 0
    # Unclipped steps do not count for the clipped share; clipped ones do, two per candidate.
    for _ in range(3):
        fake._reflow_last_step_clipped = False
        observe(fake, now=0.0, iteration_time=3.0)
    assert clipped["steps_on_current"] == 0
    seconds = {1.0: 1.2, 0.5: 1.0, 0.25: 0.9, 0.0: 0.8}
    for _ in range(8):
        fake._reflow_last_step_clipped = True
        observe(fake, now=0.0, iteration_time=seconds[clipped["current"]])
    assert not clipped["probe"] and clipped["current"] == 0.0 and clipped["exploit_left"] == 100
    assert backward["current"] == 1.0  # the backward share was not moved by the clipped measurements


def test_persist_budget_cuts_an_overrun_before_recovering():
    # A shorter forward leaves room for only 300 of the previous 900 elements. Carrying
    # their average into the next plan would leave another 300 queued in front of Ready.
    reduced = reflow_utils.persist_gap_budget(900, 300, missed_deadline=True)
    assert 0 < reduced < 300
    recovered = reflow_utils.persist_gap_budget(reduced, 900, missed_deadline=False)
    assert reduced < recovered < 900
    assert reflow_utils.persist_gap_budget(recovered, 0, missed_deadline=True) == 0
    assert reflow_utils.persist_gap_budget(0, 300, missed_deadline=False) == 150
    assert reflow_utils.persist_gap_budget(900, 300, missed_deadline=True, mandatory=200) == 85
    assert reflow_utils.persist_gap_budget(85, 200, missed_deadline=False, mandatory=200) == 0
    assert reflow_utils.persist_gap_budget(0, 300, missed_deadline=False, mandatory=200) == 50


def get_fused_commit_config(reflow,
                            persist_ratio,
                            precision="bf16",
                            gradient_clipping=0.0,
                            reduce_bucket_size=None,
                            persist_ratio_clipped=None):
    config = get_variant_config(reflow, "adamw")
    config["gradient_clipping"] = gradient_clipping
    # Several subgroups, so the budget splits one of them and leaves others whole.
    config["zero_optimization"]["sub_group_size"] = 1100
    if precision == "fp16":
        config["bf16"] = {"enabled": False}
        config["fp16"] = {"enabled": True, "loss_scale": 0.5}
    if reduce_bucket_size is not None:
        config["zero_optimization"]["reduce_bucket_size"] = reduce_bucket_size
    if reflow:
        config["zero_optimization"]["reflow"] = {"persist_ratio": persist_ratio}
        if persist_ratio_clipped is not None:
            config["zero_optimization"]["reflow"]["persist_ratio_clipped"] = persist_ratio_clipped
    return config


@pytest.mark.parametrize(("gradient_clipping", "loss_scale", "reflow", "expected"), [
    (0.0, None, {}, ("gap", "gap")),
    (1.0, None, {}, (1.0, 1.0)),
    (0.0, 0, {}, (1.0, 1.0)),
    (1.0, None, {
        "persist_ratio": "gap"
    }, ("gap", "gap")),
    (1.0, None, {
        "persist_ratio_clipped": 0.0
    }, (1.0, 0.0)),
],
                         ids=["unclipped", "clipped", "dynamic-scale", "clipped-asked", "clipped-share-only"])
@needs_gpu_accelerator
class TestReflowDefaultPersistRatio(DistributedTest):
    world_size = 1

    def test_unset_share_keeps_two_passes_when_the_scale_can_change(self, gradient_clipping, loss_scale, reflow,
                                                                    expected):
        """The default "gap" applies with clipping off and a fixed loss scale. DeepSpeed clips at 1.0 by
        default, and a clipped or rescaled step rounds a fused commit differently, so an unset share keeps
        the two-pass update there; a share that was set is kept."""
        skip_if_reflow_training_unsupported()
        if loss_scale is not None and not get_accelerator().is_fp16_supported():
            pytest.skip("the accelerator does not support FP16")
        model = SimpleModel(hidden_dim=16, nlayers=2)
        config = get_variant_config(True, "adamw")
        config["gradient_clipping"] = gradient_clipping
        config["zero_optimization"]["reflow"] = reflow
        if loss_scale is not None:
            config["bf16"] = {"enabled": False}
            config["fp16"] = {"enabled": True, "loss_scale": loss_scale}
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            assert optimizer._reflow_persist_ratios == expected
            assert optimizer._reflow_fused_enabled == any(ratio != 1.0 for ratio in expected)
        finally:
            engine.destroy()


@pytest.mark.parametrize("persist_ratio", [0.0, 0.5])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@needs_gpu_accelerator
class TestReflowFusedCommitMatchesZeroOffload(DistributedTest):
    world_size = [1, 2]

    def test_training_matches(self, persist_ratio, precision):
        skip_if_reflow_training_unsupported()
        if precision == "fp16" and not get_accelerator().is_fp16_supported():
            pytest.skip("the accelerator does not support FP16")
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=4, dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, persist_ratio, precision),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        plans = []
        actual = train_and_collect(
            copy.deepcopy(model),
            get_fused_commit_config(True, persist_ratio, precision),
            batches,
            on_initialize=lambda engine: plans.append(list(engine.optimizer._reflow_fused_from)),
            state_keys=FUSED_STATE_KEYS)
        assert any(start is not None for start in plans[0])
        assert_collected_equal(expected, actual)


@pytest.mark.parametrize("persist_ratio", [1.0, 0.5], ids=["two-pass", "half-fused"])
@needs_gpu_accelerator
class TestReflowAdaptiveReadyPreview(DistributedTest):
    world_size = 1

    def test_backward_ready_stops_while_clipping_keeps_triggering(self, persist_ratio):
        """Five clipped steps, then two that are not. Backward runs Ready until four previews in a row were
        discarded, leaves the ranges to step() from then on, and runs it again after a step that kept its scale."""
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=7)
        clipped_steps = 5

        def config(reflow, ready_preview="adaptive"):
            # Parameters above the shard size, so every reduced bucket reaches Ready during backward.
            config = get_fused_commit_config(reflow, persist_ratio, gradient_clipping=0.1, reduce_bucket_size=256)
            if reflow:
                config["zero_optimization"]["reflow"]["ready_preview"] = ready_preview
            return config

        def stop_clipping_after(engine, ready_batches=None):
            optimizer, backward, step = engine.optimizer, engine.backward, engine.step
            steps = []

            def backward_then_count(*args, **kwargs):
                result = backward(*args, **kwargs)
                if ready_batches is not None:
                    optimizer._bucketwise_drain_enq_executor()
                    ready_batches.append(len(optimizer._bucketwise_inflight_futures))
                return result

            def step_then_relax(*args, **kwargs):
                result = step(*args, **kwargs)
                steps.append(None)
                if len(steps) == clipped_steps:
                    optimizer.clip_grad = 1e9
                return result

            engine.backward, engine.step = backward_then_count, step_then_relax

        expected = train_and_collect(copy.deepcopy(model),
                                     config(False),
                                     batches,
                                     on_initialize=stop_clipping_after,
                                     state_keys=FUSED_STATE_KEYS)
        ready_batches = []
        actual = train_and_collect(copy.deepcopy(model),
                                   config(True),
                                   batches,
                                   on_initialize=lambda engine: stop_clipping_after(engine, ready_batches),
                                   state_keys=FUSED_STATE_KEYS)
        # Steps 1-4 preview and are clipped. Step 5 is clipped without a preview, step 6 keeps its scale
        # without one, and step 7 previews again.
        assert [count > 0 for count in ready_batches] == [True, True, True, True, False, False, True]
        if persist_ratio == 1.0:
            assert_collected_equal(expected, actual)
        else:
            # With a fused share, every previewed clipped step moved committed state to the final scale, which
            # rounds differently from one update (TestReflowFusedCommitClipping measures that against
            # ZeRO-Offload). The option only changes where the later steps compute their ranges, so compare the
            # state with the same share previewing every step: the steps that ran without a preview are fresh
            # updates at the final scale and agree with its rescaled ones to rounding.
            assert_collected_equal(expected, actual, keys=("losses", ))
            always = train_and_collect(copy.deepcopy(model),
                                       config(True, ready_preview="always"),
                                       batches,
                                       on_initialize=stop_clipping_after,
                                       state_keys=FUSED_STATE_KEYS)
            assert_collected_close(always, actual, {key: (1e-5, 1e-6) for key in ("fp32_params", *FUSED_STATE_KEYS)})


@needs_gpu_accelerator
class TestReflowBucketRemainderStartsReady(DistributedTest):
    world_size = 1

    def test_reduced_bucket_starts_ready_for_at_least_half_a_shard(self):
        """A reduced bucket of this model holds one layer: more than half a shard, less than a whole one. Its Ready
        starts with the bucket instead of waiting for the next bucket or for step(), and training still matches
        ZeRO-Offload."""
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=3)
        reduce_bucket_size = 1500
        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, 1.0, reduce_bucket_size=reduce_bucket_size),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        pending_after_backward = []

        def watch_backward(engine):
            optimizer, backward = engine.optimizer, engine.backward

            def backward_then_record_pending(*args, **kwargs):
                result = backward(*args, **kwargs)
                optimizer._bucketwise_drain_enq_executor()
                pending_after_backward.extend(optimizer._bucketwise_pending_elems_by_group)
                return result

            engine.backward = backward_then_record_pending

        actual = train_and_collect(copy.deepcopy(model),
                                   get_fused_commit_config(True, 1.0, reduce_bucket_size=reduce_bucket_size),
                                   batches,
                                   on_initialize=watch_backward,
                                   state_keys=FUSED_STATE_KEYS)
        # The shard is one reduce bucket here. Only a sub-group's remainder below half of it may wait for step().
        assert pending_after_backward and 2 * max(pending_after_backward) < reduce_bucket_size
        assert_collected_equal(expected, actual)


@needs_gpu_accelerator
class TestReflowFusedCommitSearch(DistributedTest):
    world_size = 1

    def test_search_probes_every_share_and_matches_zero_offload(self):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=12)
        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, "search"),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        actual = train_and_collect(copy.deepcopy(model),
                                   get_fused_commit_config(True, "search"),
                                   batches,
                                   state_keys=FUSED_STATE_KEYS)
        search = actual["optimizer"]._reflow_search
        # 1 unmeasured step + 4 shares x 2 steps: the first round is complete and a share was kept.
        assert not search["probe"] and search["exploit_left"] > 0 and len(search["times"]) == 4
        assert_collected_equal(expected, actual)


@needs_gpu_accelerator
class TestReflowFusedCommitClippedSearch(DistributedTest):
    world_size = 1

    def test_clipped_share_is_searched_on_clipped_steps(self):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=20)
        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, "search", gradient_clipping=0.1),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        actual = train_and_collect(copy.deepcopy(model),
                                   get_fused_commit_config(True, "search", gradient_clipping=0.1),
                                   batches,
                                   state_keys=FUSED_STATE_KEYS)
        optimizer = actual["optimizer"]
        backward, clipped = optimizer._reflow_search, optimizer._reflow_search_clipped
        # Every step clips at this threshold: 1 + 8 steps probe the backward share, 8 more the clipped share.
        assert not backward["probe"] and len(backward["times"]) == 4
        assert not clipped["probe"] and len(clipped["times"]) == 4 and clipped["exploit_left"] > 0
        assert expected["skipped_steps"] == actual["skipped_steps"] == 0
        assert_collected_close(expected, actual, {
            "losses": (1e-4, 1e-5),
            "fp32_params": (1e-4, 1e-5),
            "exp_avg": (1e-4, 1e-5),
            "exp_avg_sq": (1e-3, 1e-9)
        })


@needs_gpu_accelerator
class TestReflowFusedCommitGapBudget(DistributedTest):
    world_size = [1, 2]

    def test_budget_follows_the_measured_gap(self):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=4)
        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, "gap"),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        captured = {}

        def plant_measurements(engine):
            # A commit that covers a third of the elements in the measured gap leaves the rest to backward.
            optimizer = engine.optimizer
            captured["budget"] = sum(optimizer._reflow_fusable_counts) / 3
            # Only clipped steps have been measured. The first ordinary step should
            # use that estimate until it can measure its own commit.
            optimizer._reflow_persist_budgets[True] = captured["budget"]
            optimizer._reflow_plan_fused_window()
            captured["plan"] = list(optimizer._reflow_fused_from)

        actual = train_and_collect(copy.deepcopy(model),
                                   get_fused_commit_config(True, "gap"),
                                   batches,
                                   on_initialize=plant_measurements,
                                   state_keys=FUSED_STATE_KEYS)
        assert any(start is not None for start in captured["plan"])
        optimizer = actual["optimizer"]
        assert optimizer._reflow_persist_budgets[True] == captured["budget"]
        assert 0 <= optimizer._reflow_persist_budgets[False] <= sum(optimizer._reflow_fusable_counts)
        assert_collected_equal(expected, actual)

    def test_rank_local_budgets_recover_from_an_empty_commit(self):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=2)
        batches = make_batches(32, count=4)
        rank = dist.get_rank()

        def set_deadline(engine, step):
            opt = engine.optimizer
            if step in (1, 2):
                _, future, _ = opt._reflow_last_commit
                started, elapsed, _ = future.result()
                opt._reflow_window_first_task_at = started + elapsed * (0.5 if rank else 0)
            if step == 2:
                assert (opt._reflow_persist_budgets[False] > 0) == bool(rank)
            if step == 3 and rank == 0:
                _, future, started = opt._reflow_last_commit
                assert future is None and opt._last_state_update_future is None
                assert opt._reflow_persist_budgets[False] == 0
                opt._reflow_window_first_task_at = started + 256 / opt._reflow_persist_rate

        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, "gap"),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        actual = train_and_collect(model,
                                   get_fused_commit_config(True, "gap"),
                                   batches,
                                   before_step=set_deadline,
                                   state_keys=FUSED_STATE_KEYS)
        opt = actual["optimizer"]
        if rank == 0:
            assert opt._reflow_persist_budgets[False] == pytest.approx(128, abs=0.1)
        assert all(int(state["step"]) == len(batches) for state in opt.optimizer.state.values())
        assert_collected_equal(expected, actual)

    def test_clipped_and_unclipped_steps_keep_separate_budgets(self):
        # Alternating the scale must not let one final pass replace the budget for the next backward.
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=6)

        def alternate(engine, step):
            engine.optimizer.clip_grad = 0.1 if step % 2 else 1.e6

        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False, "gap", gradient_clipping=0.1),
                                     batches,
                                     before_step=alternate,
                                     state_keys=FUSED_STATE_KEYS)
        observations = []

        def observe(engine, step):
            alternate(engine, step)
            observations.append(engine.optimizer._reflow_persist_budgets.copy())

        actual = train_and_collect(copy.deepcopy(model),
                                   get_fused_commit_config(True, "gap", gradient_clipping=0.1),
                                   batches,
                                   before_step=observe,
                                   state_keys=FUSED_STATE_KEYS)
        # The first normal commit is measured in step two, the first clipped commit in step three.
        assert observations[2][False] is not None and observations[2][True] is None
        assert observations[3][False] == observations[2][False] and observations[3][True] is not None
        assert observations[4][True] == observations[3][True]
        assert_collected_close(expected, actual, {
            "losses": (1e-4, 1e-5),
            "fp32_params": (1e-4, 1e-5),
            "exp_avg": (1e-4, 1e-5),
            "exp_avg_sq": (1e-3, 1e-9)
        })


@pytest.mark.parametrize(("persist_ratio", "persist_ratio_clipped"), [(0.0, None), (0.5, None), (1.0, 0.0), (0.5, 0.0),
                                                                      (0., 0.5), (0., 1.)],
                         ids=["fused", "half", "clipped-only", "half-then-all", "more_persist", "all_persist"])
@needs_gpu_accelerator
class TestReflowFusedCommitClipping(DistributedTest):
    world_size = 1

    def test_clipped_step_moves_committed_state_to_the_final_scale(self, persist_ratio, persist_ratio_clipped):
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=1)
        # Several Ready shards per subgroup, so the rescale pass flushes each subgroup more than once.
        expected = train_and_collect(copy.deepcopy(model),
                                     get_fused_commit_config(False,
                                                             persist_ratio,
                                                             gradient_clipping=0.1,
                                                             reduce_bucket_size=256),
                                     batches,
                                     state_keys=FUSED_STATE_KEYS)
        rescales, fused_calls = [], []
        captured = {}

        def count_rescales(engine):
            native = engine.optimizer.optimizer.ds_opt_adam
            captured["native"], captured["rescale"] = native, native.reflow_adam_rescale_halfgrad
            captured["fused"] = native.reflow_adam_fused_step_halfgrad

            def rescale(*args):
                rescales.append(args)
                return captured["rescale"](*args)

            def fused(*args):
                fused_calls.append(args)
                return captured["fused"](*args)

            native.reflow_adam_rescale_halfgrad = rescale
            native.reflow_adam_fused_step_halfgrad = fused

        try:
            actual = train_and_collect(copy.deepcopy(model),
                                       get_fused_commit_config(True,
                                                               persist_ratio,
                                                               gradient_clipping=0.1,
                                                               reduce_bucket_size=256,
                                                               persist_ratio_clipped=persist_ratio_clipped),
                                       batches,
                                       on_initialize=count_rescales,
                                       state_keys=FUSED_STATE_KEYS)
        finally:
            if captured:
                captured["native"].reflow_adam_rescale_halfgrad = captured["rescale"]
                captured["native"].reflow_adam_fused_step_halfgrad = captured["fused"]
        # Only state committed during backward needs the rescale; the clipped share commits in the final pass.
        assert bool(rescales) == (persist_ratio < 1.0)
        assert fused_calls, "the fused kernel must have committed state"
        assert expected["skipped_steps"] == actual["skipped_steps"] == 0
        assert torch.equal(expected["losses"][0], actual["losses"][0])
        # The one-pass rescale differs from a fresh step by rounding; the second moment of a first step
        # is small against the term that is undone, so it carries the largest relative error.
        assert_collected_close(expected, actual, {
            "fp32_params": (1e-5, 1e-6),
            "exp_avg": (1e-5, 1e-6),
            "exp_avg_sq": (1e-3, 1e-9)
        })


@pytest.mark.parametrize("reduce_bucket_size", [128, 1_000_000], ids=["flushed", "pending"])
@needs_gpu_accelerator
class TestReflowFusedCommitEditedGradient(DistributedTest):
    world_size = 1

    def test_edited_gradient_steps_once(self, reduce_bucket_size):
        """A gradient set after backward replaces this range's fused commit, whether its Ready ran or is pending."""
        skip_if_reflow_training_unsupported()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        batches = make_batches(32, count=1)
        # Reflow keeps its gradient slots in the model dtype, so give both engines a value that dtype holds exactly.
        value = (torch.randn(32 * 32, generator=torch.Generator().manual_seed(8719)) * 0.1).to(torch.bfloat16).float()

        def run(reflow):
            copied = copy.deepcopy(model)
            engine, optimizer, _, _ = deepspeed.initialize(model=copied,
                                                           model_parameters=copied.parameters(),
                                                           config=get_fused_commit_config(
                                                               reflow, 0.0, reduce_bucket_size=reduce_bucket_size))
            try:
                params = list(engine.module.parameters())
                edited = params[0]
                assert edited.partition_numel() == value.numel()
                engine.backward(engine(*batches[0]))
                if reflow:
                    sub_group_id, offset, numel = optimizer.grad_position[optimizer.get_param_id(edited)]
                    optimizer._bucketwise_drain_enq_executor()
                    pending = (offset, numel) in optimizer._bucketwise_pending_ranges_by_group[sub_group_id]
                    if reduce_bucket_size > 128:
                        assert pending, "the small model must leave this range to the step"
                    else:
                        optimizer._bucketwise_wait_inflight_updates()
                        assert not pending and reflow_utils.intersect_ranges(
                            optimizer._reflow_commit_logs[sub_group_id].spans(), offset,
                            numel), "the Ready of this range must have committed during backward"
                safe_set_local_grad(edited, value.to(engine.device))
                engine.step()
                assert engine.skipped_steps == 0
                return master_and_moments(params)
            finally:
                engine.destroy()

        expected, actual = run(False), run(True)
        for want_group, got_group in zip(expected, actual):
            for want, got in zip(want_group, got_group):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@needs_gpu_accelerator
class TestReflowFusedCommitSkippedStep(DistributedTest):
    world_size = 1

    def test_skipped_step_rolls_back_committed_state(self, precision):
        skip_if_reflow_training_unsupported()
        if precision == "fp16" and not get_accelerator().is_fp16_supported():
            pytest.skip("the accelerator does not support FP16")
        torch.manual_seed(1234)
        config = get_fused_commit_config(True, "gap", precision)
        # Ready during backward, so the skipped step finds committed state to undo.
        config["zero_optimization"]["reduce_bucket_size"] = 128
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        batches = make_batches(32, count=2, dtype=dtype)
        model = SimpleModel(hidden_dim=32, nlayers=3)
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            params = list(engine.module.parameters())

            def snapshot():
                return master_and_moments(params)

            engine.backward(engine(*batches[0]))
            engine.step()
            before = snapshot()
            before_steps = [int(state["step"]) for state in optimizer.optimizer.state.values()]
            skipped_steps = engine.skipped_steps
            # Force a fused preview while retaining the previous successful Persist measurement.
            optimizer._reflow_persist_budgets[True] = 0
            optimizer._reflow_plan_fused_window()
            _, future, _ = optimizer._reflow_last_commit
            started, elapsed, _ = future.result()
            engine.backward(engine(*batches[1]))
            assert optimizer._reflow_fused_jobs, "backward must have committed state"
            # An invalid gradient written through the local gradient API first undoes that parameter's
            # commit; the overflow it causes undoes every other one.
            edited = params[0]
            safe_set_local_grad(edited, torch.full((edited.partition_numel(), ), float("nan"), device=engine.device))
            optimizer._reflow_window_first_task_at = started + 2 * elapsed
            engine.step()
            assert engine.skipped_steps == skipped_steps + 1
            assert optimizer._reflow_last_commit is None
            assert optimizer._reflow_window_first_task_at is None
            assert all(start is None for start in optimizer._reflow_fused_from)
            assert [int(state["step"]) for state in optimizer.optimizer.state.values()] == before_steps
            assert not optimizer._reflow_fused_jobs
            for want_group, got_group in zip(before, snapshot()):
                for want, got in zip(want_group, got_group):
                    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            with deepspeed.zero.GatheredParameters(params):
                for param, master in zip(params, snapshot()[0]):
                    assert torch.equal(param.detach().float(), master.to(dtype).float().view_as(param))
        finally:
            engine.destroy()


@needs_gpu_accelerator
class TestReflowFusedCommitReentrantGradients(DistributedTest):
    world_size = 1

    def test_second_gradient_replaces_a_committed_step(self):
        skip_if_reflow_training_unsupported()

        def run(reflow):
            torch.manual_seed(1234)
            model = ReentrantGradientModel()
            config = get_fused_commit_config(reflow, 0.0)
            config["zero_optimization"]["reduce_bucket_size"] = 256
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            try:
                for step in range(3):
                    torch.manual_seed(900 + step)
                    inputs = torch.randn(2, 16, device=engine.device, dtype=torch.bfloat16)
                    engine.backward(engine(inputs))
                    engine.step()
                return ([safe_get_full_fp32_param(p).clone() for p in engine.module.parameters()],
                        [safe_get_full_optimizer_state(p, "exp_avg").clone() for p in engine.module.parameters()])
            finally:
                engine.destroy()

        for expected_group, actual_group in zip(run(False), run(True)):
            for want, got in zip(expected_group, actual_group):
                torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


class TestReflowFusedCommitLionFallsBack(DistributedTest):
    world_size = 1
    non_daemonic_procs = True

    def test_lion_keeps_the_two_pass_update(self):
        skip_unless_reflow_builder(ReflowCPULionBuilder)
        model = SimpleModel(hidden_dim=16, nlayers=2)
        config = get_variant_config(True, "lion")
        config["zero_optimization"]["reflow"] = {"persist_ratio": 0.5}
        engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            assert isinstance(optimizer.optimizer, ReflowCPULion)
            assert not optimizer._reflow_fused_enabled
            assert all(start is None for start in optimizer._reflow_fused_from)
        finally:
            engine.destroy()
