# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Reflow utilities: NUMA-aware CPU-core/affinity planning for the optimizer worker threads,
plus small contiguous-range helpers for the bucketwise pipeline. These are pure
helpers that hold no optimizer state, so they live in a separate module from the
optimizer itself.
"""

import os
import socket

import psutil

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.utils import logger


def resolve_available_cores():
    """Return (total_cpus, available_cores) honoring an existing process affinity."""
    try:
        current_process = psutil.Process()
        current_affinity = current_process.cpu_affinity()
        if current_affinity:
            # Process is already pinned (taskset/numactl) - only use those cores.
            return len(current_affinity), sorted(current_affinity)
        total_cpus = psutil.cpu_count(logical=False)
        return total_cpus, list(range(total_cpus))
    except (AttributeError, psutil.AccessDenied):
        total_cpus = psutil.cpu_count(logical=False) if hasattr(psutil, 'cpu_count') else 1
        total_cpus = total_cpus if total_cpus and total_cpus > 0 else 1
        return total_cpus, list(range(total_cpus))


def numa_cores_by_id():
    """Return {numa_node_id: [cores]} for non-empty nodes. The key is the real system NUMA node
    id (so a GPU's NUMA node maps directly into this dict); empty/HBM nodes are dropped."""
    try:
        from deepspeed.utils.numa import get_numa_cores
        raw = get_numa_cores() or []
    except Exception:
        return {}
    return {nid: sorted(int(c) for c in cores) for nid, cores in enumerate(raw) if cores}


def gpu_input_count():
    """Number of local GPUs/processes the job was launched with (the 'GPU input'), matching the
    num_local_procs DeepSpeed uses for --bind_cores_to_rank core binding. The DeepSpeed launcher
    exports it as LOCAL_SIZE; torchrun exports LOCAL_WORLD_SIZE; otherwise fall back to the world
    size or the visible device count. This drives the per-rank core split."""
    for var in ("LOCAL_SIZE", "LOCAL_WORLD_SIZE"):
        value = os.environ.get(var)
        if value is not None:
            try:
                count = int(value)
                if count > 0:
                    return count
            except ValueError:
                pass
    try:
        if dist.is_initialized():
            return max(1, dist.get_world_size())
    except Exception:
        pass
    try:
        return max(1, get_accelerator().device_count())
    except Exception:
        return 1


def gpu_numa_node_for_device(device_index):
    """Return the NUMA node id that a CUDA device's PCIe link is physically attached to, or -1
    if unknown. Reads the device's PCI address numa_node from sysfs, with an NVML memory-affinity
    fallback, so each rank binds to its GPU's real node instead of a positional guess."""
    bdf = None
    try:
        import torch
        p = torch.cuda.get_device_properties(device_index)  #ignore-cuda
        bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as fh:
            node = int(fh.read().strip())
        if node >= 0:
            return node
    except Exception:
        pass
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByPciBusId(bdf) if bdf \
            else pynvml.nvmlDeviceGetHandleByIndex(device_index)
        affinity = pynvml.nvmlDeviceGetMemoryAffinity(handle, 8, 0)
        bits = 0
        for word, value in enumerate(affinity):
            bits |= (int(value) << (64 * word))
        for node in range(256):
            if bits & (1 << node):
                return node
    except Exception:
        pass
    return -1


def gpu_pci_id(device_index):
    """Return a unique integer key for a CUDA device's real PCI address (domain/bus/device), used
    to order GPUs deterministically across ranks; -1 if unavailable."""
    try:
        import torch
        p = torch.cuda.get_device_properties(device_index)  #ignore-cuda
        return (int(p.pci_domain_id) << 24) | (int(p.pci_bus_id) << 16) | (int(p.pci_device_id) << 8)
    except Exception:
        return -1


def resolve_gpu_numa_assignment(local_rank, local_world_size):
    """Where this rank's GPU sits among the job's GPUs on this host.

    Returns ``(gpu_node, gpus_on_node, position_on_node, host_ranks, host_position)``: the NUMA node of this
    rank's GPU (from the PCIe topology), how many of the job's GPUs on this host share that node and this GPU's
    index among them, and how many ranks the job runs on this host and this rank's index among them when they
    are ordered by GPU node and PCI id. The first three are ``None`` when the topology cannot be read, the last
    two when the rank count cannot be derived.

    Preferred path: when distributed is initialized, every participating rank exchanges
    (host, gpu-pci-id, gpu-numa-node), so a host's cores are divided only among the job's GPUs on that host -
    correct for any number of physical GPUs and any CUDA_VISIBLE_DEVICES layout. Fallback: the locally visible
    devices.
    """
    # Distributed gate: globally consistent on every rank (same dist state, same world size), so all
    # ranks take the same branch here.
    try:
        distributed = dist.is_initialized() and dist.get_world_size() > 1
    except Exception:
        distributed = False

    if distributed:
        # Every rank must reach the collective, even when its topology is unreadable.
        # Use a sentinel for missing topology and choose the fallback after the exchange.
        import socket
        import zlib
        import torch
        try:
            host_id = zlib.crc32(socket.gethostname().encode()) & 0x7fffffff
        except Exception:
            host_id = -1
        try:
            my_dev = get_accelerator().current_device()
        except Exception:
            my_dev = local_rank if local_rank is not None and local_rank >= 0 else 0
        my_node = gpu_numa_node_for_device(my_dev)
        my_pci = gpu_pci_id(my_dev)
        row = [int(host_id), int(my_pci), int(my_node)]
        local_t = torch.tensor(row, dtype=torch.long, device=get_accelerator().current_device_name())
        gathered = [torch.zeros_like(local_t) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, local_t)
        rows = [g.detach().cpu().tolist() for g in gathered]
        # This host's ranks ordered by GPU node, then PCI id (the rank breaks ties): ranks whose GPUs share a
        # node are neighbours, so a rank takes its own node's share of the host whenever the GPUs allow.
        peers = sorted((node, pci, index) for index, (host, pci, node) in enumerate(rows) if host == host_id)
        host_ranks = len(peers)
        host_position = [index for _, _, index in peers].index(dist.get_rank())
        if my_node < 0 or my_pci < 0:
            return None, None, None, host_ranks, host_position
        # Only this host's GPUs on my NUMA node, ordered by PCI id for a stable split.
        same = sorted(pci for h, pci, node in rows if h == host_id and node == my_node and pci >= 0)
        if my_pci in same:
            return my_node, len(same), same.index(my_pci), host_ranks, host_position
        return my_node, None, None, host_ranks, host_position
    # Single-process (non-distributed) fallback: no collective here, so an early return is safe.
    # Derive co-location from the locally-visible job GPUs.
    try:
        if not get_accelerator().is_available():
            return None, None, None, None, None
        try:
            my_dev = get_accelerator().current_device()
        except Exception:
            my_dev = local_rank if local_rank is not None and local_rank >= 0 else 0
        my_node = gpu_numa_node_for_device(my_dev)
        visible = get_accelerator().device_count()
        count = local_world_size if (local_world_size and local_world_size > 0) else visible
        count = min(count, visible)
        host_ranks = host_position = None
        if count > 0 and local_rank is not None and 0 <= local_rank < count:
            rank_to_node = {r: gpu_numa_node_for_device(r) for r in range(count)}
            order = sorted(range(count), key=lambda r: (rank_to_node[r], r))
            host_ranks, host_position = count, order.index(local_rank)
            if my_node >= 0 and all(node_id >= 0 for node_id in rank_to_node.values()):
                co_located = sorted(r for r, node_id in rank_to_node.items() if node_id == my_node)
                if local_rank in co_located:
                    return my_node, len(co_located), co_located.index(local_rank), host_ranks, host_position
        if my_node < 0:
            return None, None, None, host_ranks, host_position
        return my_node, None, None, host_ranks, host_position
    except Exception:
        return None, None, None, None, None


def divide_host_cores(node_cores_by_id, count, position, physical=False):
    """The ``position``-th of ``count`` equal shares of the host's CPUs, taken node after node.

    The CPUs are ordered node by node (a node's SMT siblings with it), so a share is one node, or part of
    one, whenever the counts allow, and straddles two nodes only when they do not. Physical placement shares
    whole cores.
    """
    host = [cpu for node in sorted(node_cores_by_id) for cpu in node_cores_by_id[node]]
    if count <= 1 or not host:
        return host
    if physical:
        return partition_physical_cpus(host, count, position)
    base, remainder = divmod(len(host), count)
    start = position * base + min(position, remainder)
    share = host[start:start + base + (position < remainder)]
    return share or [host[position % len(host)]]


def physical_cpu_groups(cpus):
    """Group available CPU IDs by the Linux package/core topology, without adding unavailable siblings."""
    groups = {}
    for cpu in sorted(cpus):
        topology = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        try:
            with open(f"{topology}/physical_package_id") as handle:
                package = int(handle.read())
            with open(f"{topology}/core_id") as handle:
                core = int(handle.read())
        except (OSError, ValueError) as error:
            raise ValueError("Reflow physical CPU placement requires readable Linux CPU topology") from error
        groups.setdefault((package, core), []).append(cpu)
    return list(groups.values())


def partition_physical_cpus(cpus, ranks, position):
    """Assign whole physical cores, sharing only when there are fewer cores than ranks."""
    groups = physical_cpu_groups(cpus)
    if len(groups) < ranks:
        return list(groups[position % len(groups)])
    base, remainder = divmod(len(groups), ranks)
    start = position * base + min(position, remainder)
    count = base + (position < remainder)
    return [cpu for group in groups[start:start + count] for cpu in group]


def split_cpu_worker_cores(rank_cores,
                           node_groups,
                           main_thread_cores,
                           main_thread_core_type="logical",
                           worker_core_type="logical"):
    """Reserve main CPUs and keep worker masks within the rank's CPU and NUMA boundaries."""
    physical_groups = None
    if main_thread_core_type == "physical" or worker_core_type == "physical":
        physical_groups = physical_cpu_groups(rank_cores)
    if main_thread_core_type == "physical":
        count = min(main_thread_cores, max(1, len(physical_groups) - 1))
        main_cores = [cpu for group in physical_groups[:count] for cpu in group]
    else:
        count = min(max(1, int(main_thread_cores)), max(1, len(rank_cores) - 1))
        main_cores = rank_cores[:count]
    main_set = set(main_cores)
    worker_set = set(rank_cores) - main_set
    if worker_core_type == "physical":
        worker_set = set()
        for group in physical_groups:
            available = [cpu for cpu in group if cpu not in main_set]
            if available:
                worker_set.add(available[0])
        if not worker_set:
            worker_set.add(physical_groups[0][0])
    node_worker_groups = [[cpu for cpu in group if cpu in worker_set] for group in node_groups]
    node_worker_groups = [group for group in node_worker_groups if group]
    if not node_worker_groups:
        node_worker_groups = [rank_cores]
    worker_cores = [cpu for group in node_worker_groups for cpu in group]
    return main_cores, node_worker_groups, worker_cores


def heuristic_rank_cores(numa_nodes, local_rank, local_world_size, physical=False):
    """Positional NUMA assignment used only when the real GPU->NUMA topology is unavailable."""
    if not numa_nodes:
        total = psutil.cpu_count(logical=False) or 1
        return list(range(total))
    n_nodes = len(numa_nodes)
    if local_rank < 0:
        return sorted(c for node in numa_nodes for c in node)
    if local_world_size <= n_nodes:
        nodes_per_rank = max(1, n_nodes // max(1, local_world_size))
        start = (local_rank * nodes_per_rank) % n_nodes
        chosen = [numa_nodes[(start + k) % n_nodes] for k in range(nodes_per_rank)]
        return sorted(c for node in chosen for c in node)
    node_index = local_rank % n_nodes
    node = numa_nodes[node_index]
    ranks_per_node = len(range(node_index, local_world_size, n_nodes))
    pos = local_rank // n_nodes
    if physical:
        return partition_physical_cpus(node, ranks_per_node, pos)
    if ranks_per_node <= len(node):
        # Common case: enough cores to give each co-located rank a contiguous chunk.
        base, remainder = divmod(len(node), ranks_per_node)
        start = pos * base + min(pos, remainder)
        count = base + (pos < remainder)
        return node[start:start + count]
    # More ranks than cores requires sharing at least one CPU between ranks.
    if local_rank == 0:
        logger.warning(f"Reflow NUMA affinity hint: {ranks_per_node} co-located ranks but only "
                       f"{len(node)} cores on this NUMA node; cores cannot be split disjointly.")
    return [node[pos % len(node)]]


def _isolate_rank_cpu_sets(rank_cores, main_thread_core_type, worker_core_type, pin_main_thread):
    """Split shared rank CPU sets and reject ambiguous overlaps before pinning any thread."""
    physical = main_thread_core_type == "physical" or worker_core_type == "physical"
    units = physical_cpu_groups(rank_cores) if physical else [[cpu] for cpu in rank_cores]
    local = {
        "host": socket.gethostname(),
        "cpus": sorted(rank_cores),
        "units": units,
        "pin": pin_main_thread,
    }
    if dist.is_initialized() and dist.get_world_size() > 1:
        layouts = [None] * dist.get_world_size()
        dist.all_gather_object(layouts, local)
        rank = dist.get_rank()
    else:
        layouts = [local]
        rank = 0

    cpu_sets = [set(layout["cpus"]) for layout in layouts]
    for index, layout in enumerate(layouts):
        for other in range(index + 1, len(layouts)):
            peer = layouts[other]
            if layout["host"] != peer["host"] or not (layout["pin"] or peer["pin"]):
                continue
            if cpu_sets[index] & cpu_sets[other] and cpu_sets[index] != cpu_sets[other]:
                raise ValueError("Reflow cannot reserve exclusive main CPUs for partially overlapping rank CPU "
                                 "affinities; assign disjoint CPU sets or the same shared CPU set to local ranks.")

    assignments = [None] * len(layouts)
    for index, layout in enumerate(layouts):
        if assignments[index] is not None:
            continue
        peers = [
            peer for peer in range(index, len(layouts))
            if layouts[peer]["host"] == layout["host"] and cpu_sets[peer] == cpu_sets[index]
        ]
        if len(peers) > 1 and any(layouts[peer]["pin"] for peer in peers):
            shared_units = layout["units"]
            if any(layouts[peer]["units"] != shared_units for peer in peers):
                raise ValueError("Reflow ranks sharing CPU affinity must use the same CPU placement type.")
            base, remainder = divmod(len(shared_units), len(peers))
            for position, peer in enumerate(peers):
                start = position * base + min(position, remainder)
                count = base + (position < remainder)
                if count == 0:
                    assignments[peer] = list(shared_units[position % len(shared_units)])
                else:
                    assignments[peer] = [cpu for unit in shared_units[start:start + count] for cpu in unit]
        else:
            for peer in peers:
                assignments[peer] = layouts[peer]["cpus"]

    return sorted(assignments[rank])


def plan_cpu_core_layout(main_thread_cores,
                         main_thread_core_type="logical",
                         worker_core_type="logical",
                         pin_main_thread=False,
                         bind_to_gpu_numa_node=False):
    """Find this rank's cores and split them between its main thread and its optimizer workers.

    Priority:
      1. Honor the process affinity assigned by the launcher (``deepspeed --bind_cores_to_rank``,
         numactl, taskset) - that is how DeepSpeed hands a rank the NUMA node of its GPU. Identical
         rank affinities are divided when main-thread pinning is enabled.
      2. Otherwise the job's ranks on this host divide the whole host, node by node, ordered by the
         NUMA nodes of their GPUs: a rank gets its own node's share whenever the GPUs are spread over
         the nodes, and no node idles when they are not. With ``bind_to_gpu_numa_node`` the rank
         instead takes the node its GPU is attached to (read from the PCIe topology via sysfs/NVML),
         split among the GPUs that share it, so the CPU optimizer runs on the cores local to the
         GPU's memory controller; the other nodes stay idle.
      3. If the GPU->NUMA topology cannot be read, fall back to a positional guess.
      4. If no NUMA topology is available at all, fall back to all physical cores.

    Returns (total_cpus, rank_cores, node_worker_groups, main_cores, worker_cores). The worker
    cores are grouped per NUMA node so a single worker is never split across two nodes.
    """
    node_cores_by_id = numa_cores_by_id()
    physical = main_thread_core_type == "physical" or worker_core_type == "physical"
    numa_nodes = [node_cores_by_id[nid] for nid in sorted(node_cores_by_id)]
    try:
        affinity = sorted(psutil.Process().cpu_affinity())
    except (AttributeError, psutil.AccessDenied):
        affinity = None
    # psutil returns ALL cores when the process is not actually pinned; only treat affinity as an
    # explicit pin when it is a strict subset of the machine's cores.
    all_cores = set(c for cores in node_cores_by_id.values() for c in cores)
    total_visible = len(all_cores) if all_cores else (psutil.cpu_count() or 0)
    is_pinned = bool(affinity) and total_visible > 0 and len(affinity) < total_visible

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    # The GPU input count (DeepSpeed num_local_procs) drives the per-rank core split, matching
    # the DeepSpeed --bind_cores_to_rank convention.
    local_world_size = gpu_input_count()
    # Exchange topology before branching on local affinity so pinned and unpinned ranks
    # participate in the same collective. Pinned ranks can ignore the result.
    gpu_node, gpu_n_on_node, gpu_pos, host_ranks, host_position = resolve_gpu_numa_assignment(
        local_rank, local_world_size)

    rank_cores = None
    if is_pinned:
        # Already pinned (e.g. launcher numactl --cpunodebind) - honor it.
        rank_cores = affinity
    elif node_cores_by_id and not bind_to_gpu_numa_node:
        # The launcher left the host to the ranks: each takes an equal share of it, node by node.
        if host_position is None:
            host_ranks, host_position = max(1, local_world_size or 1), max(0, local_rank)
        rank_cores = divide_host_cores(node_cores_by_id, host_ranks, host_position % host_ranks, physical)
    elif node_cores_by_id:
        # Bind to the NUMA node this rank's GPU is physically attached to (read from the PCIe
        # topology), and split that node's cores evenly among the GPUs that share it. Fall back
        # to a positional guess only when the GPU->NUMA topology cannot be read.
        my_node, n_on_node, my_pos = gpu_node, gpu_n_on_node, gpu_pos
        if my_node is not None and my_node in node_cores_by_id:
            node_cores = node_cores_by_id[my_node]
            if n_on_node and n_on_node > 1 and my_pos is not None:
                if physical:
                    rank_cores = partition_physical_cpus(node_cores, n_on_node, my_pos)
                else:
                    base, remainder = divmod(len(node_cores), n_on_node)
                    start = my_pos * base + min(my_pos, remainder)
                    count = base + (my_pos < remainder)
                    if count:
                        rank_cores = node_cores[start:start + count]
                    else:
                        rank_cores = [node_cores[my_pos % len(node_cores)]]
            else:
                rank_cores = node_cores
        else:
            rank_cores = heuristic_rank_cores(numa_nodes, local_rank, local_world_size, physical=physical)

    if not rank_cores:
        if affinity:
            rank_cores = affinity
        else:
            total = psutil.cpu_count(logical=False) or 1
            rank_cores = list(range(total))
    rank_cores = _isolate_rank_cpu_sets(sorted(rank_cores), main_thread_core_type, worker_core_type, pin_main_thread)
    total_cpus = len(rank_cores)

    # Group this rank's cores by NUMA node so worker masks stay within a single node.
    rank_set = set(rank_cores)
    node_groups = []
    for node in numa_nodes:
        cores_on_node = [c for c in node if c in rank_set]
        if cores_on_node:
            node_groups.append(cores_on_node)
    accounted = set(c for node_group in node_groups for c in node_group)
    leftover = [c for c in rank_cores if c not in accounted]
    if leftover:
        node_groups.append(sorted(leftover))
    if not node_groups:
        node_groups = [rank_cores]
    main_cores, node_worker_groups, worker_cores = split_cpu_worker_cores(rank_cores, node_groups, main_thread_cores,
                                                                          main_thread_core_type, worker_core_type)
    if pin_main_thread and set(main_cores).intersection(worker_cores):
        logger.warning("Reflow has too few CPUs to isolate the main thread; main and optimizer workers will share "
                       "at least one CPU.")
    return total_cpus, rank_cores, node_worker_groups, main_cores, worker_cores


def merge_contiguous_ranges(ranges):
    # Repeated gradients can replace part of a staged range in the same output slot.
    if not ranges:
        return []
    ranges_sorted = sorted(ranges, key=lambda x: x[0])
    merged = []
    cur_off, cur_sz = ranges_sorted[0]
    for off, sz in ranges_sorted[1:]:
        if off <= cur_off + cur_sz:
            cur_sz = max(cur_sz, off + sz - cur_off)
        else:
            merged.append((cur_off, cur_sz))
            cur_off, cur_sz = off, sz
    merged.append((cur_off, cur_sz))
    return merged


def complement_ranges(total, spans):
    """The parts of [0, total) outside the sorted, disjoint ``spans``."""
    ranges = []
    offset = 0
    for start, size in spans:
        if start > offset:
            ranges.append((offset, start - offset))
        offset = max(offset, start + size)
    if offset < total:
        ranges.append((offset, total - offset))
    return ranges


def intersect_ranges(spans, offset, size):
    """The parts of the sorted, disjoint ``spans`` inside [offset, offset + size)."""
    end = offset + size
    ranges = []
    for start, count in spans:
        low, high = max(start, offset), min(start + count, end)
        if low < high:
            ranges.append((low, high - low))
    return ranges


def split_ready_range(offset, size, fused_from, committed):
    """Cut a Ready range into ``(offset, size, kind)`` pieces by the kernel each needs.

    Elements below ``fused_from`` stay a params-only ``"ready"`` pass that Persist completes later. From
    ``fused_from`` on, the sorted, disjoint ``committed`` spans were committed at an earlier scale and
    ``"rescale"``; the rest commit now (``"fused"``).
    """
    end = offset + size
    if fused_from is None or fused_from >= end:
        return [(offset, size, "ready")]
    pieces = []
    if offset < fused_from:
        pieces.append((offset, fused_from - offset, "ready"))
        offset = fused_from
    for start, count in intersect_ranges(committed, offset, end - offset):
        if start > offset:
            pieces.append((offset, start - offset, "fused"))
        pieces.append((start, count, "rescale"))
        offset = start + count
    if offset < end:
        pieces.append((offset, end - offset, "fused"))
    return pieces


def iter_range_chunks(ranges, chunk_elems):
    """Split each contiguous range independently so DMA never crosses a gap between Ready weights."""
    for offset, size in ranges:
        for start in range(0, size, chunk_elems):
            yield offset + start, min(chunk_elems, size - start)


def clip_range_to_valid_partition(valid_partition_element_count, dest_offset, num_elements):
    """Clamp a single (dest_offset, num_elements) range to the valid partition.

    Returns (offset, size) clamped so it never extends past valid_partition_element_count,
    or None if the range starts at or beyond the valid region (i.e. it is entirely padding).
    """
    if dest_offset >= valid_partition_element_count:
        return None
    clipped_num_elements = min(int(num_elements), valid_partition_element_count - int(dest_offset))
    if clipped_num_elements <= 0:
        return None
    return (int(dest_offset), int(clipped_num_elements))


# Bytes an element moves in each pass of the Ready kernels: the cost a flush is cut by.
READY_PASS_BYTES = {"ready": 16, "fused": 28, "rescale": 28}


def split_flush_by_cost(ranges, fused_from, committed, teams, oversubscription, block, lane=128, min_blocks=4):
    """Cut a flush's sorted, disjoint ``(offset, size)`` ranges into pieces of about equal cost for ``teams``.

    An element costs the bytes its pass moves (``READY_PASS_BYTES``; ``split_ready_range`` names the pass).
    The flush is cut into up to ``oversubscription`` pieces per team of at least ``min_blocks`` blocks of cost
    each, so the teams that pick pieces up as they free stay busy until the flush ends and a team with fewer
    cores simply takes fewer pieces; a flush too small for that is cut into one block per team instead, so every
    team still gets a share, and a flush below one block stays whole. A cut inside a segment sits on that
    segment's kernel grid: a multiple of ``block`` elements from the segment's start for a fused or rescaled
    segment (its commit blocks), of ``lane`` for a params-only one (its SIMD lanes), so every piece's kernels
    round and log like one pass over the segment. Returns ``[(sub_ranges, parents)]`` with ``parents`` the index
    in ``ranges`` of every sub-range; contiguous sub-ranges of one range are merged back.
    """
    segments = [(start, count, kind, index) for index, (offset, size) in enumerate(ranges)
                for start, count, kind in split_ready_range(offset, size, fused_from, committed)]
    total = sum(count * READY_PASS_BYTES[kind] for _, count, kind, _ in segments)
    blocks = total // (block * READY_PASS_BYTES["ready"])
    pieces = min(teams * oversubscription, blocks // min_blocks)
    if pieces < teams:
        pieces = min(teams, blocks)
    if pieces <= 1:
        return [(list(ranges), list(range(len(ranges))))]
    target = total / pieces
    out, current, parents, filled = [], [], [], 0

    def close():
        nonlocal current, parents, filled
        merged, merged_parents = [], []
        for (offset, size), parent in zip(current, parents):
            if merged and merged_parents[-1] == parent and merged[-1][0] + merged[-1][1] == offset:
                merged[-1] = (merged[-1][0], merged[-1][1] + size)
            else:
                merged.append((offset, size))
                merged_parents.append(parent)
        out.append((merged, merged_parents))
        current, parents, filled = [], [], 0

    for start, count, kind, index in segments:
        weight = READY_PASS_BYTES[kind]
        align = lane if kind == "ready" else block
        done = 0
        while done < count:
            remaining = count - done
            take = remaining
            if remaining * weight > target - filled and len(out) < pieces - 1:
                # Cut at the grid point nearest to the piece's target; a piece that cannot take another grid
                # step without overshooting closes, an empty piece takes at least one step.
                cut = int(round((target - filled) / weight / align)) * align
                if cut <= 0 and current:
                    close()
                    continue
                take = min(max(cut, align), remaining)
            current.append((start + done, take))
            parents.append(index)
            filled += take * weight
            done += take
            if filled >= target and len(out) < pieces - 1:
                close()
    if current:
        close()
    return out


def running_mean(previous, value):
    """The smoothed measurement the Persist budget tracks: the first observation, then the mean with the last."""
    return value if previous is None else 0.5 * (previous + value)


def clip_ranges_to_valid_partition(ranges, valid_partition_element_count):
    """Clamp a list of (offset, size) ranges to the valid partition, dropping empties."""
    clipped = []
    for off, sz in ranges:
        clipped_range = clip_range_to_valid_partition(valid_partition_element_count, off, sz)
        if clipped_range is not None:
            clipped.append(clipped_range)
    return clipped
