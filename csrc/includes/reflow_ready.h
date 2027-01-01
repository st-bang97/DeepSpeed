// SPDX-License-Identifier: Apache-2.0
// DeepSpeed Team

#pragma once

#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <pybind11/functional.h>
#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512__) || defined(__AVX256__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif
#include "reflow_cpu_affinity.h"

// Affinity-aware available-core count (falls back to the OpenMP processor count).
inline unsigned int reflow_get_available_cpu_count()
{
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpu_set_t), &cpuset) == 0) {
        unsigned int count = 0;
        for (int i = 0; i < CPU_SETSIZE; i++) {
            if (CPU_ISSET(i, &cpuset)) { count++; }
        }
        if (count > 0) { return count; }
    }
#endif
#ifdef _OPENMP
    return omp_get_num_procs();
#else
    return std::max(1u, std::thread::hardware_concurrency());
#endif
}

// Non-positive thread counts use all cores available to this worker.
inline unsigned int reflow_resolve_omp_threads(int num_threads, unsigned int available)
{
    if (num_threads > 0) { return std::min(static_cast<unsigned int>(num_threads), available); }
    return available;
}

// The element spans of a fused Ready whose FP32 master and moments were committed. Writers record
// the blocks they committed; the blocks whose gradients were not finite are left to Persist.
class ReflowCommitLog {
public:
    using Span = std::pair<size_t, size_t>;

    void record(size_t start, size_t size)
    {
        if (!size) return;
        std::lock_guard<std::mutex> lock(mutex_);
        spans_.emplace_back(start, size);
    }

    // Rescale shards and Persist read the same log. Keep its compact form so
    // later reads only sort the merged spans and any newly committed blocks.
    std::vector<Span> spans()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (spans_.size() < 2) return spans_;
        std::sort(spans_.begin(), spans_.end());
        size_t kept = 1;
        for (size_t i = 1; i < spans_.size(); ++i) {
            auto& previous = spans_[kept - 1];
            if (previous.first + previous.second == spans_[i].first) {
                previous.second += spans_[i].second;
            } else {
                spans_[kept++] = spans_[i];
            }
        }
        spans_.resize(kept);
        return spans_;
    }

    // Forget the elements of [start, start + size): their commit was undone.
    void erase(size_t start, size_t size)
    {
        if (!size) return;
        const size_t stop = start + size;
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<Span> kept;
        for (const auto& span : spans_) {
            const size_t span_stop = span.first + span.second;
            if (span_stop <= start || span.first >= stop) {
                kept.push_back(span);
                continue;
            }
            if (span.first < start) kept.emplace_back(span.first, start - span.first);
            if (span_stop > stop) kept.emplace_back(stop, span_stop - stop);
        }
        spans_ = std::move(kept);
    }

    void clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        spans_.clear();
    }

private:
    mutable std::mutex mutex_;
    std::vector<Span> spans_;
};

// A gradient copy can finish while the preceding Ready ranges are still running.
class ReflowReadyEvent {
public:
    explicit ReflowReadyEvent(c10::Stream stream) : event_(stream.device_type()) {}
    void record(c10::Stream stream) { event_.record(stream); }
    bool query() const { return event_.query(); }
    void synchronize() const { event_.synchronize(); }
    void wait(c10::Stream stream) const { event_.block(stream); }

private:
    c10::Event event_;
};

// Consecutive independent Ready ranges of one output buffer, split into DMA-sized chunks.
// Writers walk the chunks without barriers; the last writer of a chunk submits its copy.
class ReflowReadyWork {
public:
    using Work = std::shared_ptr<ReflowReadyWork>;
    using Kernel = std::function<void(size_t, size_t)>;
    using Event = std::shared_ptr<ReflowReadyEvent>;

    // A work that commits optimizer state finishes every chunk once it has started: a partial
    // commit could not be told apart from a complete one. Only a failure stops it.
    ReflowReadyWork(at::Tensor destination,
                    c10::Stream stream,
                    int64_t chunk_elems,
                    bool commits_state = false)
        : destination_(destination.detach()),
          stream_(stream),
          chunk_elems_(chunk_elems),
          commits_state_(commits_state)
    {
        TORCH_CHECK(chunk_elems > 0 && destination_.dim() == 1 && destination_.is_contiguous() &&
                    destination_.device() == stream.device());
    }

    void add(size_t offset,
             int threads,
             at::Tensor output,
             std::vector<at::Tensor> inputs,
             Kernel kernel,
             Event event = nullptr)
    {
        std::lock_guard<std::mutex> lock(setup_mutex_);
        TORCH_CHECK(!sealed_, "Ready work has already started");
        const size_t size = output.numel();
        TORCH_CHECK(offset <= static_cast<size_t>(destination_.numel()) &&
                    size <= static_cast<size_t>(destination_.numel()) - offset &&
                    destination_.scalar_type() == output.scalar_type());
        TORCH_CHECK(output.dim() == 1);
        auto check_tensor = [size](const at::Tensor& tensor) {
            TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous() &&
                        static_cast<size_t>(tensor.numel()) == size);
        };
        check_tensor(output);
        for (const auto& input : inputs) check_tensor(input);
        threads_ = threads;
        for (size_t start = 0; start < size; start += chunk_elems_)
            chunks_.emplace_back(ranges_.size(), start, std::min(size - start, chunk_elems_));
        ranges_.emplace_back(
            offset, std::move(output), std::move(inputs), std::move(kernel), std::move(event));
    }

    void cancel() { cancelled_.store(true, std::memory_order_release); }
    bool cancelled() const { return cancelled_.load(std::memory_order_acquire); }

    // A batch can be built on a thread pinned to the main CPUs. Size the team here, on the
    // optimizer worker, after Persist has restored the worker's affinity.
    void run(const std::function<Work()>& take_next)
    {
        seal();
        const unsigned int threads =
            reflow_resolve_omp_threads(threads_, reflow_get_available_cpu_count());
        const ReflowCPUAffinity affinity;
        std::exception_ptr failure;
        std::mutex failure_mutex;
        auto fail = [&] {
            std::lock_guard<std::mutex> lock(failure_mutex);
            if (!failure) failure = std::current_exception();
            failed_.store(true, std::memory_order_release);
        };
#pragma omp parallel num_threads(threads)
        {
            affinity.apply();
#ifdef _OPENMP
            const size_t writer = omp_get_thread_num(), team = omp_get_num_threads();
#else
            const size_t writer = 0, team = 1;
#endif
            c10::OptionalStreamGuard copy_stream;
            // Every writer follows the same chain, even after cancellation. A faster writer
            // may already have admitted a fused successor whose state must be fully committed.
            for (ReflowReadyWork* work = this; work; work = work->next_.get()) {
                auto stopped = [&] {
                    return failed_.load(std::memory_order_acquire) ||
                           (!work->commits_state_ && (cancelled() || work->cancelled()));
                };
                try {
                    for (auto& chunk : work->chunks_) {
                        if (stopped()) break;
                        auto& range = work->ranges_[chunk.range];
                        if (range.event && chunk.start == 0) {
                            // Only the first writer to reach a range calls into the device runtime.
                            std::call_once(range.copied, [&] { range.event->synchronize(); });
                            if (stopped()) break;
                        }
                        if (chunk.write_partition(range.kernel, writer, team) && !stopped())
                            work->submit_copy(chunk, copy_stream);
                    }
                } catch (...) {
                    fail();
                }
                // Only one thread takes the next prebuilt job. Keep it inside the same parallel
                // region without requiring the other writers to finish their last chunk first.
                std::call_once(work->admit_, [&] {
                    if (stopped()) return;
                    try {
                        auto next = take_next();
                        if (next) {
                            TORCH_CHECK(next->stream_ == stream_,
                                        "Ready jobs must use the same copy stream");
                            next->seal();
                            work->next_ = std::move(next);
                        }
                    } catch (...) {
                        // Propagate once after the OpenMP join. Throwing out of call_once
                        // would let another writer consume the next job.
                        fail();
                    }
                });
            }
        }
        if (failure) std::rethrow_exception(failure);
    }

private:
    void seal()
    {
        std::lock_guard<std::mutex> lock(setup_mutex_);
        TORCH_CHECK(!sealed_ && !chunks_.empty(), "Ready work must contain fresh ranges");
        sealed_ = true;
    }

    struct Range {
        Range(size_t offset,
              at::Tensor output,
              std::vector<at::Tensor> inputs,
              Kernel kernel,
              Event event)
            : offset(offset),
              output(std::move(output)),
              inputs(std::move(inputs)),
              kernel(std::move(kernel)),
              event(std::move(event))
        {
        }
        size_t offset;
        at::Tensor output;
        std::vector<at::Tensor> inputs;  // Own the storage used by the deferred native kernel.
        Kernel kernel;
        Event event;  // The gradient copy this range reads; null when already complete.
        std::once_flag copied;
    };
    struct Chunk {
        size_t range, start, size;
        std::atomic<size_t> finished{0};
        Chunk(size_t range, size_t start, size_t size) : range(range), start(start), size(size) {}

        // Only the last writer may submit this chunk to DMA.
        bool write_partition(const Kernel& kernel, size_t writer, size_t team)
        {
            // Whole SIMD blocks keep the scalar tail identical to the unsplit kernel.
            constexpr size_t block = 128;
            const size_t blocks = std::max<size_t>(1, size / block);
            const size_t writers = std::min(team, blocks);
            if (writer >= writers) return false;
            const size_t begin = (blocks * writer / writers) * block;
            const size_t end = writer + 1 == writers ? size
                                                     : (blocks * (writer + 1) / writers) * block;
            kernel(start + begin, end - begin);
            // Each kernel fences its own stores. The last arrival acquires all those releases.
            return finished.fetch_add(1, std::memory_order_acq_rel) + 1 == writers;
        }
    };

    void submit_copy(const Chunk& chunk, c10::OptionalStreamGuard& copy_stream)
    {
        const Range& range = ranges_[chunk.range];
        if (!copy_stream.current_stream() || *copy_stream.current_stream() != stream_)
            copy_stream.reset_stream(stream_);
        destination_.narrow(0, range.offset + chunk.start, chunk.size)
            .copy_(range.output.narrow(0, chunk.start, chunk.size), true);
    }

    std::mutex setup_mutex_;
    bool sealed_ = false;
    at::Tensor destination_;
    c10::Stream stream_;
    size_t chunk_elems_;
    int threads_ = 1;
    std::deque<Range> ranges_;
    std::deque<Chunk> chunks_;
    bool commits_state_ = false;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> failed_{false};
    std::once_flag admit_;
    Work next_;
};

inline void bind_reflow_ready_work(pybind11::module_& module)
{
    pybind11::class_<ReflowReadyEvent, std::shared_ptr<ReflowReadyEvent>>(
        module, "ReadyEvent", pybind11::module_local())
        .def(pybind11::init<c10::Stream>())
        .def("record", &ReflowReadyEvent::record)
        .def("query", &ReflowReadyEvent::query)
        .def("synchronize",
             &ReflowReadyEvent::synchronize,
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("wait", &ReflowReadyEvent::wait);
    pybind11::class_<ReflowCommitLog, std::shared_ptr<ReflowCommitLog>>(
        module, "CommitLog", pybind11::module_local())
        .def(pybind11::init<>())
        .def("record", &ReflowCommitLog::record)
        .def("spans", &ReflowCommitLog::spans)
        .def("erase", &ReflowCommitLog::erase)
        .def("clear", &ReflowCommitLog::clear);
    pybind11::class_<ReflowReadyWork, ReflowReadyWork::Work>(
        module, "ReadyWork", pybind11::module_local())
        .def(pybind11::init<at::Tensor, c10::Stream, int64_t>())
        .def(pybind11::init<at::Tensor, c10::Stream, int64_t, bool>())
        .def("cancel", &ReflowReadyWork::cancel)
        .def("run", &ReflowReadyWork::run, pybind11::call_guard<pybind11::gil_scoped_release>());
}

// Uniform SIMD loops: a serial pass for a single writer or a short range, otherwise one
// parallel region with static work sharing. Forking a team for a SIMD or scalar tail of a
// few hundred elements costs more than the tail itself.
constexpr size_t kReflowSerialLoopElems = 1 << 16;

template <typename F>
inline void reflow_ready_loop(size_t size,
                              size_t stride,
                              bool single_writer,
                              bool streaming,
                              F update)
{
    if (!size) return;
    if (single_writer || size <= kReflowSerialLoopElems) {
        for (size_t i = 0; i < size; i += stride) update(i);
#if defined(__AVX512__) || defined(__AVX256__)
        if (streaming) _mm_sfence();
#endif
        return;
    }
    ReflowCPUAffinity affinity;
#pragma omp parallel
    {
        affinity.apply();
        bool wrote = false;
#pragma omp for schedule(static) nowait
        for (size_t i = 0; i < size; i += stride) {
            update(i);
            wrote = true;
        }
#if defined(__AVX512__) || defined(__AVX256__)
        if (wrote && streaming) _mm_sfence();
#endif
    }
}

// ---- Shared by the Adam and Lion Ready entry points
// -------------------------------------------------

// The OpenMP thread count of a kernel run on the caller's team, restored when the scope ends, also
// when the kernel throws.
struct ReflowOmpThreadScope {
#ifdef _OPENMP
    int previous = omp_get_max_threads();
    explicit ReflowOmpThreadScope(unsigned int threads) { omp_set_num_threads(threads); }
    ~ReflowOmpThreadScope() { omp_set_num_threads(previous); }
#else
    explicit ReflowOmpThreadScope(unsigned int) {}
#endif
};

// The gradients are FP16, BF16 or FP32; the master is FP32 or, when the weights are their own
// low-precision master, of the gradient dtype; the Ready output always has the gradient dtype.
inline void reflow_check_halfgrad_types(const char* name,
                                        const torch::Tensor& params,
                                        const torch::Tensor& grads,
                                        const torch::Tensor* half_params)
{
    const auto grad_type = grads.scalar_type();
    if (grad_type != torch::kFloat16 && grad_type != torch::kBFloat16 &&
        grad_type != torch::kFloat32) {
        throw std::runtime_error(std::string(name) +
                                 " expects an FP16, BF16 or FP32 gradient tensor");
    }
    if (params.scalar_type() != torch::kFloat32 && params.scalar_type() != grad_type) {
        throw std::runtime_error(std::string(name) +
                                 " expects an FP32 master, or a master of the gradient dtype");
    }
    if (half_params && half_params->scalar_type() != grad_type) {
        throw std::runtime_error(std::string(name) + " expects half_params of the gradient dtype");
    }
}

// Call dispatch(master, grad, state) for a supported master/gradient/state dtype triple: the
// moments are FP32 or of the gradient dtype, the master FP32 or of the gradient dtype.
template <typename Dispatch>
void reflow_dispatch_types(const char* name,
                           c10::ScalarType master_type,
                           c10::ScalarType grad_type,
                           c10::ScalarType state_type,
                           Dispatch dispatch)
{
    bool dispatched = false;
#if defined(__AVX512__) || defined(__AVX256__)
    auto with_master = [&](auto grad, auto state) {
        if (master_type == torch::kFloat32) {
            dispatch(float{}, grad, state);
        } else if (master_type == grad_type) {
            dispatch(grad, grad, state);
        } else {
            return false;
        }
        return true;
    };
    if (grad_type == torch::kFloat16 && state_type == torch::kFloat32) {
        dispatched = with_master(c10::Half{}, float{});
    } else if (grad_type == torch::kFloat16 && state_type == torch::kFloat16) {
        dispatched = with_master(c10::Half{}, c10::Half{});
    } else if (grad_type == torch::kBFloat16 && state_type == torch::kFloat32) {
        dispatched = with_master(c10::BFloat16{}, float{});
    } else if (grad_type == torch::kBFloat16 && state_type == torch::kBFloat16) {
        dispatched = with_master(c10::BFloat16{}, c10::BFloat16{});
    } else if (grad_type == torch::kFloat32 && state_type == torch::kFloat32) {
        dispatched = with_master(float{}, float{});
    }
#endif
    if (!dispatched) {
        throw std::runtime_error(std::string(name) +
                                 ": unsupported combination of master/grad/state dtypes");
    }
}

// Run a Ready kernel now on the caller's team, or hand it to the deferred work.
template <typename Kernel>
void reflow_run_or_defer(ReflowReadyWork* work,
                         size_t destination_offset,
                         int threads,
                         const torch::Tensor& output,
                         std::vector<torch::Tensor> inputs,
                         Kernel kernel,
                         std::shared_ptr<ReflowReadyEvent> ready_event,
                         size_t param_size)
{
    if (work) {
        work->add(
            destination_offset, threads, output, std::move(inputs), std::move(kernel), ready_event);
        return;
    }
    ReflowOmpThreadScope scope(
        reflow_resolve_omp_threads(threads, reflow_get_available_cpu_count()));
    kernel(0, param_size);
}
