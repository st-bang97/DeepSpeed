// SPDX-License-Identifier: Apache-2.0
// DeepSpeed Team

#pragma once

#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <pybind11/functional.h>
#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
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

// One iteration of a busy wait: a pause on x86, a yield elsewhere.
inline void reflow_cpu_relax()
{
#if defined(__AVX512__) || defined(__AVX256__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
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

    // Sorted and merged.
    std::vector<Span> spans() const
    {
        std::vector<Span> spans;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            spans = spans_;
        }
        std::sort(spans.begin(), spans.end());
        std::vector<Span> merged;
        for (const auto& span : spans) {
            if (!merged.empty() && merged.back().first + merged.back().second == span.first) {
                merged.back().second += span.second;
            } else {
                merged.push_back(span);
            }
        }
        return merged;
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

// A device event recorded after a gradient copy. The Ready writers query and wait on it
// without the GIL, so a range starts as soon as its own copy has landed.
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
class ReflowReadyWork : public std::enable_shared_from_this<ReflowReadyWork> {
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
    // Whether writers stop walking this work: always after a failure, otherwise on cancellation
    // unless the work commits state.
    bool halted() const
    {
        return failed_.load(std::memory_order_acquire) || (!commits_state_ && cancelled());
    }
    bool commits_state() const { return commits_state_; }
    bool done() const { return done_.load(std::memory_order_acquire); }
    const c10::Stream& stream() const { return stream_; }

    // Standalone execution on the caller's OpenMP team, chaining successors through take_next.
    void run(const std::function<Work()>& take_next)
    {
        seal();
        std::mutex failure_mutex;
        std::exception_ptr admission_failure;
        auto fail_admission = [&] {
            std::lock_guard<std::mutex> lock(failure_mutex);
            if (!admission_failure) admission_failure = std::current_exception();
            cancel();
        };
        const ReflowCPUAffinity affinity;
#pragma omp parallel num_threads(threads_)
        {
            affinity.apply();
#ifdef _OPENMP
            const size_t writer = omp_get_thread_num(), team = omp_get_num_threads();
#else
            const size_t writer = 0, team = 1;
#endif
#pragma omp single
            begin(team);
            // Cancelling the head of a standalone chain stops its params-only works, as before;
            // a work that commits state always completes once admitted.
            auto stopped = [&](const ReflowReadyWork* w) {
                return w->halted() || failed_.load(std::memory_order_acquire) ||
                       (cancelled() && !w->commits_state());
            };
            c10::OptionalStreamGuard copy_stream;
            ReflowReadyWork* work = this;
            while (work && !stopped(work)) {
                auto prepare_next = [&] {
                    if (stopped(work)) return;
                    try {
                        auto next = take_next();
                        if (next) {
                            TORCH_CHECK(next->stream_ == stream_,
                                        "Ready jobs must use the same copy stream");
                            next->seal();
                            next->begin(team);
                            work->next_ = std::move(next);
                        }
                    } catch (...) {
                        // A failed admission must not consume another successor.
                        fail_admission();
                    }
                };
                try {
                    for (auto& chunk : work->chunks_) {
                        if (stopped(work)) break;
                        if (!work->process_chunk(chunk, writer, team, copy_stream)) continue;
                        // Prepare one independent successor during the remaining CPU work.
                        if (&chunk == &work->chunks_.front() && work->chunks_.size() > 1)
                            std::call_once(work->prefetch_, prepare_next);
                    }
                } catch (...) {
                    work->fail();
                }
                std::call_once(work->admit_, [&] {
                    // A leading writer can reach the boundary before the first DMA.
                    // Close or join the early lookup before inspecting its result.
                    std::call_once(work->prefetch_, [] {});
                    if (!work->next_) prepare_next();
                });
                ReflowReadyWork* next = work->next_.get();
                work->leave();
                work = next;
            }
        }
        if (admission_failure) std::rethrow_exception(admission_failure);
        // Report the first failure anywhere in the chain this team ran.
        for (ReflowReadyWork* work = this; work; work = work->next_.get()) work->rethrow();
    }

    // Engine hooks: one writer of a team walks every chunk once, then leaves.
    // A work is admitted once: a second admission would chain it to itself.
    void seal()
    {
        std::lock_guard<std::mutex> lock(setup_mutex_);
        TORCH_CHECK(!sealed_ && !chunks_.empty(), "Ready work must contain fresh ranges");
        sealed_ = true;
    }
    void begin(size_t team) { writers_left_.store(team, std::memory_order_release); }
    void walk(size_t writer, size_t team, c10::OptionalStreamGuard& copy_stream)
    {
        try {
            for (auto& chunk : chunks_) {
                if (halted()) break;
                process_chunk(chunk, writer, team, copy_stream);
            }
        } catch (...) {
            fail();
        }
    }
    void leave()
    {
        if (writers_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) complete();
    }
    void fail()
    {
        {
            std::lock_guard<std::mutex> lock(done_mutex_);
            if (!failure_) failure_ = std::current_exception();
        }
        failed_.store(true, std::memory_order_release);
        cancel();
    }
    // Force completion of work no writer will walk any more (engine shutdown).
    void abandon()
    {
        cancel();
        complete();
    }
    void wait()
    {
        std::unique_lock<std::mutex> lock(done_mutex_);
        done_cv_.wait(lock, [&] { return done_.load(std::memory_order_acquire); });
    }
    void rethrow()
    {
        std::exception_ptr failure;
        {
            std::lock_guard<std::mutex> lock(done_mutex_);
            failure = failure_;
        }
        if (failure) std::rethrow_exception(failure);
    }

private:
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
        std::atomic<bool> ready{false};
        std::atomic<bool> claimed{false};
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

    // Returns true when this writer submitted the chunk's copy.
    bool process_chunk(Chunk& chunk,
                       size_t writer,
                       size_t team,
                       c10::OptionalStreamGuard& copy_stream)
    {
        Range& range = ranges_[chunk.range];
        if (!range.ready.load(std::memory_order_acquire)) {
            // Wait for this range's own gradient copy, not for the whole flush. One writer asks the
            // device; the others spin on the flag so the driver lock is not hit by the whole team.
            if (!range.claimed.exchange(true, std::memory_order_acq_rel)) {
                if (range.event) range.event->synchronize();
                range.ready.store(true, std::memory_order_release);
            } else {
                while (!range.ready.load(std::memory_order_acquire) && !halted()) {
                    reflow_cpu_relax();
                }
                if (halted()) return false;
            }
        }
        if (!chunk.write_partition(range.kernel, writer, team) || halted()) return false;
        // A writer lives across works; follow the stream of the work it is on.
        if (!copy_stream.current_stream() || *copy_stream.current_stream() != stream_)
            copy_stream.reset_stream(stream_);
        destination_.narrow(0, range.offset + chunk.start, chunk.size)
            .copy_(range.output.narrow(0, chunk.start, chunk.size), true);
        return true;
    }
    void complete()
    {
        std::lock_guard<std::mutex> lock(done_mutex_);
        done_.store(true, std::memory_order_release);
        done_cv_.notify_all();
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
    std::atomic<size_t> writers_left_{0};
    std::atomic<bool> done_{false};
    std::mutex done_mutex_;
    std::condition_variable done_cv_;
    std::exception_ptr failure_;
    std::once_flag prefetch_, admit_;
    Work next_;
};

// A persistent team of writer threads. Works are appended in submission order and every
// writer walks them in that order, so the team never forks or joins between works and no
// Python runs on a writer.
class ReflowReadyEngine {
public:
    using Work = ReflowReadyWork::Work;

    explicit ReflowReadyEngine(int threads)
    {
        TORCH_CHECK(threads > 0, "Ready engine needs at least one writer");
#if defined(__linux__)
        CPU_ZERO(&mask_);
        mask_valid_ = sched_getaffinity(0, sizeof(mask_), &mask_) == 0;
#endif
        cursors_.assign(threads, 0);
        for (int id = 0; id < threads; ++id)
            threads_.emplace_back([this, id] { worker_main(static_cast<size_t>(id)); });
    }
    ~ReflowReadyEngine() { shutdown(); }

    int threads() const { return static_cast<int>(threads_.size()); }

    void submit(Work work)
    {
        TORCH_CHECK(work, "Ready engine cannot run an empty work");
        work->seal();
        work->begin(threads_.size());
        {
            std::lock_guard<std::mutex> lock(mutex_);
            TORCH_CHECK(!stop_, "Ready engine has shut down");
            works_.push_back(std::move(work));
            appended_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void wait(const Work& work)
    {
        work->wait();
        work->rethrow();
    }

    void shutdown()
    {
        std::vector<Work> leftover;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_) return;
            stop_ = true;
            // Writers leave an unfinished work at its next chunk instead of walking it to the end.
            for (auto& work : works_) work->cancel();
        }
        stop_flag_.store(true, std::memory_order_release);
        cv_.notify_all();
        for (auto& thread : threads_) thread.join();
        threads_.clear();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            leftover.assign(works_.begin(), works_.end());
            works_.clear();
        }
        // Wake waiters of work the writers never finished.
        for (auto& work : leftover) work->abandon();
    }

private:
    void worker_main(size_t id)
    {
#if defined(__linux__)
        if (mask_valid_) sched_setaffinity(0, sizeof(mask_), &mask_);
#endif
        c10::OptionalStreamGuard copy_stream;
        size_t next = 0;
        for (;;) {
            Work work;
            // A brief spin catches back-to-back submissions; a long idle sleeps and frees the core.
            for (int spin = 0; spin < 4096; ++spin) {
                if (appended_.load(std::memory_order_acquire) > next ||
                    stop_flag_.load(std::memory_order_acquire))
                    break;
                reflow_cpu_relax();
            }
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&] { return stop_ || next < base_ + works_.size(); });
                if (stop_) break;
                work = works_[next - base_];
                cursors_[id] = ++next;
                prune();
            }
            work->walk(id, threads_.size(), copy_stream);
            work->leave();
        }
    }
    // Drop works every writer has passed. Called with mutex_ held.
    void prune()
    {
        size_t slowest = cursors_[0];
        for (size_t cursor : cursors_) slowest = std::min(slowest, cursor);
        while (base_ < slowest && !works_.empty()) {
            works_.pop_front();
            ++base_;
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Work> works_;
    size_t base_ = 0;
    std::vector<size_t> cursors_;
    std::atomic<size_t> appended_{0};
    std::atomic<bool> stop_flag_{false};
    bool stop_ = false;
#if defined(__linux__)
    cpu_set_t mask_;
    bool mask_valid_ = false;
#endif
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
        .def("done", &ReflowReadyWork::done)
        .def_property_readonly("commits_state", &ReflowReadyWork::commits_state)
        .def("run", &ReflowReadyWork::run, pybind11::call_guard<pybind11::gil_scoped_release>());
    pybind11::class_<ReflowReadyEngine, std::shared_ptr<ReflowReadyEngine>>(
        module, "ReadyEngine", pybind11::module_local())
        .def(pybind11::init<int>())
        .def_property_readonly("threads", &ReflowReadyEngine::threads)
        .def("submit", &ReflowReadyEngine::submit)
        .def("wait", &ReflowReadyEngine::wait, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("shutdown",
             &ReflowReadyEngine::shutdown,
             pybind11::call_guard<pybind11::gil_scoped_release>());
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
                         unsigned int threads,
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
    ReflowOmpThreadScope scope(threads);
    kernel(0, param_size);
}
