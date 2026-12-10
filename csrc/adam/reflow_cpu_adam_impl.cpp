// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

#include <torch/extension.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include "reflow_cpu_adam.h"

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

using namespace std::string_literals;

// Independent step counters for param vs. async-state updates.
struct ReflowOptimizerPair {
    std::shared_ptr<Reflow_Adam_Optimizer> param_opt;
    std::shared_ptr<Reflow_Adam_Optimizer> state_opt;
    // Bucket workers share the optimizer scalars; keep their updates serialized.
    std::shared_ptr<std::mutex> param_opt_mutex;
};
static std::unordered_map<int, ReflowOptimizerPair> s_reflow_optimizers;

// Affinity-aware available-core count (falls back to omp_get_num_procs()).
static unsigned int reflow_get_available_cpu_count()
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
    return omp_get_num_procs();
}

// Non-positive thread counts use all cores available to this worker.
static unsigned int reflow_resolve_omp_threads(int num_threads, unsigned int available)
{
    if (num_threads > 0) { return std::min(static_cast<unsigned int>(num_threads), available); }
    return available;
}

int reflow_create_adam_optimizer(int optimizer_id,
                                 float alpha,
                                 float betta1,
                                 float betta2,
                                 float eps,
                                 float weight_decay,
                                 bool adamw_mode,
                                 bool should_log,
                                 int num_threads)
{
    // The Reflow half-grad kernels exist only for AVX2/AVX-512; fail here instead of at the first
    // step.
#if !(defined(__AVX512__) or defined(__AVX256__))
    throw std::runtime_error("Reflow Adam requires a CPU build with AVX2 or AVX-512 support");
#endif
    auto parameter_opt = std::make_shared<Reflow_Adam_Optimizer>(
        alpha, betta1, betta2, eps, weight_decay, adamw_mode);
    auto state_opt = std::make_shared<Reflow_Adam_Optimizer>(
        alpha, betta1, betta2, eps, weight_decay, adamw_mode);
    parameter_opt->set_num_threads(num_threads);
    state_opt->set_num_threads(num_threads);
    s_reflow_optimizers[optimizer_id] =
        ReflowOptimizerPair{parameter_opt, state_opt, std::make_shared<std::mutex>()};

    if (should_log) {
        std::string avx_type = "";
#if defined(__AVX512__)
        avx_type = "AVX512";
#else
        avx_type = "AVX2";
#endif

        printf("Reflow Adam Optimizer #%d is created with %s arithmetic capability.\n",
               optimizer_id,
               avx_type.c_str());
        printf("Config: alpha=%f, betas=(%f, %f), weight_decay=%f, adam_w=%d\n",
               alpha,
               betta1,
               betta2,
               weight_decay,
               (int)adamw_mode);
    }

    return 0;
}

// Half/BFloat16 gradient + FP16/BF16-store path (params only, skips state).
template <typename ds_store_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t>
void Reflow_Adam_Optimizer::Step_8_FP16_HalfGrad(float* _params_fp32,
                                                 ds_grad_precision_t* grads_half,
                                                 ds_state_precision_t* _exp_avg,
                                                 ds_state_precision_t* _exp_avg_sq,
                                                 size_t _param_size,
                                                 ds_store_precision_t* half_params,
                                                 float combined_scale)
{
    Step_Pass_HalfGrad<ds_store_precision_t,
                       ds_grad_precision_t,
                       ds_state_precision_t,
                       kReflowStoreHalf>(_params_fp32,
                                         grads_half,
                                         _exp_avg,
                                         _exp_avg_sq,
                                         _param_size,
                                         half_params,
                                         combined_scale,
                                         single_ready_writer);
}

// Half/BFloat16 gradient state-only update path.
template <typename ds_grad_precision_t, typename ds_state_precision_t>
void Reflow_Adam_Optimizer::Step_8_State_HalfGrad(float* _params_fp32,
                                                  ds_grad_precision_t* grads_half,
                                                  ds_state_precision_t* _exp_avg,
                                                  ds_state_precision_t* _exp_avg_sq,
                                                  size_t _param_size,
                                                  float combined_scale)
{
    Step_Pass_HalfGrad<float, ds_grad_precision_t, ds_state_precision_t, kReflowStoreState>(
        _params_fp32,
        grads_half,
        _exp_avg,
        _exp_avg_sq,
        _param_size,
        static_cast<float*>(nullptr),
        combined_scale,
        false);
}

// Fused Ready: one pass stores the FP16/BF16 params and, where the block's gradients are finite,
// the FP32 master and the moments. Blocks are cut from the start of the range this call receives;
// adjacent spans from different writers merge in the log. A Ready writer runs its blocks itself; a
// standalone call spreads them over the team.
template <typename ds_store_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t>
void Reflow_Adam_Optimizer::Step_8_Fused_HalfGrad(float* _params_fp32,
                                                  ds_grad_precision_t* grads_half,
                                                  ds_state_precision_t* _exp_avg,
                                                  ds_state_precision_t* _exp_avg_sq,
                                                  size_t _param_size,
                                                  ds_store_precision_t* half_params,
                                                  float combined_scale,
                                                  ReflowCommitLog* commit_log,
                                                  size_t log_base)
{
    using H = ds_store_precision_t;
    using G = ds_grad_precision_t;
    using S = ds_state_precision_t;
    // Blocks are counted from the start of this range, so every block boundary inside it is
    // SIMD-aligned: the per-block passes then round exactly like one pass over the whole range,
    // and only the range's own tail runs the scalar loop.
    const size_t blocks = (_param_size + kReflowCommitBlockElems - 1) / kReflowCommitBlockElems;
    auto commit_block = [&](size_t block) {
        const size_t begin = block * kReflowCommitBlockElems;
        const size_t count = std::min(kReflowCommitBlockElems, _param_size - begin);
        if (reflow_all_finite(grads_half + begin, count)) {
            Step_Pass_HalfGrad<H, G, S, kReflowStoreBoth>(_params_fp32 + begin,
                                                          grads_half + begin,
                                                          _exp_avg + begin,
                                                          _exp_avg_sq + begin,
                                                          count,
                                                          half_params + begin,
                                                          combined_scale,
                                                          true);
            commit_log->record(log_base + begin, count);
        } else {
            // The step will be skipped. Leave the master and the moments to the overflow handling.
            Step_Pass_HalfGrad<H, G, S, kReflowStoreHalf>(_params_fp32 + begin,
                                                          grads_half + begin,
                                                          _exp_avg + begin,
                                                          _exp_avg_sq + begin,
                                                          count,
                                                          half_params + begin,
                                                          combined_scale,
                                                          true);
        }
    };
    if (single_ready_writer || blocks <= 1) {
        for (size_t block = 0; block < blocks; ++block) commit_block(block);
        return;
    }
    ReflowCPUAffinity affinity;
#pragma omp parallel
    {
        affinity.apply();
#pragma omp for schedule(dynamic)
        for (size_t block = 0; block < blocks; ++block) commit_block(block);
    }
}

template <typename ds_store_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t>
void Reflow_Adam_Optimizer::Step_8_Rescale_HalfGrad(float* _params_fp32,
                                                    ds_grad_precision_t* grads_half,
                                                    ds_state_precision_t* _exp_avg,
                                                    ds_state_precision_t* _exp_avg_sq,
                                                    size_t _param_size,
                                                    ds_store_precision_t* half_params,
                                                    float old_scale,
                                                    float new_scale)
{
    size_t rounded_size = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    using G = ds_grad_precision_t;
    using S = ds_state_precision_t;
    using H = ds_store_precision_t;
    Rescale_AVX_HalfGrad<8, G, S, H>(&rounded_size,
                                     _params_fp32,
                                     grads_half,
                                     _exp_avg,
                                     _exp_avg_sq,
                                     _param_size,
                                     half_params,
                                     old_scale,
                                     new_scale);
    if (_param_size > rounded_size) {
        size_t tail_rounded_size = 0;
        Rescale_AVX_HalfGrad<4, G, S, H>(&tail_rounded_size,
                                         _params_fp32 + rounded_size,
                                         grads_half + rounded_size,
                                         _exp_avg + rounded_size,
                                         _exp_avg_sq + rounded_size,
                                         _param_size - rounded_size,
                                         half_params + rounded_size,
                                         old_scale,
                                         new_scale);
        rounded_size += tail_rounded_size;
    }
    if (_param_size > rounded_size) {
        size_t tail_rounded_size = 0;
        Rescale_AVX_HalfGrad<1, G, S, H>(&tail_rounded_size,
                                         _params_fp32 + rounded_size,
                                         grads_half + rounded_size,
                                         _exp_avg + rounded_size,
                                         _exp_avg_sq + rounded_size,
                                         _param_size - rounded_size,
                                         half_params + rounded_size,
                                         old_scale,
                                         new_scale);
        rounded_size += tail_rounded_size;
    }
#endif
    if (_param_size > rounded_size) {
        const float betta1_minus1 = 1 - _betta1;
        const float betta2_minus1 = 1 - _betta2;
        const float step_size = -1 * _alpha / _bias_correction1;
        const float old_unscale = 1.0f / old_scale;
        const float new_unscale = 1.0f / new_scale;
        const bool decay_grad = (_weight_decay > 0 && !_adamw_mode);
        reflow_ready_loop(
            _param_size - rounded_size, 1, single_ready_writer, false, [&](size_t index) {
                const size_t k = rounded_size + index;
                const float grad = static_cast<float>(grads_half[k]);
                float param = _params_fp32[k];
                float momentum = static_cast<float>(_exp_avg[k]);
                float variance = static_cast<float>(_exp_avg_sq[k]);

                float update = momentum / (sqrt(variance) * _bias_correction2 + _eps);
                param = update * (-step_size) + param;
                float old_grad = grad * old_unscale;
                float new_grad = grad * new_unscale;
                if (decay_grad) {
                    old_grad = param * _weight_decay + old_grad;
                    new_grad = param * _weight_decay + new_grad;
                }
                momentum = (new_grad - old_grad) * betta1_minus1 + momentum;
                variance = (new_grad * new_grad - old_grad * old_grad) * betta2_minus1 + variance;
                variance = std::max(variance, 0.0f);
                update = momentum / (sqrt(variance) * _bias_correction2 + _eps);
                param = update * step_size + param;

                _params_fp32[k] = param;
                _exp_avg[k] = static_cast<ds_state_precision_t>(momentum);
                _exp_avg_sq[k] = static_cast<ds_state_precision_t>(variance);
                half_params[k] = ds_store_precision_t(param);
            });
    }
}

template <typename ds_grad_precision_t, typename ds_state_precision_t>
void Reflow_Adam_Optimizer::Step_8_Rollback_HalfGrad(float* _params_fp32,
                                                     ds_grad_precision_t* grads_half,
                                                     ds_state_precision_t* _exp_avg,
                                                     ds_state_precision_t* _exp_avg_sq,
                                                     size_t _param_size,
                                                     float combined_scale)
{
    size_t rounded_size = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    using G = ds_grad_precision_t;
    using S = ds_state_precision_t;
    Rollback_AVX_HalfGrad<8, G, S>(&rounded_size,
                                   _params_fp32,
                                   grads_half,
                                   _exp_avg,
                                   _exp_avg_sq,
                                   _param_size,
                                   combined_scale);
    if (_param_size > rounded_size) {
        size_t tail_rounded_size = 0;
        Rollback_AVX_HalfGrad<4, G, S>(&tail_rounded_size,
                                       _params_fp32 + rounded_size,
                                       grads_half + rounded_size,
                                       _exp_avg + rounded_size,
                                       _exp_avg_sq + rounded_size,
                                       _param_size - rounded_size,
                                       combined_scale);
        rounded_size += tail_rounded_size;
    }
    if (_param_size > rounded_size) {
        size_t tail_rounded_size = 0;
        Rollback_AVX_HalfGrad<1, G, S>(&tail_rounded_size,
                                       _params_fp32 + rounded_size,
                                       grads_half + rounded_size,
                                       _exp_avg + rounded_size,
                                       _exp_avg_sq + rounded_size,
                                       _param_size - rounded_size,
                                       combined_scale);
        rounded_size += tail_rounded_size;
    }
#endif
    if (_param_size > rounded_size) {
        const float unscale = 1.0f / combined_scale;
        const float undo_step_size = _alpha / _bias_correction1;
        const float inv_betta1 = _betta1 > 0 ? 1.0f / _betta1 : 0.0f;
        const float inv_betta2 = _betta2 > 0 ? 1.0f / _betta2 : 0.0f;
        const bool decay_grad = (_weight_decay > 0 && !_adamw_mode);
        const bool decay_param = (_weight_decay > 0 && _adamw_mode);
        const float undo_decay = 1.0f / (1.0f - _alpha * _weight_decay);
        reflow_ready_loop(
            _param_size - rounded_size, 1, single_ready_writer, false, [&](size_t index) {
                const size_t k = rounded_size + index;
                float grad = static_cast<float>(grads_half[k]) * unscale;
                float param = _params_fp32[k];
                float momentum = static_cast<float>(_exp_avg[k]);
                float variance = static_cast<float>(_exp_avg_sq[k]);

                const float update = momentum / (sqrt(variance) * _bias_correction2 + _eps);
                param = update * undo_step_size + param;
                if (decay_param) { param = param * undo_decay; }
                if (decay_grad) { grad = param * _weight_decay + grad; }
                momentum = grad * (_betta1 - 1) + momentum;
                momentum = momentum * inv_betta1;
                variance = (grad * grad) * (_betta2 - 1) + variance;
                variance = std::max(variance * inv_betta2, 0.0f);

                _params_fp32[k] = param;
                _exp_avg[k] = static_cast<ds_state_precision_t>(momentum);
                _exp_avg_sq[k] = static_cast<ds_state_precision_t>(variance);
            });
    }
}

namespace {

// The entry points below share the parameter-side optimizer: snapshot its scalars for this step
// under the lock, so another group cannot change them while the kernel runs.
Reflow_Adam_Optimizer reflow_snapshot_param_opt(int optimizer_id,
                                                size_t step,
                                                float lr,
                                                float beta1,
                                                float beta2,
                                                float epsilon,
                                                float weight_decay,
                                                bool bias_correction)
{
    ReflowOptimizerPair& pair = s_reflow_optimizers[optimizer_id];
    std::shared_ptr<Reflow_Adam_Optimizer> opt = pair.param_opt;
    // Keep the mutex alive even if its registry entry is replaced.
    std::shared_ptr<std::mutex> opt_mutex = pair.param_opt_mutex;
    std::lock_guard<std::mutex> opt_lock(*opt_mutex);
    opt->IncrementStep(step, beta1, beta2);
    opt->update_state(lr, epsilon, weight_decay, bias_correction);
    return *opt;
}

void reflow_check_halfgrad_types(const char* name,
                                 const torch::Tensor& params,
                                 const torch::Tensor& grads,
                                 const torch::Tensor* half_params)
{
    if (params.scalar_type() != torch::kFloat32) {
        throw std::runtime_error(std::string(name) + " expects FP32 params tensor");
    }
    if (grads.scalar_type() != torch::kFloat16 && grads.scalar_type() != torch::kBFloat16) {
        throw std::runtime_error(std::string(name) + " expects FP16 or BF16 gradient tensor");
    }
    if (half_params && half_params->scalar_type() != grads.scalar_type()) {
        throw std::runtime_error(std::string(name) + " expects half_params of the gradient dtype");
    }
}

// Call dispatch(half, state) for the supported gradient/state dtype pair.
template <typename Dispatch>
void reflow_dispatch_half_state(const char* name,
                                c10::ScalarType grad_type,
                                c10::ScalarType state_type,
                                Dispatch dispatch)
{
#if defined(__AVX512__) || defined(__AVX256__)
    if (grad_type == torch::kFloat16 && state_type == torch::kFloat32) {
        dispatch(c10::Half{}, float{});
    } else if (grad_type == torch::kFloat16 && state_type == torch::kFloat16) {
        dispatch(c10::Half{}, c10::Half{});
    } else if (grad_type == torch::kBFloat16 && state_type == torch::kFloat32) {
        dispatch(c10::BFloat16{}, float{});
    } else if (grad_type == torch::kBFloat16 && state_type == torch::kBFloat16) {
        dispatch(c10::BFloat16{}, c10::BFloat16{});
    } else
#endif
    {
        throw std::runtime_error(std::string(name) +
                                 ": unsupported combination of store/grad/state dtypes");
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
    const int previous_threads = omp_get_max_threads();
    omp_set_num_threads(threads);
    kernel(0, param_size);
    omp_set_num_threads(previous_threads);
}

}  // namespace

/* Half/BFloat16 gradient FP16-store path (params only, state skipped).
 * params_fp32 stays FP32; the half_params buffer receives FP16/BF16.
 */
int reflow_ds_adam_step_params_halfgrad(int optimizer_id,
                                        size_t step,
                                        float lr,
                                        float beta1,
                                        float beta2,
                                        float epsilon,
                                        float weight_decay,
                                        bool bias_correction,
                                        torch::Tensor& params_fp32,
                                        torch::Tensor& grads,
                                        torch::Tensor& exp_avg,
                                        torch::Tensor& exp_avg_sq,
                                        torch::Tensor& half_params,
                                        float combined_scale,
                                        bool skip_increment_step,
                                        bool maximize,
                                        ReflowReadyWork* work,
                                        size_t destination_offset,
                                        std::shared_ptr<ReflowReadyEvent> ready_event)
{
    // Encode direction in the scale so SIMD and scalar tails share the same gradient transform.
    if (maximize) { combined_scale = -combined_scale; }
    TORCH_CHECK(!work || half_params.is_contiguous(), "Deferred Ready requires contiguous output");
    auto params_c = params_fp32.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();
    auto half_params_c = half_params.contiguous();

    const size_t param_size = params_c.numel();
    if (param_size == 0) { return 0; }
    reflow_check_halfgrad_types(
        "reflow_ds_adam_step_params_halfgrad", params_c, grads_c, &half_params_c);

    Reflow_Adam_Optimizer worker_opt = reflow_snapshot_param_opt(
        optimizer_id, step, lr, beta1, beta2, epsilon, weight_decay, bias_correction);
    // Honor the worker's CPU affinity to avoid oversubscribing its pinned cores.
    unsigned int reflow_max_omp_threads =
        reflow_resolve_omp_threads(worker_opt.get_num_threads(), reflow_get_available_cpu_count());
    worker_opt.single_ready_writer = work != nullptr;
    auto dispatch = [&](auto half, auto state) {
        using Half = decltype(half);
        using State = decltype(state);
        auto* params = params_c.data_ptr<float>();
        auto* grad = grads_c.data_ptr<Half>();
        auto* momentum = exp_avg_c.data_ptr<State>();
        auto* variance = exp_avg_sq_c.data_ptr<State>();
        auto* output = half_params_c.data_ptr<Half>();
        auto kernel = [=](size_t start, size_t size) mutable {
            worker_opt.Step_8_FP16_HalfGrad<Half, Half, State>(params + start,
                                                               grad + start,
                                                               momentum + start,
                                                               variance + start,
                                                               size,
                                                               output + start,
                                                               combined_scale);
        };
        reflow_run_or_defer(work,
                            destination_offset,
                            reflow_max_omp_threads,
                            half_params_c,
                            {params_c, grads_c, exp_avg_c, exp_avg_sq_c},
                            std::move(kernel),
                            ready_event,
                            param_size);
    };
    reflow_dispatch_half_state("reflow_ds_adam_step_params_halfgrad",
                               grads_c.scalar_type(),
                               exp_avg_c.scalar_type(),
                               dispatch);
    return 0;
}

/* Fused Ready: the FP16/BF16 params plus the FP32 master and the moments of every block whose
 * gradients are finite. Committed element spans are logged at log_base + offset.
 */
int reflow_ds_adam_fused_step_halfgrad(int optimizer_id,
                                       size_t step,
                                       float lr,
                                       float beta1,
                                       float beta2,
                                       float epsilon,
                                       float weight_decay,
                                       bool bias_correction,
                                       torch::Tensor& params_fp32,
                                       torch::Tensor& grads,
                                       torch::Tensor& exp_avg,
                                       torch::Tensor& exp_avg_sq,
                                       torch::Tensor& half_params,
                                       float combined_scale,
                                       bool maximize,
                                       std::shared_ptr<ReflowCommitLog> commit_log,
                                       size_t log_base,
                                       ReflowReadyWork* work,
                                       size_t destination_offset,
                                       std::shared_ptr<ReflowReadyEvent> ready_event)
{
    TORCH_CHECK(commit_log, "A fused Ready needs a commit log");
    if (maximize) { combined_scale = -combined_scale; }
    TORCH_CHECK(!work || half_params.is_contiguous(), "Deferred Ready requires contiguous output");
    auto params_c = params_fp32.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();
    auto half_params_c = half_params.contiguous();
    // The commit writes through these views; a copy made by contiguous() would be lost.
    TORCH_CHECK(params_c.is_alias_of(params_fp32) && exp_avg_c.is_alias_of(exp_avg) &&
                    exp_avg_sq_c.is_alias_of(exp_avg_sq),
                "A fused Ready needs contiguous master and moment tensors");

    const size_t param_size = params_c.numel();
    if (param_size == 0) { return 0; }
    reflow_check_halfgrad_types(
        "reflow_ds_adam_fused_step_halfgrad", params_c, grads_c, &half_params_c);

    Reflow_Adam_Optimizer worker_opt = reflow_snapshot_param_opt(
        optimizer_id, step, lr, beta1, beta2, epsilon, weight_decay, bias_correction);
    unsigned int reflow_max_omp_threads =
        reflow_resolve_omp_threads(worker_opt.get_num_threads(), reflow_get_available_cpu_count());
    worker_opt.single_ready_writer = work != nullptr;
    auto dispatch = [&](auto half, auto state) {
        using Half = decltype(half);
        using State = decltype(state);
        auto* params = params_c.data_ptr<float>();
        auto* grad = grads_c.data_ptr<Half>();
        auto* momentum = exp_avg_c.data_ptr<State>();
        auto* variance = exp_avg_sq_c.data_ptr<State>();
        auto* output = half_params_c.data_ptr<Half>();
        auto kernel = [=](size_t start, size_t size) mutable {
            worker_opt.Step_8_Fused_HalfGrad<Half, Half, State>(params + start,
                                                                grad + start,
                                                                momentum + start,
                                                                variance + start,
                                                                size,
                                                                output + start,
                                                                combined_scale,
                                                                commit_log.get(),
                                                                log_base + start);
        };
        reflow_run_or_defer(work,
                            destination_offset,
                            reflow_max_omp_threads,
                            half_params_c,
                            {params_c, grads_c, exp_avg_c, exp_avg_sq_c},
                            std::move(kernel),
                            ready_event,
                            param_size);
    };
    reflow_dispatch_half_state("reflow_ds_adam_fused_step_halfgrad",
                               grads_c.scalar_type(),
                               exp_avg_c.scalar_type(),
                               dispatch);
    return 0;
}

// Turn a fused step committed at old_scale into the step at new_scale, regenerating the params.
int reflow_ds_adam_rescale_halfgrad(int optimizer_id,
                                    size_t step,
                                    float lr,
                                    float beta1,
                                    float beta2,
                                    float epsilon,
                                    float weight_decay,
                                    bool bias_correction,
                                    torch::Tensor& params_fp32,
                                    torch::Tensor& grads,
                                    torch::Tensor& exp_avg,
                                    torch::Tensor& exp_avg_sq,
                                    torch::Tensor& half_params,
                                    float old_scale,
                                    float new_scale,
                                    bool maximize,
                                    ReflowReadyWork* work,
                                    size_t destination_offset,
                                    std::shared_ptr<ReflowReadyEvent> ready_event)
{
    if (maximize) {
        old_scale = -old_scale;
        new_scale = -new_scale;
    }
    TORCH_CHECK(!work || half_params.is_contiguous(), "Deferred Ready requires contiguous output");
    auto params_c = params_fp32.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();
    auto half_params_c = half_params.contiguous();
    TORCH_CHECK(params_c.is_alias_of(params_fp32) && exp_avg_c.is_alias_of(exp_avg) &&
                    exp_avg_sq_c.is_alias_of(exp_avg_sq),
                "A rescale needs contiguous master and moment tensors");

    const size_t param_size = params_c.numel();
    if (param_size == 0) { return 0; }
    reflow_check_halfgrad_types(
        "reflow_ds_adam_rescale_halfgrad", params_c, grads_c, &half_params_c);

    Reflow_Adam_Optimizer worker_opt = reflow_snapshot_param_opt(
        optimizer_id, step, lr, beta1, beta2, epsilon, weight_decay, bias_correction);
    unsigned int reflow_max_omp_threads =
        reflow_resolve_omp_threads(worker_opt.get_num_threads(), reflow_get_available_cpu_count());
    worker_opt.single_ready_writer = work != nullptr;
    auto dispatch = [&](auto half, auto state) {
        using Half = decltype(half);
        using State = decltype(state);
        auto* params = params_c.data_ptr<float>();
        auto* grad = grads_c.data_ptr<Half>();
        auto* momentum = exp_avg_c.data_ptr<State>();
        auto* variance = exp_avg_sq_c.data_ptr<State>();
        auto* output = half_params_c.data_ptr<Half>();
        auto kernel = [=](size_t start, size_t size) mutable {
            worker_opt.Step_8_Rescale_HalfGrad<Half, Half, State>(params + start,
                                                                  grad + start,
                                                                  momentum + start,
                                                                  variance + start,
                                                                  size,
                                                                  output + start,
                                                                  old_scale,
                                                                  new_scale);
        };
        reflow_run_or_defer(work,
                            destination_offset,
                            reflow_max_omp_threads,
                            half_params_c,
                            {params_c, grads_c, exp_avg_c, exp_avg_sq_c},
                            std::move(kernel),
                            ready_event,
                            param_size);
    };
    reflow_dispatch_half_state("reflow_ds_adam_rescale_halfgrad",
                               grads_c.scalar_type(),
                               exp_avg_c.scalar_type(),
                               dispatch);
    return 0;
}

// Undo a fused step, up to rounding, on the caller's team.
int reflow_ds_adam_rollback_halfgrad(int optimizer_id,
                                     size_t step,
                                     float lr,
                                     float beta1,
                                     float beta2,
                                     float epsilon,
                                     float weight_decay,
                                     bool bias_correction,
                                     torch::Tensor& params_fp32,
                                     torch::Tensor& grads,
                                     torch::Tensor& exp_avg,
                                     torch::Tensor& exp_avg_sq,
                                     float combined_scale,
                                     bool maximize)
{
    if (maximize) { combined_scale = -combined_scale; }
    auto params_c = params_fp32.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();
    TORCH_CHECK(params_c.is_alias_of(params_fp32) && exp_avg_c.is_alias_of(exp_avg) &&
                    exp_avg_sq_c.is_alias_of(exp_avg_sq),
                "A rollback needs contiguous master and moment tensors");

    const size_t param_size = params_c.numel();
    if (param_size == 0) { return 0; }
    reflow_check_halfgrad_types("reflow_ds_adam_rollback_halfgrad", params_c, grads_c, nullptr);

    Reflow_Adam_Optimizer worker_opt = reflow_snapshot_param_opt(
        optimizer_id, step, lr, beta1, beta2, epsilon, weight_decay, bias_correction);
    unsigned int reflow_max_omp_threads =
        reflow_resolve_omp_threads(worker_opt.get_num_threads(), reflow_get_available_cpu_count());
    auto dispatch = [&](auto half, auto state) {
        using Half = decltype(half);
        using State = decltype(state);
        auto* params = params_c.data_ptr<float>();
        auto* grad = grads_c.data_ptr<Half>();
        auto* momentum = exp_avg_c.data_ptr<State>();
        auto* variance = exp_avg_sq_c.data_ptr<State>();
        auto kernel = [=](size_t start, size_t size) mutable {
            worker_opt.Step_8_Rollback_HalfGrad<Half, State>(params + start,
                                                             grad + start,
                                                             momentum + start,
                                                             variance + start,
                                                             size,
                                                             combined_scale);
        };
        reflow_run_or_defer(nullptr,
                            0,
                            reflow_max_omp_threads,
                            torch::Tensor(),
                            {},
                            std::move(kernel),
                            nullptr,
                            param_size);
    };
    reflow_dispatch_half_state("reflow_ds_adam_rollback_halfgrad",
                               grads_c.scalar_type(),
                               exp_avg_c.scalar_type(),
                               dispatch);
    return 0;
}

// Commit the FP32 master and optimizer state from half-precision gradients.
int reflow_ds_adam_state_step_halfgrad(int optimizer_id,
                                       size_t step,
                                       float lr,
                                       float beta1,
                                       float beta2,
                                       float epsilon,
                                       float weight_decay,
                                       bool bias_correction,
                                       torch::Tensor& params_fp32,
                                       torch::Tensor& grads,
                                       torch::Tensor& exp_avg,
                                       torch::Tensor& exp_avg_sq,
                                       float combined_scale,
                                       bool skip_increment_step,
                                       bool maximize)
{
    // Encode direction in the scale so SIMD and scalar tails share the same gradient transform.
    if (maximize) { combined_scale = -combined_scale; }
    unsigned int total_cpus = reflow_get_available_cpu_count();
    int configured_num_threads = s_reflow_optimizers[optimizer_id].state_opt->get_num_threads();
    unsigned int max_omp_threads = reflow_resolve_omp_threads(configured_num_threads, total_cpus);
    int original_num_threads = omp_get_max_threads();
    omp_set_num_threads(max_omp_threads);

    auto params_c = params_fp32.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();

    const size_t param_size = params_c.numel();
    if (param_size == 0) {
        omp_set_num_threads(original_num_threads);
        return 0;
    }

    c10::ScalarType param_type = at::typeMetaToScalarType(params_c.options().dtype());
    c10::ScalarType grad_type = at::typeMetaToScalarType(grads_c.options().dtype());
    c10::ScalarType state_type = at::typeMetaToScalarType(exp_avg_c.options().dtype());

    if (param_type != torch::kFloat32) {
        omp_set_num_threads(original_num_threads);
        throw std::runtime_error("reflow_ds_adam_state_step_halfgrad expects FP32 params tensor");
    }
    if (grad_type != torch::kFloat16 && grad_type != torch::kBFloat16) {
        omp_set_num_threads(original_num_threads);
        throw std::runtime_error(
            "reflow_ds_adam_state_step_halfgrad expects FP16 or BF16 gradient tensor");
    }

    std::shared_ptr<Reflow_Adam_Optimizer> opt = s_reflow_optimizers[optimizer_id].state_opt;
    if (!skip_increment_step) {
        opt->IncrementStep(step, beta1, beta2);
        opt->update_state(lr, epsilon, weight_decay, bias_correction);
    }
#if defined(__AVX512__) or defined(__AVX256__)
    if (grad_type == torch::kFloat16 && state_type == torch::kFloat32) {
        opt->Step_8_State_HalfGrad<c10::Half, float>(params_c.data_ptr<float>(),
                                                     grads_c.data_ptr<c10::Half>(),
                                                     exp_avg_c.data_ptr<float>(),
                                                     exp_avg_sq_c.data_ptr<float>(),
                                                     param_size,
                                                     combined_scale);
    } else if (grad_type == torch::kFloat16 && state_type == torch::kFloat16) {
        opt->Step_8_State_HalfGrad<c10::Half, c10::Half>(params_c.data_ptr<float>(),
                                                         grads_c.data_ptr<c10::Half>(),
                                                         exp_avg_c.data_ptr<c10::Half>(),
                                                         exp_avg_sq_c.data_ptr<c10::Half>(),
                                                         param_size,
                                                         combined_scale);
#if defined(__AVX512__) or defined(__AVX256__)
    } else if (grad_type == torch::kBFloat16 && state_type == torch::kFloat32) {
        opt->Step_8_State_HalfGrad<c10::BFloat16, float>(params_c.data_ptr<float>(),
                                                         grads_c.data_ptr<c10::BFloat16>(),
                                                         exp_avg_c.data_ptr<float>(),
                                                         exp_avg_sq_c.data_ptr<float>(),
                                                         param_size,
                                                         combined_scale);
    } else if (grad_type == torch::kBFloat16 && state_type == torch::kBFloat16) {
        opt->Step_8_State_HalfGrad<c10::BFloat16, c10::BFloat16>(
            params_c.data_ptr<float>(),
            grads_c.data_ptr<c10::BFloat16>(),
            exp_avg_c.data_ptr<c10::BFloat16>(),
            exp_avg_sq_c.data_ptr<c10::BFloat16>(),
            param_size,
            combined_scale);
#endif
    } else
#endif
    {
        omp_set_num_threads(original_num_threads);
        throw std::runtime_error(
            "reflow_ds_adam_state_step_halfgrad: unsupported combination of grad/state dtypes");
    }
    omp_set_num_threads(original_num_threads);
    return 0;
}

int reflow_destroy_adam_optimizer(int optimizer_id)
{
    s_reflow_optimizers.erase(optimizer_id);

    return 0;
}

/* BF16/FP16 gradient accumulation using AVX: dst[i] += src[i].
 * Both tensors must be contiguous BF16/FP16 tensors on CPU.
 */
int reflow_ds_bf16_accumulate(torch::Tensor& dst, torch::Tensor& src)
{
    auto dst_c = dst.contiguous();
    auto src_c = src.contiguous();

    const size_t param_size = dst_c.numel();
    if (param_size == 0) { return 0; }

    if (src_c.numel() != static_cast<long>(param_size)) {
        throw std::runtime_error("reflow_ds_bf16_accumulate: src and dst must have same numel");
    }

    c10::ScalarType dst_type = at::typeMetaToScalarType(dst_c.options().dtype());
    c10::ScalarType src_type = at::typeMetaToScalarType(src_c.options().dtype());

    if (dst_type != src_type) {
        throw std::runtime_error("reflow_ds_bf16_accumulate: dst and src must have same dtype");
    }

#if defined(__AVX512__) or defined(__AVX256__)
    // Accumulation runs in bucket workers too; do not oversubscribe their smaller CPU masks.
    unsigned int num_threads = std::min(static_cast<unsigned int>(omp_get_max_threads()),
                                        reflow_get_available_cpu_count());
    if (dst_type == torch::kBFloat16) {
        c10::BFloat16* dst_ptr = dst_c.data_ptr<c10::BFloat16>();
        c10::BFloat16* src_ptr = src_c.data_ptr<c10::BFloat16>();

        // AVX512 BF16 accumulation: load as FP32, add, store as BF16.
        constexpr int span = 8;
        size_t rounded_size = ROUND_DOWN(param_size, SIMD_WIDTH * span);

        ReflowCPUAffinity affinity;
#pragma omp parallel num_threads(num_threads)
        {
            affinity.apply();
#pragma omp for schedule(static) nowait
            for (size_t i = 0; i < rounded_size; i += SIMD_WIDTH * span) {
                AVX_Data dst_4[span];
                AVX_Data src_4[span];
                reflow_simd_load<span>(dst_4, dst_ptr + i);
                reflow_simd_load<span>(src_4, src_ptr + i);
                simd_add<span>(dst_4, dst_4, src_4);
                reflow_simd_store<span>(dst_ptr + i, dst_4);
            }
        }

        for (size_t i = rounded_size; i < param_size; ++i) {
            float dst_val = static_cast<float>(dst_ptr[i]);
            float src_val = static_cast<float>(src_ptr[i]);
            dst_ptr[i] = static_cast<c10::BFloat16>(dst_val + src_val);
        }
        return 0;
    }
#endif

#if defined(__AVX512__) or defined(__AVX256__)
    if (dst_type == torch::kFloat16) {
        c10::Half* dst_ptr = dst_c.data_ptr<c10::Half>();
        c10::Half* src_ptr = src_c.data_ptr<c10::Half>();

        // AVX FP16 accumulation: load as FP32, add, store as FP16.
        constexpr int span = 8;
        size_t rounded_size = ROUND_DOWN(param_size, SIMD_WIDTH * span);

        ReflowCPUAffinity affinity;
#pragma omp parallel num_threads(num_threads)
        {
            affinity.apply();
#pragma omp for schedule(static) nowait
            for (size_t i = 0; i < rounded_size; i += SIMD_WIDTH * span) {
                AVX_Data dst_4[span];
                AVX_Data src_4[span];
                reflow_simd_load<span>(dst_4, dst_ptr + i);
                reflow_simd_load<span>(src_4, src_ptr + i);
                simd_add<span>(dst_4, dst_4, src_4);
                reflow_simd_store<span>(dst_ptr + i, dst_4);
            }
        }

        for (size_t i = rounded_size; i < param_size; ++i) {
            float dst_val = static_cast<float>(dst_ptr[i]);
            float src_val = static_cast<float>(src_ptr[i]);
            dst_ptr[i] = static_cast<c10::Half>(dst_val + src_val);
        }
        return 0;
    }
#endif

    throw std::runtime_error(
        "reflow_ds_bf16_accumulate: only BF16 and FP16 (with AVX2/AVX512) are supported");
}
