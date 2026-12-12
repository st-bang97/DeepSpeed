// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

#pragma once

#define NOMINMAX  // Windows idiosyncrasy
                  // https://stackoverflow.com/questions/4913922/possible-problems-with-nominmax-on-visual-c

#if defined(_OPENMP)
#include <omp.h>
#else
/* Builds without OpenMP (e.g. Apple clang without libomp) run the kernels on one thread. */
inline int omp_get_max_threads() { return 1; }
inline int omp_get_num_procs() { return 1; }
inline void omp_set_num_threads(int) {}
#endif
#include <stdio.h>
#include <torch/extension.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include "reflow_cpu_affinity.h"
#include "reflow_ready.h"
#include "reflow_simd.h"

// What one pass of the half-gradient Adam kernel stores: the new FP16/BF16 params (Ready), the
// FP32 master and the moments (Persist), or both at once (fused Ready).
enum ReflowAdamStore : int { kReflowStoreHalf = 0, kReflowStoreState = 1, kReflowStoreBoth = 2 };

// A fused Ready commits the master and the moments in blocks of this many elements. Each block's
// gradients are checked for non-finite values first, so a block is either committed whole or left
// to Persist and the commit log tells which.
constexpr size_t kReflowCommitBlockElems = 1 << 16;

// True when every gradient of the span is finite.
template <typename ds_grad_precision_t>
inline bool reflow_all_finite(ds_grad_precision_t* grads, size_t size)
{
    size_t i = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    const size_t rounded_size = ROUND_DOWN(size, SIMD_WIDTH);
    for (; i < rounded_size; i += SIMD_WIDTH) {
        AVX_Data grad_4[1];
        reflow_simd_load<1>(grad_4, grads + i);
        if (!reflow_simd_all_finite<1>(grad_4)) return false;
    }
#endif
    for (; i < size; ++i) {
        if (!std::isfinite(static_cast<float>(grads[i]))) return false;
    }
    return true;
}

class Reflow_Adam_Optimizer {
public:
    Reflow_Adam_Optimizer(float alpha = 1e-3,
                          float betta1 = 0.9,
                          float betta2 = 0.999,
                          float eps = 1e-8,
                          float weight_decay = 0,
                          bool adamw_mode = true)
        : _alpha(alpha),
          _betta1(betta1),
          _betta2(betta2),
          _eps(eps),
          _weight_decay(weight_decay),
          _betta1_t(1.0),
          _betta2_t(1.0),
          _step(0),
          _bias_correction1(1.0),
          _bias_correction2(1.0),
          _adamw_mode(adamw_mode),
          _num_threads(-1)
    {
    }
    ~Reflow_Adam_Optimizer() {}

#if defined(__AVX512__) or defined(__AVX256__)
    // Adam over the SIMD-aligned prefix of a half-precision gradient. store_mode selects the
    // new FP16/BF16 params (param generation), the FP32 master and the state (commit), or both.
    template <int span,
              typename ds_master_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t,
              typename ds_store_precision_t,
              int store_mode>
    void Step_AVX_HalfGrad(size_t* rounded_size,
                           ds_master_precision_t* _params,
                           ds_grad_precision_t* grads_half,
                           ds_state_precision_t* _exp_avg,
                           ds_state_precision_t* _exp_avg_sq,
                           size_t param_size,
                           ds_store_precision_t* half_params,
                           float combined_scale,
                           bool serial);

    template <int span,
              typename ds_master_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t,
              typename ds_store_precision_t,
              bool unscale_grads,
              bool decay_grad,
              bool decay_param,
              int store_mode>
    void Step_AVX_HalfGrad_Loop(size_t rounded_size,
                                ds_master_precision_t* _params,
                                ds_grad_precision_t* grads_half,
                                ds_state_precision_t* _exp_avg,
                                ds_state_precision_t* _exp_avg_sq,
                                ds_store_precision_t* half_params,
                                float combined_scale,
                                bool serial);

    // Turn a committed step at old_scale into the step at new_scale, in one pass.
    template <int span,
              typename ds_master_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t,
              typename ds_store_precision_t>
    void Rescale_AVX_HalfGrad(size_t* rounded_size,
                              ds_master_precision_t* _params,
                              ds_grad_precision_t* grads_half,
                              ds_state_precision_t* _exp_avg,
                              ds_state_precision_t* _exp_avg_sq,
                              size_t param_size,
                              ds_store_precision_t* half_params,
                              float old_scale,
                              float new_scale);

    // Undo a committed step.
    template <int span,
              typename ds_master_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t>
    void Rollback_AVX_HalfGrad(size_t* rounded_size,
                               ds_master_precision_t* _params,
                               ds_grad_precision_t* grads_half,
                               ds_state_precision_t* _exp_avg,
                               ds_state_precision_t* _exp_avg_sq,
                               size_t param_size,
                               float combined_scale);
#endif
    inline void IncrementStep(size_t step, float beta1, float beta2)
    {
        if (beta1 != _betta1 || beta2 != _betta2) {
            _step = step;
            _betta1 = beta1;
            _betta2 = beta2;
            _betta1_t = std::pow(_betta1, step);
            _betta2_t = std::pow(_betta2, step);
        } else {
            if (step == _step + 1) {  // first optimizer step increase
                _step++;
                _betta1_t *= _betta1;
                _betta2_t *= _betta2;
            } else if (step ==
                       _step) {  // no need to update step; beta1_t and beta2_t already updated
                return;
            } else {  // support step increase not equal to 1
                _betta1_t = std::pow(_betta1, step);
                _betta2_t = std::pow(_betta2, step);
                _step = step;
            }
        }
    }
    inline void update_state(float lr, float epsilon, float weight_decay, bool bias_correction)
    {
        _alpha = lr;
        _eps = epsilon;
        _weight_decay = weight_decay;

        _bias_correction1 = 1.0f;
        _bias_correction2 = 1.0f;
        if (bias_correction == 1) {
            _bias_correction1 = 1 - _betta1_t;
            _bias_correction2 = 1 / sqrt(1 - _betta2_t);
        }
    }

    /* -1 (the default) means "use all available cores"; a positive value caps the
     * OpenMP thread count for the CPU-Adam state update.
     */
    bool single_ready_writer = false;
    inline void set_num_threads(int num_threads) { _num_threads = num_threads; }
    inline int get_num_threads() const { return _num_threads; }

    // Half/BFloat16 gradient wrapper, params-only FP16/BF16 store.
    template <typename ds_master_precision_t,
              typename ds_store_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t>
    void Step_8_FP16_HalfGrad(ds_master_precision_t* _params,
                              ds_grad_precision_t* grads_half,
                              ds_state_precision_t* _exp_avg,
                              ds_state_precision_t* _exp_avg_sq,
                              size_t _param_size,
                              ds_store_precision_t* half_params,
                              float combined_scale);
    // Half/BFloat16 gradient wrapper, state-only update.
    template <typename ds_master_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t>
    void Step_8_State_HalfGrad(ds_master_precision_t* _params,
                               ds_grad_precision_t* grads_half,
                               ds_state_precision_t* _exp_avg,
                               ds_state_precision_t* _exp_avg_sq,
                               size_t _param_size,
                               float combined_scale = 1.0f);
    // Fused Ready: the FP16/BF16 params and, block by block where the gradients are finite, the
    // FP32 master and the state. Committed blocks are logged at log_base + their offset.
    template <typename ds_master_precision_t,
              typename ds_store_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t>
    void Step_8_Fused_HalfGrad(ds_master_precision_t* _params,
                               ds_grad_precision_t* grads_half,
                               ds_state_precision_t* _exp_avg,
                               ds_state_precision_t* _exp_avg_sq,
                               size_t _param_size,
                               ds_store_precision_t* half_params,
                               float combined_scale,
                               ReflowCommitLog* commit_log,
                               size_t log_base);
    // Change a fused step committed at old_scale into the step at new_scale and regenerate the
    // FP16/BF16 params. The decay term does not depend on the gradient scale, so only the Adam
    // update is undone and redone; the result differs from a fresh step by rounding only.
    template <typename ds_master_precision_t,
              typename ds_store_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t>
    void Step_8_Rescale_HalfGrad(ds_master_precision_t* _params,
                                 ds_grad_precision_t* grads_half,
                                 ds_state_precision_t* _exp_avg,
                                 ds_state_precision_t* _exp_avg_sq,
                                 size_t _param_size,
                                 ds_store_precision_t* half_params,
                                 float old_scale,
                                 float new_scale);
    // Undo a fused step on finite gradients, up to rounding.
    template <typename ds_master_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t>
    void Step_8_Rollback_HalfGrad(ds_master_precision_t* _params,
                                  ds_grad_precision_t* grads_half,
                                  ds_state_precision_t* _exp_avg,
                                  ds_state_precision_t* _exp_avg_sq,
                                  size_t _param_size,
                                  float combined_scale);

private:
    // One pass over the span: the SIMD loops of decreasing width, then the scalar tail. With
    // serial, every loop runs on the calling thread.
    template <typename ds_master_precision_t,
              typename ds_store_precision_t,
              typename ds_grad_precision_t,
              typename ds_state_precision_t,
              int store_mode>
    void Step_Pass_HalfGrad(ds_master_precision_t* _params,
                            ds_grad_precision_t* grads_half,
                            ds_state_precision_t* _exp_avg,
                            ds_state_precision_t* _exp_avg_sq,
                            size_t _param_size,
                            ds_store_precision_t* half_params,
                            float combined_scale,
                            bool serial);

    float _alpha;
    float _betta1;
    float _betta2;
    float _eps;
    float _weight_decay;

    float _betta1_t;
    float _betta2_t;
    size_t _step;

    float _bias_correction1;
    float _bias_correction2;

    bool _adamw_mode;

    // OpenMP thread cap for the CPU-Adam state update; -1 means all available cores.
    int _num_threads;
};

#if defined(__AVX512__) or defined(__AVX256__)

/* Half/BFloat16 gradient path: params stay FP32, grads are Half/BFloat16,
 * arithmetic is FP32, results stored to FP32 params and state.
 */
template <int span,
          typename ds_master_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t,
          typename ds_store_precision_t,
          int store_mode>
void Reflow_Adam_Optimizer::Step_AVX_HalfGrad(size_t* rounded_size,
                                              ds_master_precision_t* _params,
                                              ds_grad_precision_t* grads_half,
                                              ds_state_precision_t* _exp_avg,
                                              ds_state_precision_t* _exp_avg_sq,
                                              size_t _param_size,
                                              ds_store_precision_t* half_params,
                                              float combined_scale,
                                              bool serial)
{
    size_t new_rounded_size = ROUND_DOWN(_param_size, SIMD_WIDTH * span);

    // Pick the loop specialized for this step's flags, so no per-element branch remains.
    // A negative scale folds maximizing into the existing gradient multiply, before weight decay.
    bool unscale_grads = (combined_scale != 1.0f);
    bool decay_grad = (_weight_decay > 0 && !_adamw_mode);
    bool decay_param = (_weight_decay > 0 && _adamw_mode);
    using M = ds_master_precision_t;
    using G = ds_grad_precision_t;
    using S = ds_state_precision_t;
    using H = ds_store_precision_t;
    if (unscale_grads && decay_grad) {
        Step_AVX_HalfGrad_Loop<span, M, G, S, H, true, true, false, store_mode>(new_rounded_size,
                                                                                _params,
                                                                                grads_half,
                                                                                _exp_avg,
                                                                                _exp_avg_sq,
                                                                                half_params,
                                                                                combined_scale,
                                                                                serial);
    } else if (unscale_grads && decay_param) {
        Step_AVX_HalfGrad_Loop<span, M, G, S, H, true, false, true, store_mode>(new_rounded_size,
                                                                                _params,
                                                                                grads_half,
                                                                                _exp_avg,
                                                                                _exp_avg_sq,
                                                                                half_params,
                                                                                combined_scale,
                                                                                serial);
    } else if (unscale_grads) {
        Step_AVX_HalfGrad_Loop<span, M, G, S, H, true, false, false, store_mode>(new_rounded_size,
                                                                                 _params,
                                                                                 grads_half,
                                                                                 _exp_avg,
                                                                                 _exp_avg_sq,
                                                                                 half_params,
                                                                                 combined_scale,
                                                                                 serial);
    } else if (decay_grad) {
        Step_AVX_HalfGrad_Loop<span, M, G, S, H, false, true, false, store_mode>(new_rounded_size,
                                                                                 _params,
                                                                                 grads_half,
                                                                                 _exp_avg,
                                                                                 _exp_avg_sq,
                                                                                 half_params,
                                                                                 combined_scale,
                                                                                 serial);
    } else if (decay_param) {
        Step_AVX_HalfGrad_Loop<span, M, G, S, H, false, false, true, store_mode>(new_rounded_size,
                                                                                 _params,
                                                                                 grads_half,
                                                                                 _exp_avg,
                                                                                 _exp_avg_sq,
                                                                                 half_params,
                                                                                 combined_scale,
                                                                                 serial);
    } else {
        Step_AVX_HalfGrad_Loop<span, M, G, S, H, false, false, false, store_mode>(new_rounded_size,
                                                                                  _params,
                                                                                  grads_half,
                                                                                  _exp_avg,
                                                                                  _exp_avg_sq,
                                                                                  half_params,
                                                                                  combined_scale,
                                                                                  serial);
    }

    *rounded_size = new_rounded_size;
}

// Template flags eliminate per-element branches from each specialized loop.
template <int span,
          typename ds_master_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t,
          typename ds_store_precision_t,
          bool unscale_grads,
          bool decay_grad,
          bool decay_param,
          int store_mode>
void Reflow_Adam_Optimizer::Step_AVX_HalfGrad_Loop(size_t rounded_size,
                                                   ds_master_precision_t* _params,
                                                   ds_grad_precision_t* grads_half,
                                                   ds_state_precision_t* _exp_avg,
                                                   ds_state_precision_t* _exp_avg_sq,
                                                   ds_store_precision_t* half_params,
                                                   float combined_scale,
                                                   bool serial)
{
    AVX_Data betta1_4;
    betta1_4.data = SIMD_SET(_betta1);
    AVX_Data betta2_4;
    betta2_4.data = SIMD_SET(_betta2);

    float betta1_minus1 = 1 - _betta1;
    float betta2_minus1 = 1 - _betta2;
    AVX_Data betta1_minus1_4;
    betta1_minus1_4.data = SIMD_SET(betta1_minus1);
    AVX_Data betta2_minus1_4;
    betta2_minus1_4.data = SIMD_SET(betta2_minus1);

    AVX_Data bias2_sqrt;
    bias2_sqrt.data = SIMD_SET(_bias_correction2);

    AVX_Data eps_4;
    eps_4.data = SIMD_SET(_eps);

    float step_size = -1 * _alpha / _bias_correction1;
    AVX_Data step_size_4;
    step_size_4.data = SIMD_SET(step_size);

    // Adam folds the decay into the gradient; AdamW decays the parameter by lr * weight_decay.
    float w_decay = -1 * _alpha * _weight_decay;
    AVX_Data weight_decay4;
    if (decay_grad) { weight_decay4.data = SIMD_SET(_weight_decay); }
    if (decay_param) { weight_decay4.data = SIMD_SET(w_decay); }

    AVX_Data unscale_factor;
    if (unscale_grads) { unscale_factor.data = SIMD_SET(1.0f / combined_scale); }

    constexpr bool store_half = store_mode != kReflowStoreState;
    constexpr bool store_state = store_mode != kReflowStoreHalf;
    const bool stream_output = store_half && reflow_stream_ready_output<span>(half_params);
    reflow_ready_loop(rounded_size, SIMD_WIDTH * span, serial, stream_output, [&](size_t i) {
        AVX_Data grad_4[span];
        reflow_simd_load<span>(grad_4, grads_half + i);
        if (unscale_grads) { simd_mul<span>(grad_4, grad_4, unscale_factor); }
        AVX_Data momentum_4[span];
        reflow_simd_load<span>(momentum_4, _exp_avg + i);
        AVX_Data variance_4[span];
        reflow_simd_load<span>(variance_4, _exp_avg_sq + i);
        AVX_Data param_4[span];
        reflow_simd_load<span>(param_4, _params + i);

        if (decay_grad) { simd_fma<span>(grad_4, param_4, weight_decay4, grad_4); }
        simd_mul<span>(momentum_4, momentum_4, betta1_4);
        simd_fma<span>(momentum_4, grad_4, betta1_minus1_4, momentum_4);
        simd_mul<span>(variance_4, variance_4, betta2_4);
        simd_mul<span>(grad_4, grad_4, grad_4);
        simd_fma<span>(variance_4, grad_4, betta2_minus1_4, variance_4);
        simd_sqrt<span>(grad_4, variance_4);
        simd_fma<span>(grad_4, grad_4, bias2_sqrt, eps_4);
        simd_div<span>(grad_4, momentum_4, grad_4);
        if (decay_param) { simd_fma<span>(param_4, param_4, weight_decay4, param_4); }
        simd_fma<span>(param_4, grad_4, step_size_4, param_4);

        if constexpr (store_half) {
            // Param generation leaves the FP32 master and the state to the later commit.
            reflow_simd_store_ready<span>(half_params + i, param_4, stream_output);
        }
        if constexpr (store_state) {
            reflow_simd_store<span>(_params + i, param_4);
            reflow_simd_store<span>(_exp_avg + i, momentum_4);
            reflow_simd_store<span>(_exp_avg_sq + i, variance_4);
        }
    });
}

template <int span,
          typename ds_master_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t,
          typename ds_store_precision_t>
void Reflow_Adam_Optimizer::Rescale_AVX_HalfGrad(size_t* rounded_size,
                                                 ds_master_precision_t* _params,
                                                 ds_grad_precision_t* grads_half,
                                                 ds_state_precision_t* _exp_avg,
                                                 ds_state_precision_t* _exp_avg_sq,
                                                 size_t _param_size,
                                                 ds_store_precision_t* half_params,
                                                 float old_scale,
                                                 float new_scale)
{
    size_t new_rounded_size = ROUND_DOWN(_param_size, SIMD_WIDTH * span);

    AVX_Data betta1_minus1_4;
    betta1_minus1_4.data = SIMD_SET(1 - _betta1);
    AVX_Data betta2_minus1_4;
    betta2_minus1_4.data = SIMD_SET(1 - _betta2);
    AVX_Data bias2_sqrt;
    bias2_sqrt.data = SIMD_SET(_bias_correction2);
    AVX_Data eps_4;
    eps_4.data = SIMD_SET(_eps);
    float step_size = -1 * _alpha / _bias_correction1;
    AVX_Data step_size_4;
    step_size_4.data = SIMD_SET(step_size);
    AVX_Data undo_step_size_4;
    undo_step_size_4.data = SIMD_SET(-step_size);
    AVX_Data old_unscale_4;
    old_unscale_4.data = SIMD_SET(1.0f / old_scale);
    AVX_Data new_unscale_4;
    new_unscale_4.data = SIMD_SET(1.0f / new_scale);
    const bool decay_grad = (_weight_decay > 0 && !_adamw_mode);
    AVX_Data weight_decay4;
    weight_decay4.data = SIMD_SET(_weight_decay);

    const bool stream_output = reflow_stream_ready_output<span>(half_params);
    reflow_ready_loop(
        new_rounded_size, SIMD_WIDTH * span, single_ready_writer, stream_output, [&](size_t i) {
            AVX_Data grad_4[span];
            reflow_simd_load<span>(grad_4, grads_half + i);
            AVX_Data momentum_4[span];
            reflow_simd_load<span>(momentum_4, _exp_avg + i);
            AVX_Data variance_4[span];
            reflow_simd_load<span>(variance_4, _exp_avg_sq + i);
            AVX_Data param_4[span];
            reflow_simd_load<span>(param_4, _params + i);

            // Undo the Adam update of the committed step. For AdamW this leaves the decayed
            // param; for Adam, the param of before the step.
            AVX_Data update_4[span];
            simd_sqrt<span>(update_4, variance_4);
            simd_fma<span>(update_4, update_4, bias2_sqrt, eps_4);
            simd_div<span>(update_4, momentum_4, update_4);
            simd_fma<span>(param_4, update_4, undo_step_size_4, param_4);

            AVX_Data old_grad_4[span];
            simd_mul<span>(old_grad_4, grad_4, old_unscale_4);
            AVX_Data new_grad_4[span];
            simd_mul<span>(new_grad_4, grad_4, new_unscale_4);
            if (decay_grad) {
                simd_fma<span>(old_grad_4, param_4, weight_decay4, old_grad_4);
                simd_fma<span>(new_grad_4, param_4, weight_decay4, new_grad_4);
            }
            // The moments are linear in the gradient and in its square.
            reflow_simd_sub<span>(update_4, new_grad_4, old_grad_4);
            simd_fma<span>(momentum_4, update_4, betta1_minus1_4, momentum_4);
            simd_mul<span>(new_grad_4, new_grad_4, new_grad_4);
            simd_mul<span>(old_grad_4, old_grad_4, old_grad_4);
            reflow_simd_sub<span>(update_4, new_grad_4, old_grad_4);
            simd_fma<span>(variance_4, update_4, betta2_minus1_4, variance_4);
            reflow_simd_clamp_nonnegative<span>(variance_4);

            simd_sqrt<span>(update_4, variance_4);
            simd_fma<span>(update_4, update_4, bias2_sqrt, eps_4);
            simd_div<span>(update_4, momentum_4, update_4);
            simd_fma<span>(param_4, update_4, step_size_4, param_4);

            reflow_simd_store<span>(_params + i, param_4);
            reflow_simd_store<span>(_exp_avg + i, momentum_4);
            reflow_simd_store<span>(_exp_avg_sq + i, variance_4);
            reflow_simd_store_ready<span>(half_params + i, param_4, stream_output);
        });

    *rounded_size = new_rounded_size;
}

template <int span,
          typename ds_master_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t>
void Reflow_Adam_Optimizer::Rollback_AVX_HalfGrad(size_t* rounded_size,
                                                  ds_master_precision_t* _params,
                                                  ds_grad_precision_t* grads_half,
                                                  ds_state_precision_t* _exp_avg,
                                                  ds_state_precision_t* _exp_avg_sq,
                                                  size_t _param_size,
                                                  float combined_scale)
{
    size_t new_rounded_size = ROUND_DOWN(_param_size, SIMD_WIDTH * span);

    AVX_Data neg_betta1_minus1_4;
    neg_betta1_minus1_4.data = SIMD_SET(_betta1 - 1);
    AVX_Data neg_betta2_minus1_4;
    neg_betta2_minus1_4.data = SIMD_SET(_betta2 - 1);
    // With a zero beta the earlier moment is unrecoverable and unused: leave zero.
    AVX_Data inv_betta1_4;
    inv_betta1_4.data = SIMD_SET(_betta1 > 0 ? 1.0f / _betta1 : 0.0f);
    AVX_Data inv_betta2_4;
    inv_betta2_4.data = SIMD_SET(_betta2 > 0 ? 1.0f / _betta2 : 0.0f);
    AVX_Data bias2_sqrt;
    bias2_sqrt.data = SIMD_SET(_bias_correction2);
    AVX_Data eps_4;
    eps_4.data = SIMD_SET(_eps);
    AVX_Data undo_step_size_4;
    undo_step_size_4.data = SIMD_SET(_alpha / _bias_correction1);
    AVX_Data unscale_4;
    unscale_4.data = SIMD_SET(1.0f / combined_scale);
    const bool decay_grad = (_weight_decay > 0 && !_adamw_mode);
    const bool decay_param = (_weight_decay > 0 && _adamw_mode);
    AVX_Data weight_decay4;
    weight_decay4.data = SIMD_SET(_weight_decay);
    AVX_Data undo_decay_4;
    undo_decay_4.data = SIMD_SET(1.0f / (1.0f - _alpha * _weight_decay));

    reflow_ready_loop(
        new_rounded_size, SIMD_WIDTH * span, single_ready_writer, false, [&](size_t i) {
            AVX_Data grad_4[span];
            reflow_simd_load<span>(grad_4, grads_half + i);
            AVX_Data momentum_4[span];
            reflow_simd_load<span>(momentum_4, _exp_avg + i);
            AVX_Data variance_4[span];
            reflow_simd_load<span>(variance_4, _exp_avg_sq + i);
            AVX_Data param_4[span];
            reflow_simd_load<span>(param_4, _params + i);

            AVX_Data update_4[span];
            simd_sqrt<span>(update_4, variance_4);
            simd_fma<span>(update_4, update_4, bias2_sqrt, eps_4);
            simd_div<span>(update_4, momentum_4, update_4);
            simd_fma<span>(param_4, update_4, undo_step_size_4, param_4);
            if (decay_param) { simd_mul<span>(param_4, param_4, undo_decay_4); }

            simd_mul<span>(grad_4, grad_4, unscale_4);
            if (decay_grad) { simd_fma<span>(grad_4, param_4, weight_decay4, grad_4); }
            simd_fma<span>(momentum_4, grad_4, neg_betta1_minus1_4, momentum_4);
            simd_mul<span>(momentum_4, momentum_4, inv_betta1_4);
            simd_mul<span>(grad_4, grad_4, grad_4);
            simd_fma<span>(variance_4, grad_4, neg_betta2_minus1_4, variance_4);
            simd_mul<span>(variance_4, variance_4, inv_betta2_4);
            reflow_simd_clamp_nonnegative<span>(variance_4);

            reflow_simd_store<span>(_params + i, param_4);
            reflow_simd_store<span>(_exp_avg + i, momentum_4);
            reflow_simd_store<span>(_exp_avg_sq + i, variance_4);
        });

    *rounded_size = new_rounded_size;
}

#endif

template <typename ds_master_precision_t,
          typename ds_store_precision_t,
          typename ds_grad_precision_t,
          typename ds_state_precision_t,
          int store_mode>
void Reflow_Adam_Optimizer::Step_Pass_HalfGrad(ds_master_precision_t* _params,
                                               ds_grad_precision_t* grads_half,
                                               ds_state_precision_t* _exp_avg,
                                               ds_state_precision_t* _exp_avg_sq,
                                               size_t _param_size,
                                               ds_store_precision_t* half_params,
                                               float combined_scale,
                                               bool serial)
{
    constexpr bool store_half = store_mode != kReflowStoreState;
    constexpr bool store_state = store_mode != kReflowStoreHalf;
    size_t rounded_size = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    using M = ds_master_precision_t;
    using G = ds_grad_precision_t;
    using S = ds_state_precision_t;
    using H = ds_store_precision_t;
    // Narrow the SIMD span before handling the remaining scalar tail. A null output stays null.
    auto tail_output = [&](size_t offset) -> H* {
        return half_params ? half_params + offset : nullptr;
    };
    Step_AVX_HalfGrad<8, M, G, S, H, store_mode>(&rounded_size,
                                                 _params,
                                                 grads_half,
                                                 _exp_avg,
                                                 _exp_avg_sq,
                                                 _param_size,
                                                 half_params,
                                                 combined_scale,
                                                 serial);
    if (_param_size > rounded_size) {
        size_t tail_rounded_size = 0;
        Step_AVX_HalfGrad<4, M, G, S, H, store_mode>(&tail_rounded_size,
                                                     _params + rounded_size,
                                                     grads_half + rounded_size,
                                                     _exp_avg + rounded_size,
                                                     _exp_avg_sq + rounded_size,
                                                     _param_size - rounded_size,
                                                     tail_output(rounded_size),
                                                     combined_scale,
                                                     serial);
        rounded_size += tail_rounded_size;
    }
    if (_param_size > rounded_size) {
        size_t tail_rounded_size = 0;
        Step_AVX_HalfGrad<1, M, G, S, H, store_mode>(&tail_rounded_size,
                                                     _params + rounded_size,
                                                     grads_half + rounded_size,
                                                     _exp_avg + rounded_size,
                                                     _exp_avg_sq + rounded_size,
                                                     _param_size - rounded_size,
                                                     tail_output(rounded_size),
                                                     combined_scale,
                                                     serial);
        rounded_size += tail_rounded_size;
    }
#endif
    if (_param_size > rounded_size) {
        float betta1_minus1 = 1 - _betta1;
        float betta2_minus1 = 1 - _betta2;

        float step_size = -1 * _alpha / _bias_correction1;
        float w_decay = -1 * _alpha * _weight_decay;
        float unscale_factor = 1.0f / combined_scale;

        for (size_t t = rounded_size; t < _param_size; t += TILE) {
            size_t copy_size = TILE;
            if ((t + TILE) > _param_size) copy_size = _param_size - t;
            size_t offset = copy_size + t;
            // On SIMD builds the tail is shorter than one SIMD block and this stays serial; without
            // SIMD it is the whole slice and takes the team unless the caller is a single writer.
            reflow_ready_loop(offset - t, 1, serial, false, [&](size_t index) {
                const size_t k = t + index;
                float grad = static_cast<float>(grads_half[k]) * unscale_factor;
                float param = static_cast<float>(_params[k]);
                float momentum = static_cast<float>(_exp_avg[k]);
                float variance = static_cast<float>(_exp_avg_sq[k]);

                if (_weight_decay > 0 && !_adamw_mode) { grad = param * _weight_decay + grad; }
                momentum = momentum * _betta1;
                momentum = grad * betta1_minus1 + momentum;

                variance = variance * _betta2;
                grad = grad * grad;
                variance = grad * betta2_minus1 + variance;

                grad = sqrt(variance);
                grad = grad * _bias_correction2 + _eps;
                grad = momentum / grad;
                if (_weight_decay > 0 && _adamw_mode) { param += w_decay * param; }
                param = grad * step_size + param;

                if constexpr (store_half) { half_params[k] = ds_store_precision_t(param); }
                if constexpr (store_state) {
                    _params[k] = static_cast<ds_master_precision_t>(param);
                    _exp_avg[k] = static_cast<ds_state_precision_t>(momentum);
                    _exp_avg_sq[k] = static_cast<ds_state_precision_t>(variance);
                }
            });
        }
    }
}

int reflow_create_adam_optimizer(int optimizer_id,
                                 float alpha = 1e-3,
                                 float betta1 = 0.9,
                                 float betta2 = 0.999,
                                 float eps = 1e-8,
                                 float weight_decay = 0,
                                 bool adamw_mode = true,
                                 bool should_log = false,
                                 int num_threads = -1);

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
                                        float combined_scale = 1.0f,
                                        bool skip_increment_step = false,
                                        bool maximize = false,
                                        ReflowReadyWork* work = nullptr,
                                        size_t destination_offset = 0,
                                        std::shared_ptr<ReflowReadyEvent> ready_event = nullptr);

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
                                       ReflowReadyWork* work = nullptr,
                                       size_t destination_offset = 0,
                                       std::shared_ptr<ReflowReadyEvent> ready_event = nullptr);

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
                                    ReflowReadyWork* work = nullptr,
                                    size_t destination_offset = 0,
                                    std::shared_ptr<ReflowReadyEvent> ready_event = nullptr);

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
                                     bool maximize);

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
                                       float combined_scale = 1.0f,
                                       bool skip_increment_step = false,
                                       bool maximize = false);

int reflow_destroy_adam_optimizer(int optimizer_id);

/* BF16/FP16 gradient accumulation using AVX (CPU-side gradient accumulation):
 * dst[i] += src[i]. Returns 0 on success.
 */
int reflow_ds_bf16_accumulate(torch::Tensor& dst, torch::Tensor& src);
