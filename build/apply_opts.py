"""
Modular, bit-exact (bench=2497913) WASM kernel optimizations for Stockfish 19.
Each optimization can be toggled independently for strict A/B ablation testing.
"""
from pathlib import Path


def apply_acc_opt(src_dir: Path, mode: str):
    """
    Optimize apply_combined, apply_threat_features, refresh_cache & hybrid in nnue_accumulator.cpp (#1 hotspot, ~33%+5.6% CPU).
    Modes:
      - acc_hoist: RESTRICT pointers, hoist PSQ pointers & branches, precompute threat row pointers
      - acc_v128load: acc_hoist + 128-bit v128.load + extend_low/extend_high
      - acc_unroll2: acc_hoist + 2x unrolled threat feature loop for MLP
      - acc_v128_unroll2: acc_v128load + 2x unrolled threat feature loop
      - acc_all_unroll2: acc_unroll2 + also optimizes apply_threat_features used in refresh_cache & hybrid
      - acc_all_unroll4: acc_all_unroll2 with 4x threat loop unrolling
    """
    p = src_dir / "nnue" / "nnue_accumulator.cpp"
    txt = p.read_text()

    use_v128 = mode in ("acc_v128load", "acc_v128_unroll2")
    use_unroll2 = mode in ("acc_unroll2", "acc_v128_unroll2", "acc_all_unroll2")
    use_unroll4 = mode == "acc_all_unroll4"
    opt_refresh = mode in ("acc_all_unroll2", "acc_all_unroll4")

    # Add wasm_simd128.h include
    inc_old = '#include "simd.h"'
    inc_new = '#include "simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif'
    if "#include <wasm_simd128.h>" not in txt:
        assert inc_old in txt
        txt = txt.replace(inc_old, inc_new, 1)

    old_fn = """void apply_combined(Color                              perspective,
                    const FeatureTransformer&          featureTransformer,
                    const AccumulatorState&            from,
                    AccumulatorState&                  to,
                    const PSQFeatureSet::IndexList&    psqAdded,
                    const PSQFeatureSet::IndexList&    psqRemoved,
                    const ThreatFeatureSet::IndexList& thrAdded,
                    const ThreatFeatureSet::IndexList& thrRemoved) {

    const auto& fromAcc = from.accumulation[perspective];
    auto&       toAcc   = to.accumulation[perspective];

    const auto& fromPsqtAcc = from.psqtAccumulation[perspective];
    auto&       toPsqtAcc   = to.psqtAccumulation[perspective];

    Tile     acc;
    PsqtTile psqt;

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, fromAcc.data());

        acc = apply_psq_features<-1, true>(j, acc, psqRemoved, featureTransformer);
        acc = apply_psq_features<+1, true>(j, acc, psqAdded, featureTransformer);

        acc = apply_threat_features<-1>(j, acc, thrRemoved, featureTransformer);
        acc = apply_threat_features<+1>(j, acc, thrAdded, featureTransformer);

        store_tile(j, toAcc.data(), acc);
    }"""

    if use_v128:
        thr_apply_body = """
template<int sign>
sf_always_inline void apply_thr_row_wasm(Tile& acc, const i8* RESTRICT row) {
    for (IndexType k = 0; k < Tiling::NumRegs; k += 2) {
        v128_t w = wasm_v128_load(row + k * 8);
        v128_t lo = wasm_i16x8_extend_low_i8x16(w);
        v128_t hi = wasm_i16x8_extend_high_i8x16(w);
        if constexpr (sign == +1) {
            acc[k]     = wasm_i16x8_add(acc[k], lo);
            acc[k + 1] = wasm_i16x8_add(acc[k + 1], hi);
        } else {
            acc[k]     = wasm_i16x8_sub(acc[k], lo);
            acc[k + 1] = wasm_i16x8_sub(acc[k + 1], hi);
        }
    }
}
"""
    else:
        thr_apply_body = """
template<int sign>
sf_always_inline void apply_thr_row_wasm(Tile& acc, const i8* RESTRICT row) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t w = wasm_i16x8_load8x8(row + k * 8);
        if constexpr (sign == +1)
            acc[k] = wasm_i16x8_add(acc[k], w);
        else
            acc[k] = wasm_i16x8_sub(acc[k], w);
    }
}
"""

    if use_unroll4:
        thr_loop_rem = """        {
            int i = 0;
            for (; i + 3 < nThrRem; i += 4) {
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i] + j);
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i + 1] + j);
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i + 2] + j);
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i + 3] + j);
            }
            for (; i < nThrRem; ++i)
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i] + j);
        }"""
        thr_loop_add = """        {
            int i = 0;
            for (; i + 3 < nThrAdd; i += 4) {
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i] + j);
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i + 1] + j);
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i + 2] + j);
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i + 3] + j);
            }
            for (; i < nThrAdd; ++i)
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i] + j);
        }"""
    elif use_unroll2:
        thr_loop_rem = """        {
            int i = 0;
            for (; i + 1 < nThrRem; i += 2) {
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i] + j);
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i + 1] + j);
            }
            if (i < nThrRem)
                apply_thr_row_wasm<-1>(acc, thrRemPtrs[i] + j);
        }"""
        thr_loop_add = """        {
            int i = 0;
            for (; i + 1 < nThrAdd; i += 2) {
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i] + j);
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i + 1] + j);
            }
            if (i < nThrAdd)
                apply_thr_row_wasm<+1>(acc, thrAddPtrs[i] + j);
        }"""
    else:
        thr_loop_rem = """        for (int i = 0; i < nThrRem; ++i)
            apply_thr_row_wasm<-1>(acc, thrRemPtrs[i] + j);"""
        thr_loop_add = """        for (int i = 0; i < nThrAdd; ++i)
            apply_thr_row_wasm<+1>(acc, thrAddPtrs[i] + j);"""

    new_fn = thr_apply_body + f"""
void apply_combined(Color                              perspective,
                    const FeatureTransformer&          featureTransformer,
                    const AccumulatorState&            from,
                    AccumulatorState&                  to,
                    const PSQFeatureSet::IndexList&    psqAdded,
                    const PSQFeatureSet::IndexList&    psqRemoved,
                    const ThreatFeatureSet::IndexList& thrAdded,
                    const ThreatFeatureSet::IndexList& thrRemoved) {{

    const i16* RESTRICT fromAccPtr = from.accumulation[perspective].data();
    i16* RESTRICT       toAccPtr   = to.accumulation[perspective].data();

    const auto& fromPsqtAcc = from.psqtAccumulation[perspective];
    auto&       toPsqtAcc   = to.psqtAccumulation[perspective];

    const i16* RESTRICT psqWeights = featureTransformer.weights.data();
    const i16* RESTRICT psqRem0    = psqWeights + psqRemoved[0] * Dimensions;
    const bool          hasPsqRem1 = psqRemoved.size() > 1;
    const i16* RESTRICT psqRem1    = hasPsqRem1 ? (psqWeights + psqRemoved[1] * Dimensions) : nullptr;
    const i16* RESTRICT psqAdd0    = psqWeights + psqAdded[0] * Dimensions;
    const bool          hasPsqAdd1 = psqAdded.size() > 1;
    const i16* RESTRICT psqAdd1    = hasPsqAdd1 ? (psqWeights + psqAdded[1] * Dimensions) : nullptr;

    const i8* RESTRICT thrBase = featureTransformer.threatAndPpWeights.data();
    const int nThrRem = thrRemoved.ssize();
    const int nThrAdd = thrAdded.ssize();
    const i8* thrRemPtrs[256];
    const i8* thrAddPtrs[256];
    for (int i = 0; i < nThrRem; ++i)
        thrRemPtrs[i] = thrBase + usize(thrRemoved[i]) * Dimensions;
    for (int i = 0; i < nThrAdd; ++i)
        thrAddPtrs[i] = thrBase + usize(thrAdded[i]) * Dimensions;

    Tile     acc;
    PsqtTile psqt;

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {{
        const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
        const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
        const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);

        if (hasPsqRem1) {{
            const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
        }}
        if (hasPsqAdd1) {{
            const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_add(acc[k], a1[k]);
        }}

{thr_loop_rem}
{thr_loop_add}

        vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            dst[k] = acc[k];
    }}"""

    assert old_fn in txt, "apply_combined anchor missing"
    txt = txt.replace(old_fn, new_fn, 1)

    if opt_refresh:
        # Also optimize apply_threat_features (used by update_accumulator_refresh_cache & update_accumulator_hybrid)
        old_atf = """    #else
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            if constexpr (sign == +1)
                acc[k] = vec_add_16(acc[k], vec_convert_8_16(column[k]));
            else
                acc[k] = vec_sub_16(acc[k], vec_convert_8_16(column[k]));
    #endif
    }"""
        new_atf = """    #elif defined(__wasm_simd128__)
        const i8* RESTRICT row = reinterpret_cast<const i8*>(column);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            if constexpr (sign == +1)
                acc[k] = wasm_i16x8_add(acc[k], wasm_i16x8_load8x8(row + k * 8));
            else
                acc[k] = wasm_i16x8_sub(acc[k], wasm_i16x8_load8x8(row + k * 8));
    #else
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            if constexpr (sign == +1)
                acc[k] = vec_add_16(acc[k], vec_convert_8_16(column[k]));
            else
                acc[k] = vec_sub_16(acc[k], vec_convert_8_16(column[k]));
    #endif
    }"""
        if old_atf in txt:
            txt = txt.replace(old_atf, new_atf, 1)

        # Optimize refresh_cache outer loop by precomputing active threat pointers
        old_ref_loop = """    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, entry.accumulation.data());

        acc = apply_psq_features<-1>(j, acc, removed, featureTransformer);
        acc = apply_psq_features<+1>(j, acc, added, featureTransformer);

        store_tile(j, &entry.accumulation[0], acc);

        acc = apply_threat_features<+1>(j, acc, active, featureTransformer);

        store_tile(j, accumulator.accumulation[perspective].data(), acc);
    }"""
        new_ref_loop = """    const i8* RESTRICT thrBase = featureTransformer.threatAndPpWeights.data();
    const int nAct = active.ssize();
    const i8* actPtrs[256];
    for (int i = 0; i < nAct; ++i)
        actPtrs[i] = thrBase + usize(active[i]) * Dimensions;

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, entry.accumulation.data());

        acc = apply_psq_features<-1>(j, acc, removed, featureTransformer);
        acc = apply_psq_features<+1>(j, acc, added, featureTransformer);

        store_tile(j, &entry.accumulation[0], acc);

        {
            int i = 0;
            for (; i + 1 < nAct; i += 2) {
                apply_thr_row_wasm<+1>(acc, actPtrs[i] + j);
                apply_thr_row_wasm<+1>(acc, actPtrs[i + 1] + j);
            }
            if (i < nAct)
                apply_thr_row_wasm<+1>(acc, actPtrs[i] + j);
        }

        store_tile(j, accumulator.accumulation[perspective].data(), acc);
    }"""
        assert old_ref_loop in txt, "refresh_cache loop anchor missing"
        txt = txt.replace(old_ref_loop, new_ref_loop, 1)

    p.write_text(txt)


def apply_nnue_layers_opt(src_dir: Path, opts: set[str]):
    """
    Optimize NNUE layers:
      - sparse_unroll: 2x unrolled while(bits) in AffineTransformSparseInput + 4-way split in fc_2
      - fused_relu: native WASM propagate_pair fusing SqrClippedReLU + ClippedReLU (eliminates _mm_mulhi_epi16 + halves loads)
      - simd128_fast_dpbusd: 5-instruction extmul_low/high + extadd_pairwise for non-relaxed SIMD128 fallback
      - nnz_bitmask: native wasm_i32x4_ne + wasm_i32x4_bitmask in nnz_helper.h
    """
    if "sparse_unroll" in opts:
        # 1. AffineTransformSparseInput: 2x unrolled while(bits) with same 8 accumulators (zero spilling, 2x less loop/pop_lsb overhead + MLP)
        p = src_dir / "nnue" / "layers" / "affine_transform_sparse_input.h"
        txt = p.read_text()
        old_loop = """            while (bits)
            {
                isize       i          = pop_lsb(bits);
                const auto* input_addr = base_addr + i * sizeof(i32);
                auto        col =
                  reinterpret_cast<const invec_t*>(&weights_base[i * OutputDimensions * ChunkSize]);

            #ifdef FIX_GCC15_MISOPTIMIZATION
                asm("" : "+r"(col), "+r"(input_addr));
                #undef FIX_GCC15_MISOPTIMIZATION
            #endif

                const invec_t in = vec_load_32(input_addr);
                for (IndexType l = 0; l < NumAccums; ++l)
                    vec_add_dpbusd_32(acc[l], in, col[l]);
            }"""
        new_loop = """            while (bits)
            {
                isize i0 = pop_lsb(bits);
                const invec_t in0 = vec_load_32(base_addr + i0 * sizeof(i32));
                const auto col0 =
                  reinterpret_cast<const invec_t*>(&weights_base[i0 * OutputDimensions * ChunkSize]);

                if (bits)
                {
                    isize i1 = pop_lsb(bits);
                    const invec_t in1 = vec_load_32(base_addr + i1 * sizeof(i32));
                    const auto col1 =
                      reinterpret_cast<const invec_t*>(&weights_base[i1 * OutputDimensions * ChunkSize]);

                    for (IndexType l = 0; l < NumAccums; ++l)
                    {
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                        vec_add_dpbusd_32(acc[l], in1, col1[l]);
                    }
                }
                else
                {
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    break;
                }
            }"""
        assert old_loop in txt, "sparse_unroll anchor missing"
        p.write_text(txt.replace(old_loop, new_loop, 1))

        # 2. AffineTransform: 4-way accumulator split for fc_2 (OutputDimensions == 1) + 2x unroll for fc_1
        p2 = src_dir / "nnue" / "layers" / "affine_transform.h"
        txt2 = p2.read_text()
        old_fc2 = """            constexpr IndexType NumChunks = PaddedInputDimensions / InputSimdWidth;
            vec_t               sum0      = vec_setzero();
            const auto          row0      = reinterpret_cast<const vec_t*>(&weights[0]);

            for (int j = 0; j < int(NumChunks); ++j)
            {
                const vec_t in = inputVector[j];
                vec_add_dpbusd_32(sum0, in, row0[j]);
            }
            output[0] = vec_hadd(sum0, biases[0]);"""
        new_fc2 = """            constexpr IndexType NumChunks = PaddedInputDimensions / InputSimdWidth;
            const auto          row0      = reinterpret_cast<const vec_t*>(&weights[0]);
            if constexpr (NumChunks >= 4 && NumChunks % 4 == 0)
            {
                vec_t s0 = vec_setzero(), s1 = vec_setzero(), s2 = vec_setzero(), s3 = vec_setzero();
                for (int j = 0; j < int(NumChunks); j += 4)
                {
                    vec_add_dpbusd_32(s0, inputVector[j + 0], row0[j + 0]);
                    vec_add_dpbusd_32(s1, inputVector[j + 1], row0[j + 1]);
                    vec_add_dpbusd_32(s2, inputVector[j + 2], row0[j + 2]);
                    vec_add_dpbusd_32(s3, inputVector[j + 3], row0[j + 3]);
                }
                vec_t sum0 = _mm_add_epi32(_mm_add_epi32(s0, s1), _mm_add_epi32(s2, s3));
                output[0] = vec_hadd(sum0, biases[0]);
            }
            else
            {
                vec_t sum0 = vec_setzero();
                for (int j = 0; j < int(NumChunks); ++j)
                    vec_add_dpbusd_32(sum0, inputVector[j], row0[j]);
                output[0] = vec_hadd(sum0, biases[0]);
            }"""
        assert old_fc2 in txt2, "fc2 anchor missing"
        p2.write_text(txt2.replace(old_fc2, new_fc2, 1))

    if "fused_relu" in opts:
        # Native WASM SIMD128 fused SqrClippedReLU + ClippedReLU without weight permutation!
        # Also replaces slow _mm_mulhi_epi16 with exact 32-bit extmul_low/high + narrow.
        p = src_dir / "nnue" / "layers" / "sqr_clipped_relu.h"
        txt = p.read_text()
        old_inc = '#include "../simd.h"'
        new_inc = '#include "../simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif'
        if "#include <wasm_simd128.h>" not in txt:
            txt = txt.replace(old_inc, new_inc, 1)

        old_marker = "#if !defined(USE_PAIR_ACTIVATIONS)\n    // Forward propagation"
        wasm_pair_method = """#if defined(__wasm_simd128__)
    void propagate_pair_wasm(const InputType* RESTRICT input,
                             OutputType* RESTRICT      squared,
                             OutputType* RESTRICT      clipped) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8);
        static_assert(InputDimensions % 16 == 0);
        constexpr IndexType NumChunks = InputDimensions / 16;
        constexpr int SqrShift = 2 * WeightScaleBitsLocal + 7; // 19 for L2, 21 for L1
        const v128_t zero = wasm_i16x8_splat(0);
        const auto* in = reinterpret_cast<const v128_t*>(input);
        auto* sqrOut = reinterpret_cast<v128_t*>(squared);
        auto* clipOut = reinterpret_cast<v128_t*>(clipped);

        for (IndexType i = 0; i < NumChunks; ++i) {
            const v128_t in0 = wasm_v128_load(&in[i * 4 + 0]);
            const v128_t in1 = wasm_v128_load(&in[i * 4 + 1]);
            const v128_t in2 = wasm_v128_load(&in[i * 4 + 2]);
            const v128_t in3 = wasm_v128_load(&in[i * 4 + 3]);

            const v128_t w0 = wasm_i16x8_narrow_i32x4(in0, in1);
            const v128_t w1 = wasm_i16x8_narrow_i32x4(in2, in3);

            // ClippedReLU: clamp [0, 127] after >> WeightScaleBitsLocal
            const v128_t c0 = wasm_u16x8_shr(wasm_i16x8_max(w0, zero), WeightScaleBitsLocal);
            const v128_t c1 = wasm_u16x8_shr(wasm_i16x8_max(w1, zero), WeightScaleBitsLocal);
            wasm_v128_store(&clipOut[i], wasm_i8x16_narrow_i16x8(c0, c1));

            // SqrClippedReLU: bit-exact (w*w) >> SqrShift clamped to [0, 127]
            const v128_t sq0lo = wasm_u32x4_shr(wasm_i32x4_extmul_low_i16x8(w0, w0), SqrShift);
            const v128_t sq0hi = wasm_u32x4_shr(wasm_i32x4_extmul_high_i16x8(w0, w0), SqrShift);
            const v128_t sq1lo = wasm_u32x4_shr(wasm_i32x4_extmul_low_i16x8(w1, w1), SqrShift);
            const v128_t sq1hi = wasm_u32x4_shr(wasm_i32x4_extmul_high_i16x8(w1, w1), SqrShift);
            const v128_t sq0 = wasm_i16x8_narrow_i32x4(sq0lo, sq0hi);
            const v128_t sq1 = wasm_i16x8_narrow_i32x4(sq1lo, sq1hi);
            wasm_v128_store(&sqrOut[i], wasm_i8x16_narrow_i16x8(sq0, sq1));
        }
    }
#endif

"""
        assert old_marker in txt, "sqr_clipped_relu marker missing"
        p.write_text(txt.replace(old_marker, wasm_pair_method + old_marker, 1))

        # Wire propagate_pair_wasm in nnue_architecture.h
        pa = src_dir / "nnue" / "nnue_architecture.h"
        ta = pa.read_text()
        old_p1 = """#if defined(USE_PAIR_ACTIVATIONS)
        ac_sqr_0.propagate_pair(buffer.fc_0_out, buffer.concat_buffer,
                                buffer.concat_buffer + FC_0_OUTPUTS);
#else
        ac_sqr_0.propagate(buffer.fc_0_out, buffer.concat_buffer);
        ac_0.propagate(buffer.fc_0_out, buffer.concat_buffer + FC_0_OUTPUTS);
#endif

        fc_1.propagate(buffer.concat_buffer, buffer.fc_1_out);
#if defined(USE_PAIR_ACTIVATIONS)
        ac_sqr_1.propagate_pair(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2,
                                buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#else
        ac_sqr_1.propagate(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2);
        ac_1.propagate(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#endif"""
        new_p1 = """#if defined(USE_PAIR_ACTIVATIONS)
        ac_sqr_0.propagate_pair(buffer.fc_0_out, buffer.concat_buffer,
                                buffer.concat_buffer + FC_0_OUTPUTS);
#elif defined(__wasm_simd128__)
        ac_sqr_0.propagate_pair_wasm(buffer.fc_0_out, buffer.concat_buffer,
                                     buffer.concat_buffer + FC_0_OUTPUTS);
#else
        ac_sqr_0.propagate(buffer.fc_0_out, buffer.concat_buffer);
        ac_0.propagate(buffer.fc_0_out, buffer.concat_buffer + FC_0_OUTPUTS);
#endif

        fc_1.propagate(buffer.concat_buffer, buffer.fc_1_out);
#if defined(USE_PAIR_ACTIVATIONS)
        ac_sqr_1.propagate_pair(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2,
                                buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#elif defined(__wasm_simd128__)
        ac_sqr_1.propagate_pair_wasm(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2,
                                     buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#else
        ac_sqr_1.propagate(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2);
        ac_1.propagate(buffer.fc_1_out, buffer.concat_buffer + FC_0_OUTPUTS * 2 + FC_1_OUTPUTS);
#endif"""
        assert old_p1 in ta, "nnue_architecture propagate_pair anchor missing"
        pa.write_text(ta.replace(old_p1, new_p1, 1))

    if "simd128_fast_dpbusd" in opts:
        # Fast 5-instruction standard SIMD128 dpbusd (no saturation needed since inputs in [0, 127])
        # Uses pre-permuted weights (even/odd byte pairs separated into low/high halves of 16B vector)
        # Only applies when !__wasm_relaxed_simd__
        ps = src_dir / "nnue" / "simd.h"
        ts = ps.read_text()
        old_dp = """[[maybe_unused]] static void m128_add_dpbusd_epi32(__m128i& acc, __m128i a, __m128i b) {
    #if defined(__wasm_relaxed_simd__)
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b, a, acc);
    #else
    __m128i product0 = _mm_maddubs_epi16(a, b);
    product0         = _mm_madd_epi16(product0, _mm_set1_epi16(1));
    acc              = _mm_add_epi32(acc, product0);
    #endif
}"""
        new_dp = """[[maybe_unused]] static void m128_add_dpbusd_epi32(__m128i& acc, __m128i a, __m128i b) {
    #if defined(__wasm_relaxed_simd__)
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b, a, acc);
    #elif defined(__wasm_simd128__)
    // Inputs a are in [0, 127] (valid signed i8), weights b are signed i8.
    // Split low 8 bytes and high 8 bytes: extmul produces 8 i16 products per half (no overflow).
    // Pairwise extadd reduces adjacent pairs to i32x4, then horizontal pair add via shuffle.
    // Even simpler: extmul_low/high gives [p0..p7] and [p8..p15], extadd_pairwise gives
    // [p0+p1, p2+p3, p4+p5, p6+p7] and [p8+p9, p10+p11, p12+p13, p14+p15].
    v128_t lo = wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extmul_low_i8x16(a, b));
    v128_t hi = wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extmul_high_i8x16(a, b));
    v128_t evens = wasm_i32x4_shuffle(lo, hi, 0, 2, 4, 6);
    v128_t odds  = wasm_i32x4_shuffle(lo, hi, 1, 3, 5, 7);
    acc = wasm_i32x4_add(acc, wasm_i32x4_add(evens, odds));
    #else
    __m128i product0 = _mm_maddubs_epi16(a, b);
    product0         = _mm_madd_epi16(product0, _mm_set1_epi16(1));
    acc              = _mm_add_epi32(acc, product0);
    #endif
}"""
        assert old_dp in ts, "simd.h dpbusd anchor missing"
        # Also include wasm_simd128.h in simd.h
        if "#include <wasm_simd128.h>" not in ts:
            ts = ts.replace("#include <smmintrin.h>", "#include <smmintrin.h>\n    #ifdef __wasm_simd128__\n    #include <wasm_simd128.h>\n    #endif", 1)
        ps.write_text(ts.replace(old_dp, new_dp, 1))

    if "nnz_bitmask" in opts:
        pn = src_dir / "nnue" / "nnz_helper.h"
        tn = pn.read_text()
        old_nnz = """        #elif defined(__wasm__)
            __m128i packed = _mm_packus_epi32(neurons1, neurons2);
            packed         = _mm_packs_epi16(packed, packed);
            *out++         = ~_mm_movemask_epi8(_mm_cmpeq_epi8(packed, _mm_setzero_si128()));"""
        new_nnz = """        #elif defined(__wasm__)
            const v128_t z = wasm_i32x4_splat(0);
            int m1 = wasm_i32x4_bitmask(wasm_i32x4_ne(neurons1, z));
            int m2 = wasm_i32x4_bitmask(wasm_i32x4_ne(neurons2, z));
            *out++ = u8(m1 | (m2 << 4));"""
        assert old_nnz in tn, "nnz_helper anchor missing"
        pn.write_text(tn.replace(old_nnz, new_nnz, 1))


def apply_tt_pow2_opt(src_dir: Path):
    """
    Fast power-of-2 TT indexing: for power-of-2 clusterCount (all standard Hash MB sizes: 16, 32, 64, 128, 256, 512...),
    mul_hi64(key, 2^k) is mathematically bit-identical to (key >> (64 - k)).
    """
    ph = src_dir / "tt.h"
    th = ph.read_text()
    old_h = "    usize    clusterCount;"
    new_h = "    usize    clusterCount;\n    u32      clusterShift = 0;\n    bool     isPow2 = false;"
    assert old_h in th
    ph.write_text(th.replace(old_h, new_h, 1))

    pc = src_dir / "tt.cpp"
    tc = pc.read_text()
    old_resize = "    clusterCount  = mbSize * 1024 * 1024 / sizeof(Cluster);"
    new_resize = """    clusterCount  = mbSize * 1024 * 1024 / sizeof(Cluster);
    isPow2        = clusterCount > 0 && (clusterCount & (clusterCount - 1)) == 0;
    clusterShift  = isPow2 ? (64u - u32(__builtin_ctzll(u64(clusterCount)))) : 0u;"""
    assert old_resize in tc
    tc = tc.replace(old_resize, new_resize, 1)

    old_fe = """TTEntry* TranspositionTable::first_entry(const Key key) const {
    return &table[mul_hi64(key, clusterCount)].entry[0];
}"""
    new_fe = """TTEntry* TranspositionTable::first_entry(const Key key) const {
    const usize idx = __builtin_expect(isPow2, 1)
                        ? usize(key >> clusterShift)
                        : mul_hi64(key, clusterCount);
    return &table[idx].entry[0];
}"""
    assert old_fe in tc
    pc.write_text(tc.replace(old_fe, new_fe, 1))


def apply_simd_hyperbola_opt(src_dir: Path):
    """
    SIMD128 Hyperbola Quintessence slider attacks for WASM (inspired by Stockfish PR #7343):
    Eliminates 841 KB of Magic lookup tables (freeing L2 cache for TT + NNUE) and ~20ms init_magics startup!
    Uses i8x16.shuffle to byte-swap two 64-bit lanes simultaneously:
      - Bishop: [diagonal, antidiagonal] in a single v128
      - Rook: [file, 0] in a v128 + tiny 512-byte RankAttacks lookup table
    """
    ph = src_dir / "attacks.h"
    th = ph.read_text()
    old_guard = """#elif defined(USE_AVX2)
    #include <immintrin.h>
    #define USE_DUAL_HYPERBOLA_QUINT
#endif"""
    new_guard = """#elif defined(USE_AVX2)
    #include <immintrin.h>
    #define USE_DUAL_HYPERBOLA_QUINT
#elif defined(__wasm_simd128__)
    #include <wasm_simd128.h>
    #define USE_WASM_SIMD_HYPERBOLA
#endif"""
    assert old_guard in th
    th = th.replace(old_guard, new_guard, 1)

    wasm_struct = """#elif defined(USE_WASM_SIMD_HYPERBOLA)

struct alignas(64) WasmMagic {
    Bitboard maskDiag, maskAntidiag;
    Bitboard maskFile;
    Bitboard r, rr;
    const u8* RESTRICT rankAttacksLookup;
    int shift;

    static sf_always_inline v128_t bswap64x2(v128_t v) {
        return wasm_i8x16_shuffle(v, v, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    }

    sf_always_inline Bitboard bishop_attacks_bb(Bitboard occupied) const {
        const v128_t mask = wasm_v128_load(this);
        const v128_t occ  = wasm_i64x2_splat(occupied);
        const v128_t rs   = wasm_i64x2_splat(r);
        const v128_t rrs  = wasm_i64x2_splat(rr);

        const v128_t o   = wasm_v128_and(mask, occ);
        const v128_t fwd = wasm_i64x2_sub(o, rs);
        const v128_t rev = bswap64x2(wasm_i64x2_sub(bswap64x2(o), rrs));
        const v128_t res = wasm_v128_and(wasm_v128_xor(fwd, rev), mask);

        return wasm_u64x2_extract_lane(res, 0) | wasm_u64x2_extract_lane(res, 1);
    }

    sf_always_inline Bitboard rook_attacks_bb(Bitboard occupied) const {
        const v128_t o   = wasm_i64x2_make(occupied & maskFile, 0);
        const v128_t rs  = wasm_i64x2_make(r, 0);
        const v128_t rrs = wasm_i64x2_make(rr, 0);

        const v128_t fwd  = wasm_i64x2_sub(o, rs);
        const v128_t rev  = bswap64x2(wasm_i64x2_sub(bswap64x2(o), rrs));
        const Bitboard fileAttacks = wasm_u64x2_extract_lane(wasm_v128_xor(fwd, rev), 0) & maskFile;

        const Bitboard rowOccupancy = rankAttacksLookup[(occupied >> (shift + 1)) & 0x3f];
        const Bitboard rankAttacks  = rowOccupancy << shift;
        return fileAttacks | rankAttacks;
    }

    sf_always_inline std::pair<Bitboard, Bitboard> both_attacks_bb(Bitboard occupied) const {
        return {bishop_attacks_bb(occupied), rook_attacks_bb(occupied)};
    }
};

extern const std::array<WasmMagic, SQUARE_NB> WasmMagics;
inline const WasmMagic&                       wasm_magic(Square s) { return WasmMagics[s]; }

#else"""
    th = th.replace("#else\n// Magic holds all magic bitboards relevant data", wasm_struct + "\n// Magic holds all magic bitboards relevant data", 1)

    old_dispatch = """#ifdef USE_DUAL_HYPERBOLA_QUINT
    [[maybe_unused]] const auto [bishop, rook] = dual_magic(s).both_attacks_bb(occupied);

    switch (Pt)
    {
    case BISHOP :
        return bishop;
    case ROOK :
        return rook;
    case QUEEN :
        return bishop | rook;
    default :
        return PseudoAttacks[Pt][s];
    }
#else"""
    new_dispatch = """#ifdef USE_DUAL_HYPERBOLA_QUINT
    [[maybe_unused]] const auto [bishop, rook] = dual_magic(s).both_attacks_bb(occupied);

    switch (Pt)
    {
    case BISHOP :
        return bishop;
    case ROOK :
        return rook;
    case QUEEN :
        return bishop | rook;
    default :
        return PseudoAttacks[Pt][s];
    }
#elif defined(USE_WASM_SIMD_HYPERBOLA)
    switch (Pt)
    {
    case BISHOP :
        return wasm_magic(s).bishop_attacks_bb(occupied);
    case ROOK :
        return wasm_magic(s).rook_attacks_bb(occupied);
    case QUEEN :
        return wasm_magic(s).bishop_attacks_bb(occupied) | wasm_magic(s).rook_attacks_bb(occupied);
    default :
        return PseudoAttacks[Pt][s];
    }
#else"""
    assert old_dispatch in th
    th = th.replace(old_dispatch, new_dispatch, 1)
    ph.write_text(th)

    # attacks.cpp
    pc = src_dir / "attacks.cpp"
    tc = pc.read_text()
    tc = tc.replace("#ifndef USE_DUAL_HYPERBOLA_QUINT", "#if !defined(USE_DUAL_HYPERBOLA_QUINT) && !defined(USE_WASM_SIMD_HYPERBOLA)")
    wasm_cpp = """#elif defined(USE_WASM_SIMD_HYPERBOLA)

alignas(64) constexpr auto RankAttacks = []() {
    std::array<std::array<u8, 64>, FILE_NB> table{};
    for (int file = 0; file < 8; ++file)
        for (int occ6 = 0; occ6 < 64; ++occ6)
            table[file][occ6] = u8(sliding_attack(ROOK, Square(file), occ6 << 1));
    return table;
}();

static constexpr auto make_wasm_magics() {
    std::array<WasmMagic, SQUARE_NB> magics{};
    for (Square s = SQ_A1; s <= SQ_H8; ++s)
    {
        WasmMagic& m        = magics[s];
        m.maskDiag          = line_mask(s, NORTH_EAST, SOUTH_WEST);
        m.maskAntidiag      = line_mask(s, NORTH_WEST, SOUTH_EAST);
        m.maskFile          = line_mask(s, NORTH, SOUTH);
        m.r                 = square_bb(s) * 2;
        m.rr                = square_bb(Square(63 - int(s))) * 2;
        m.rankAttacksLookup = RankAttacks[int(file_of(s))].data();
        m.shift             = 8 * int(rank_of(s));
    }
    return magics;
}

alignas(64) extern constexpr std::array<WasmMagic, SQUARE_NB> WasmMagics = make_wasm_magics();

#else"""
    tc = tc.replace("#else\n\nnamespace {\nvoid init_magics(PieceType pt", wasm_cpp + "\n\nnamespace {\nvoid init_magics(PieceType pt", 1)
    tc = tc.replace("#elif !defined(USE_DUAL_HYPERBOLA_QUINT)", "#elif !defined(USE_DUAL_HYPERBOLA_QUINT) && !defined(USE_WASM_SIMD_HYPERBOLA)")
    pc.write_text(tc)


def apply_fast_startup_opt(src_dir: Path):
    """
    1) Skip hashing the entire 94MB NNUE network in get_content_hash() on WASM
       since WebAssembly has no cross-process OS shared memory.
    2) Skip identity permute_weights() on WASM (PackusEpi16Order is {0..7}, a 94MB no-op copy!).
    Saves ~150-200ms of startup time with ZERO effect on engine play.
    """
    p = src_dir / "nnue" / "network.cpp"
    txt = p.read_text()
    old = """usize Network::get_content_hash() const {
    if (!initialized)
        return 0;"""
    new = """usize Network::get_content_hash() const {
#ifdef __wasm__
    return initialized ? 1 : 0;
#endif
    if (!initialized)
        return 0;"""
    assert old in txt
    p.write_text(txt.replace(old, new, 1))

    pf = src_dir / "nnue" / "nnue_feature_transformer.h"
    tf = pf.read_text()
    old_perm_full = """    void permute_weights() {
        permute<16>(biases, PackusEpi16Order);
        permute<16>(weights, PackusEpi16Order);

        permute<8>(threatAndPpWeights, PackusEpi16Order);
    }"""
    old_perm_lite = """    void permute_weights() {
        permute<16>(biases, PackusEpi16Order);
        permute<16>(weights, PackusEpi16Order);

    }"""
    if old_perm_full in tf:
        new_perm = """    void permute_weights() {
#if !defined(USE_AVX512) && !defined(USE_AVX2) && !defined(USE_LASX)
        return;
#endif
        permute<16>(biases, PackusEpi16Order);
        permute<16>(weights, PackusEpi16Order);

        permute<8>(threatAndPpWeights, PackusEpi16Order);
    }"""
        pf.write_text(tf.replace(old_perm_full, new_perm, 1))
    elif old_perm_lite in tf:
        new_perm = """    void permute_weights() {
#if !defined(USE_AVX512) && !defined(USE_AVX2) && !defined(USE_LASX)
        return;
#endif
        permute<16>(biases, PackusEpi16Order);
        permute<16>(weights, PackusEpi16Order);
    }"""
        pf.write_text(tf.replace(old_perm_lite, new_perm, 1))
    else:
        raise AssertionError("permute_weights anchor missing")


def apply_ft_restrict_opt(src_dir: Path):
    """Add RESTRICT qualifiers to FeatureTransformer::transform_perspective pointers."""
    p = src_dir / "nnue" / "nnue_feature_transformer.h"
    txt = p.read_text()
    old_full = """        const vec_t* in0 = reinterpret_cast<const vec_t*>(&accumulation[0]);
        const vec_t* in1 = reinterpret_cast<const vec_t*>(&accumulation[HalfDimensions / 2]);
        vec_t*       out = reinterpret_cast<vec_t*>(output + offset);"""
    old_lite = """            const vec_t* in0 = reinterpret_cast<const vec_t*>(&(accumulation[perspectives[p]][0]));
            const vec_t* in1 =
              reinterpret_cast<const vec_t*>(&(accumulation[perspectives[p]][HalfDimensions / 2]));
            vec_t* out = reinterpret_cast<vec_t*>(output + offset);"""
    if old_full in txt:
        new = """        const vec_t* RESTRICT in0 = reinterpret_cast<const vec_t*>(&accumulation[0]);
        const vec_t* RESTRICT in1 = reinterpret_cast<const vec_t*>(&accumulation[HalfDimensions / 2]);
        vec_t* RESTRICT       out = reinterpret_cast<vec_t*>(output + offset);"""
        p.write_text(txt.replace(old_full, new, 1))
    elif old_lite in txt:
        new = """            const vec_t* RESTRICT in0 = reinterpret_cast<const vec_t*>(&(accumulation[perspectives[p]][0]));
            const vec_t* RESTRICT in1 =
              reinterpret_cast<const vec_t*>(&(accumulation[perspectives[p]][HalfDimensions / 2]));
            vec_t* RESTRICT out = reinterpret_cast<vec_t*>(output + offset);"""
        p.write_text(txt.replace(old_lite, new, 1))
    else:
        raise AssertionError("ft_restrict anchor missing")


def apply_ft_transform_opt(src_dir: Path, mode: str):
    """
    Optimize FeatureTransformer::transform_perspective on WASM SIMD128:
      - ft_opt_a: replace 2-input shuffle + i8x16.shr_u(1) with i16x8.shr_u(9) x2 + narrow_u
      - ft_opt_b: direct i16x8 clamp [0,255] + i16x8.mul + u16x8.shr(9) + narrow_u (zero extmul/shuffle)
    """
    p = src_dir / "nnue" / "nnue_feature_transformer.h"
    txt = p.read_text()
    old_full = """    #elif defined(__wasm__)
                // _mm_mulhi_epi16 is lowered to 32-bit multiplies, so we take
                // a similar approach as the NEON path.
                vec_t mul0 = vec_packus_16(acc0a, acc0b);
                vec_t mul1 = vec_packus_16(acc1a, acc1b);

                vec_t low = wasm_u16x8_extmul_low_u8x16(mul0, mul1);
                vec_t hi  = wasm_u16x8_extmul_high_u8x16(mul0, mul1);

                // equivalent to vuzp2_u8
                vec_t merged = wasm_i8x16_shuffle(low, hi, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21,
                                                  23, 25, 27, 29, 31);
                vec_t result = wasm_u8x16_shr(merged, 1);"""
    old_lite = """    #elif defined(__wasm__)
                    // _mm_mulhi_epi16 is lowered to 32-bit multiplies, so we take
                    // a similar approach as the NEON path.
                    vec_t mul0 = vec_packus_16(acc0a, acc0b);
                    vec_t mul1 = vec_packus_16(acc1a, acc1b);

                    vec_t low = wasm_u16x8_extmul_low_u8x16(mul0, mul1);
                    vec_t hi  = wasm_u16x8_extmul_high_u8x16(mul0, mul1);

                    // equivalent to vuzp2_u8
                    vec_t merged = wasm_i8x16_shuffle(low, hi, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                                      21, 23, 25, 27, 29, 31);
                    vec_t result = wasm_u8x16_shr(merged, 1);"""
    old = old_full if old_full in txt else old_lite
    assert old in txt, "ft_transform anchor missing"
    if mode == "ft_opt_a":
        new = """    #elif defined(__wasm__)
                vec_t mul0 = vec_packus_16(acc0a, acc0b);
                vec_t mul1 = vec_packus_16(acc1a, acc1b);

                vec_t low = wasm_u16x8_shr(wasm_u16x8_extmul_low_u8x16(mul0, mul1), 9);
                vec_t hi  = wasm_u16x8_shr(wasm_u16x8_extmul_high_u8x16(mul0, mul1), 9);
                vec_t result = wasm_u8x16_narrow_i16x8(low, hi);"""
    else:
        new = """    #elif defined(__wasm__)
                vec_t c0a = wasm_i16x8_min(wasm_i16x8_max(acc0a, Zero), FtMax);
                vec_t c1a = wasm_i16x8_min(wasm_i16x8_max(acc1a, Zero), FtMax);
                vec_t c0b = wasm_i16x8_min(wasm_i16x8_max(acc0b, Zero), FtMax);
                vec_t c1b = wasm_i16x8_min(wasm_i16x8_max(acc1b, Zero), FtMax);
                vec_t pa  = wasm_u16x8_shr(wasm_i16x8_mul(c0a, c1a), 9);
                vec_t pb  = wasm_u16x8_shr(wasm_i16x8_mul(c0b, c1b), 9);
                vec_t result = wasm_u8x16_narrow_i16x8(pa, pb);"""
    p.write_text(txt.replace(old, new, 1))


def apply_nnue_pipeline_opt(src_dir: Path):
    """
    Improve instruction-level parallelism in NNUE forward pass (both Relaxed SIMD & SIMD128):
      1) fc_0 (AffineTransformSparseInput): separate col0[0..7] and col1[0..7] loops so
         5-cycle vpdpbusd never stalls on back-to-back writes to the same acc[l].
      2) fc_1 (AffineTransform, OutDims > 1): 2x unroll with separated col0/col1 loops.
      3) nnz_helper: use wasm_i32x4_eq + scalar bit-invert instead of wasm_i32x4_ne (saves 2 SIMD pxor/iter).
    """
    # 1) fc_0 separated loops
    p = src_dir / "nnue" / "layers" / "affine_transform_sparse_input.h"
    txt = p.read_text()
    old_fc0 = """                    for (IndexType l = 0; l < NumAccums; ++l)
                    {
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                        vec_add_dpbusd_32(acc[l], in1, col1[l]);
                    }"""
    new_fc0 = """                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in1, col1[l]);"""
    if old_fc0 in txt:
        p.write_text(txt.replace(old_fc0, new_fc0, 1))

    # 2) fc_1 2x unroll with separated loops
    p2 = src_dir / "nnue" / "layers" / "affine_transform.h"
    txt2 = p2.read_text()
    old_fc1 = """            for (; i < NumChunks; ++i)
            {
                const vec_t in0 = vec_load_32(input + i * sizeof(i32));
                const auto  col0 =
                  reinterpret_cast<const vec_t*>(&weights[i * OutputDimensions * 4]);

                for (IndexType k = 0; k < NumAccums; ++k)
                    vec_add_dpbusd_32(acc[k], in0, col0[k]);
            }"""
    new_fc1 = """            for (; i + 1 < NumChunks; i += 2)
            {
                const vec_t in0 = vec_load_32(input + i * sizeof(i32));
                const vec_t in1 = vec_load_32(input + (i + 1) * sizeof(i32));
                const auto  col0 =
                  reinterpret_cast<const vec_t*>(&weights[i * OutputDimensions * 4]);
                const auto  col1 =
                  reinterpret_cast<const vec_t*>(&weights[(i + 1) * OutputDimensions * 4]);

                for (IndexType k = 0; k < NumAccums; ++k)
                    vec_add_dpbusd_32(acc[k], in0, col0[k]);
                for (IndexType k = 0; k < NumAccums; ++k)
                    vec_add_dpbusd_32(acc[k], in1, col1[k]);
            }
            for (; i < NumChunks; ++i)
            {
                const vec_t in0 = vec_load_32(input + i * sizeof(i32));
                const auto  col0 =
                  reinterpret_cast<const vec_t*>(&weights[i * OutputDimensions * 4]);

                for (IndexType k = 0; k < NumAccums; ++k)
                    vec_add_dpbusd_32(acc[k], in0, col0[k]);
            }"""
    assert old_fc1 in txt2, "fc1 unroll anchor missing"
    p2.write_text(txt2.replace(old_fc1, new_fc1, 1))

    # 3) nnz_helper: eq + scalar invert
    pn = src_dir / "nnue" / "nnz_helper.h"
    tn = pn.read_text()
    old_nnz = """        #elif defined(__wasm__)
            const v128_t z = wasm_i32x4_splat(0);
            int m1 = wasm_i32x4_bitmask(wasm_i32x4_ne(neurons1, z));
            int m2 = wasm_i32x4_bitmask(wasm_i32x4_ne(neurons2, z));
            *out++ = u8(m1 | (m2 << 4));"""
    new_nnz = """        #elif defined(__wasm__)
            const v128_t z = wasm_i32x4_splat(0);
            int m1 = wasm_i32x4_bitmask(wasm_i32x4_eq(neurons1, z));
            int m2 = wasm_i32x4_bitmask(wasm_i32x4_eq(neurons2, z));
            *out++ = u8(~(m1 | (m2 << 4)));"""
    if old_nnz in tn:
        pn.write_text(tn.replace(old_nnz, new_nnz, 1))


def apply_simd128_dot16_opt(src_dir: Path):
    """
    Ultra-fast standard WASM SIMD128 (non-relaxed) dot product using native i32x4.dot_i16x8_s (x86 pmaddwd):
      - Permutes 16-byte weight chunks in FC_0 and FC_1 at network load time into
        [b0,b1,b4,b5,b8,b9,b12,b13 | b2,b3,b6,b7,b10,b11,b14,b15].
      - Hoists input byte-pair expansion ONCE outside the 8-accumulator loop.
      - Uses 2x (load8x8 + dot_i16x8 + add) = 6 simple 1-uop instructions, ZERO shuffles!
      - FC_2 uses direct load8x8 + dot_i16x8 with 4-way accumulator split (no permutation needed).
    100% bit-exact (bench = 2497913). Only active when __wasm_simd128__ && !__wasm_relaxed_simd__.
    """
    # 1) AffineTransformSparseInput (FC_0)
    p = src_dir / "nnue" / "layers" / "affine_transform_sparse_input.h"
    txt = p.read_text()
    if "#include <wasm_simd128.h>" not in txt:
        txt = txt.replace('#include "../simd.h"', '#include "../simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif', 1)

    old_rd = """    bool read_parameters(std::istream& stream) {
        read_little_endian<BiasType>(stream, biases, OutputDimensions);
        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            weights[get_weight_index(i)] = read_little_endian<WeightType>(stream);

        return !stream.fail();
    }"""
    new_rd = """    bool read_parameters(std::istream& stream) {
        read_little_endian<BiasType>(stream, biases, OutputDimensions);
        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            weights[get_weight_index(i)] = read_little_endian<WeightType>(stream);
#if defined(__wasm_simd128__) && !defined(__wasm_relaxed_simd__)
        for (IndexType off = 0; off < OutputDimensions * PaddedInputDimensions; off += 16)
        {
            i8 t[16];
            for (int k = 0; k < 16; ++k) t[k] = weights[off + k];
            weights[off + 0]  = t[0];  weights[off + 1]  = t[1];
            weights[off + 2]  = t[4];  weights[off + 3]  = t[5];
            weights[off + 4]  = t[8];  weights[off + 5]  = t[9];
            weights[off + 6]  = t[12]; weights[off + 7]  = t[13];
            weights[off + 8]  = t[2];  weights[off + 9]  = t[3];
            weights[off + 10] = t[6];  weights[off + 11] = t[7];
            weights[off + 12] = t[10]; weights[off + 13] = t[11];
            weights[off + 14] = t[14]; weights[off + 15] = t[15];
        }
#endif
        return !stream.fail();
    }"""
    assert old_rd in txt, "fc0 read_parameters anchor missing"
    txt = txt.replace(old_rd, new_rd, 1)

    old_loop_marker = """        #else
            while (bits)
            {"""
    wasm_dot16_fc0 = """        #elif defined(__wasm_simd128__) && !defined(__wasm_relaxed_simd__)
            while (bits)
            {
                const isize i0 = pop_lsb(bits);
                const u8* a0 = base_addr + i0 * sizeof(i32);
                const v128_t ev0 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a0)));
                const v128_t od0 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a0 + 2)));
                const i8* RESTRICT w0 = &weights_base[i0 * OutputDimensions * ChunkSize];

                if (bits)
                {
                    const isize i1 = pop_lsb(bits);
                    const u8* a1 = base_addr + i1 * sizeof(i32);
                    const v128_t ev1 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a1)));
                    const v128_t od1 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a1 + 2)));
                    const i8* RESTRICT w1 = &weights_base[i1 * OutputDimensions * ChunkSize];

                    for (IndexType l = 0; l < NumAccums; ++l)
                    {
                        const v128_t p0 = wasm_i32x4_dot_i16x8(ev0, wasm_i16x8_load8x8(w0 + l * 16));
                        const v128_t p1 = wasm_i32x4_dot_i16x8(od0, wasm_i16x8_load8x8(w0 + l * 16 + 8));
                        acc[l] = wasm_i32x4_add(acc[l], wasm_i32x4_add(p0, p1));
                    }
                    for (IndexType l = 0; l < NumAccums; ++l)
                    {
                        const v128_t p0 = wasm_i32x4_dot_i16x8(ev1, wasm_i16x8_load8x8(w1 + l * 16));
                        const v128_t p1 = wasm_i32x4_dot_i16x8(od1, wasm_i16x8_load8x8(w1 + l * 16 + 8));
                        acc[l] = wasm_i32x4_add(acc[l], wasm_i32x4_add(p0, p1));
                    }
                }
                else
                {
                    for (IndexType l = 0; l < NumAccums; ++l)
                    {
                        const v128_t p0 = wasm_i32x4_dot_i16x8(ev0, wasm_i16x8_load8x8(w0 + l * 16));
                        const v128_t p1 = wasm_i32x4_dot_i16x8(od0, wasm_i16x8_load8x8(w0 + l * 16 + 8));
                        acc[l] = wasm_i32x4_add(acc[l], wasm_i32x4_add(p0, p1));
                    }
                    break;
                }
            }
        #else
            while (bits)
            {"""
    assert old_loop_marker in txt, "fc0 loop marker missing"
    txt = txt.replace(old_loop_marker, wasm_dot16_fc0, 1)
    p.write_text(txt)

    # 2) AffineTransform (FC_1 & FC_2)
    p2 = src_dir / "nnue" / "layers" / "affine_transform.h"
    txt2 = p2.read_text()
    if "#include <wasm_simd128.h>" not in txt2:
        txt2 = txt2.replace('#include "../simd.h"', '#include "../simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif', 1)

    old_rd2 = """    bool read_parameters(std::istream& stream) {
        read_little_endian<BiasType>(stream, biases, OutputDimensions);
        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            weights[get_weight_index(i)] = read_little_endian<WeightType>(stream);

        return !stream.fail();
    }"""
    new_rd2 = """    bool read_parameters(std::istream& stream) {
        read_little_endian<BiasType>(stream, biases, OutputDimensions);
        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            weights[get_weight_index(i)] = read_little_endian<WeightType>(stream);
#if defined(__wasm_simd128__) && !defined(__wasm_relaxed_simd__)
        if constexpr (OutputDimensions > 1)
        {
            for (IndexType off = 0; off < OutputDimensions * PaddedInputDimensions; off += 16)
            {
                i8 t[16];
                for (int k = 0; k < 16; ++k) t[k] = weights[off + k];
                weights[off + 0]  = t[0];  weights[off + 1]  = t[1];
                weights[off + 2]  = t[4];  weights[off + 3]  = t[5];
                weights[off + 4]  = t[8];  weights[off + 5]  = t[9];
                weights[off + 6]  = t[12]; weights[off + 7]  = t[13];
                weights[off + 8]  = t[2];  weights[off + 9]  = t[3];
                weights[off + 10] = t[6];  weights[off + 11] = t[7];
                weights[off + 12] = t[10]; weights[off + 13] = t[11];
                weights[off + 14] = t[14]; weights[off + 15] = t[15];
            }
        }
#endif
        return !stream.fail();
    }"""
    assert old_rd2 in txt2, "fc1 read_parameters anchor missing"
    txt2 = txt2.replace(old_rd2, new_rd2, 1)

    # FC_1 propagate on standard SIMD128 (2x unrolled with separated accumulator loops)
    old_fc1_marker = """            IndexType i = 0;
    #if defined(USE_VNNI) || defined(USE_NEON_DOTPROD)"""
    new_fc1_marker = """            IndexType i = 0;
    #if defined(__wasm_simd128__) && !defined(__wasm_relaxed_simd__)
            for (; i + 1 < NumChunks; i += 2)
            {
                const u8* a0 = input + i * sizeof(i32);
                const u8* a1 = input + (i + 1) * sizeof(i32);
                const v128_t ev0 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a0)));
                const v128_t od0 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a0 + 2)));
                const v128_t ev1 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a1)));
                const v128_t od1 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a1 + 2)));
                const i8* RESTRICT w0 = &weights[i * OutputDimensions * 4];
                const i8* RESTRICT w1 = &weights[(i + 1) * OutputDimensions * 4];
                for (IndexType k = 0; k < NumAccums; ++k)
                {
                    const v128_t p0 = wasm_i32x4_dot_i16x8(ev0, wasm_i16x8_load8x8(w0 + k * 16));
                    const v128_t p1 = wasm_i32x4_dot_i16x8(od0, wasm_i16x8_load8x8(w0 + k * 16 + 8));
                    acc[k] = wasm_i32x4_add(acc[k], wasm_i32x4_add(p0, p1));
                }
                for (IndexType k = 0; k < NumAccums; ++k)
                {
                    const v128_t p0 = wasm_i32x4_dot_i16x8(ev1, wasm_i16x8_load8x8(w1 + k * 16));
                    const v128_t p1 = wasm_i32x4_dot_i16x8(od1, wasm_i16x8_load8x8(w1 + k * 16 + 8));
                    acc[k] = wasm_i32x4_add(acc[k], wasm_i32x4_add(p0, p1));
                }
            }
            for (; i < NumChunks; ++i)
            {
                const u8* a0 = input + i * sizeof(i32);
                const v128_t ev0 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a0)));
                const v128_t od0 = wasm_i16x8_extend_low_i8x16(wasm_i16x8_splat(load_as<u16>(a0 + 2)));
                const i8* RESTRICT w0 = &weights[i * OutputDimensions * 4];
                for (IndexType k = 0; k < NumAccums; ++k)
                {
                    const v128_t p0 = wasm_i32x4_dot_i16x8(ev0, wasm_i16x8_load8x8(w0 + k * 16));
                    const v128_t p1 = wasm_i32x4_dot_i16x8(od0, wasm_i16x8_load8x8(w0 + k * 16 + 8));
                    acc[k] = wasm_i32x4_add(acc[k], wasm_i32x4_add(p0, p1));
                }
            }
    #elif defined(USE_VNNI) || defined(USE_NEON_DOTPROD)"""
    assert old_fc1_marker in txt2, "fc1 propagate anchor missing"
    txt2 = txt2.replace(old_fc1_marker, new_fc1_marker, 1)

    # FC_2 propagate on standard SIMD128
    old_fc2_marker = """            constexpr IndexType NumChunks = PaddedInputDimensions / InputSimdWidth;
            const auto          row0      = reinterpret_cast<const vec_t*>(&weights[0]);"""
    new_fc2_marker = """#if defined(__wasm_simd128__) && !defined(__wasm_relaxed_simd__)
            if constexpr (PaddedInputDimensions >= 32 && PaddedInputDimensions % 32 == 0)
            {
                v128_t s0 = wasm_i32x4_splat(0), s1 = wasm_i32x4_splat(0);
                v128_t s2 = wasm_i32x4_splat(0), s3 = wasm_i32x4_splat(0);
                for (int j = 0; j < int(PaddedInputDimensions); j += 32)
                {
                    s0 = wasm_i32x4_add(s0, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(input + j +  0), wasm_i16x8_load8x8(&weights[j +  0])));
                    s1 = wasm_i32x4_add(s1, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(input + j +  8), wasm_i16x8_load8x8(&weights[j +  8])));
                    s2 = wasm_i32x4_add(s2, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(input + j + 16), wasm_i16x8_load8x8(&weights[j + 16])));
                    s3 = wasm_i32x4_add(s3, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(input + j + 24), wasm_i16x8_load8x8(&weights[j + 24])));
                }
                v128_t sum0 = wasm_i32x4_add(wasm_i32x4_add(s0, s1), wasm_i32x4_add(s2, s3));
                output[0] = vec_hadd(sum0, biases[0]);
            }
            else
#endif
            {
            constexpr IndexType NumChunks = PaddedInputDimensions / InputSimdWidth;
            const auto          row0      = reinterpret_cast<const vec_t*>(&weights[0]);"""
    assert old_fc2_marker in txt2, "fc2 dot16 anchor missing"
    txt2 = txt2.replace(old_fc2_marker, new_fc2_marker, 1)
    # Close the extra brace after FC_2 block
    old_fc2_end = """                output[0] = vec_hadd(sum0, biases[0]);
            }

    #undef vec_setzero"""
    new_fc2_end = """                output[0] = vec_hadd(sum0, biases[0]);
            }
            }

    #undef vec_setzero"""
    assert old_fc2_end in txt2, "fc2 dot16 end anchor missing"
    txt2 = txt2.replace(old_fc2_end, new_fc2_end, 1)
    p2.write_text(txt2)


def apply_acc_v2_opt(src_dir: Path, rowbatch: bool = False, unswitch: bool = False):
    """
    Next-gen NNUE accumulator optimizations (#1 + #5 hotspots, ~33% of CPU):
      - Balanced 4-way reduction tree (w0+w1)+(w2+w3) for threats (shorter critical path!)
      - Hoisted PSQT 2-register accumulation (eliminates PSQT inner loop overhead)
      - Full pointer hoisting + 4x balanced tree for update_accumulator_refresh_cache (PSQ + threats)
      - Full pointer hoisting + 4x balanced tree for update_accumulator_hybrid (previously unoptimized!)
      - Native wasm_i8x16_ne + wasm_i8x16_bitmask in get_changed_pieces
      - Optional rowbatch mode: streams 4 threat rows sequentially over j=0..1024 to maximize HW prefetcher
    """
    p = src_dir / "nnue" / "nnue_accumulator.cpp"
    txt = p.read_text()

    inc_old = '#include "simd.h"'
    inc_new = '#include "simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif'
    if "#include <wasm_simd128.h>" not in txt:
        assert inc_old in txt
        txt = txt.replace(inc_old, inc_new, 1)

    # 1) get_changed_pieces native wasm_i8x16_ne + bitmask
    old_gcp = """#elif defined(USE_SSE2)
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&oldPieces[i]));
        const __m128i new_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&newPieces[i]));
        const __m128i same  = _mm_cmpeq_epi8(old_v, new_v);

        sameBB |= static_cast<Bitboard>(_mm_movemask_epi8(same)) << i;
    }

    return ~sameBB;"""
    new_gcp = """#elif defined(__wasm_simd128__)
    const v128_t* RESTRICT op = reinterpret_cast<const v128_t*>(oldPieces.data());
    const v128_t* RESTRICT np = reinterpret_cast<const v128_t*>(newPieces.data());
    u32 m0 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[0], np[0])));
    u32 m1 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[1], np[1])));
    u32 m2 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[2], np[2])));
    u32 m3 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[3], np[3])));
    return Bitboard(m0 | (m1 << 16)) | (Bitboard(m2 | (m3 << 16)) << 32);
#elif defined(USE_SSE2)
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&oldPieces[i]));
        const __m128i new_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&newPieces[i]));
        const __m128i same  = _mm_cmpeq_epi8(old_v, new_v);

        sameBB |= static_cast<Bitboard>(_mm_movemask_epi8(same)) << i;
    }

    return ~sameBB;"""
    assert old_gcp in txt, "get_changed_pieces anchor missing"
    txt = txt.replace(old_gcp, new_gcp, 1)

    # 2) apply_combined + helper templates
    helpers = """
template<int sign>
sf_always_inline void apply_thr1(Tile& acc, const i8* RESTRICT r0) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t w = wasm_i16x8_load8x8(r0 + k * 8);
        if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], w);
        else                      acc[k] = wasm_i16x8_sub(acc[k], w);
    }
}

template<int sign>
sf_always_inline void apply_thr2(Tile& acc, const i8* RESTRICT r0, const i8* RESTRICT r1) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t s = wasm_i16x8_add(wasm_i16x8_load8x8(r0 + k * 8), wasm_i16x8_load8x8(r1 + k * 8));
        if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], s);
        else                      acc[k] = wasm_i16x8_sub(acc[k], s);
    }
}

template<int sign>
sf_always_inline void apply_thr4(Tile& acc, const i8* RESTRICT r0, const i8* RESTRICT r1,
                                 const i8* RESTRICT r2, const i8* RESTRICT r3) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(r0 + k * 8), wasm_i16x8_load8x8(r1 + k * 8));
        v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(r2 + k * 8), wasm_i16x8_load8x8(r3 + k * 8));
        v128_t s   = wasm_i16x8_add(s01, s23);
        if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], s);
        else                      acc[k] = wasm_i16x8_sub(acc[k], s);
    }
}

template<int sign>
sf_always_inline void apply_thr_list(Tile& acc, const i8* const* ptrs, int n, IndexType j) {
    int i = 0;
    for (; i + 3 < n; i += 4)
        apply_thr4<sign>(acc, ptrs[i] + j, ptrs[i + 1] + j, ptrs[i + 2] + j, ptrs[i + 3] + j);
    if (i + 1 < n) {
        apply_thr2<sign>(acc, ptrs[i] + j, ptrs[i + 1] + j);
        i += 2;
    }
    if (i < n)
        apply_thr1<sign>(acc, ptrs[i] + j);
}

template<int sign>
sf_always_inline void apply_psq_list(Tile& acc, const i16* const* ptrs, int n, IndexType j) {
    for (int i = 0; i < n; ++i) {
        const vec_t* RESTRICT col = reinterpret_cast<const vec_t*>(ptrs[i] + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
            if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], col[k]);
            else                      acc[k] = wasm_i16x8_sub(acc[k], col[k]);
        }
    }
}
"""

    old_combined = """void apply_combined(Color                              perspective,
                    const FeatureTransformer&          featureTransformer,
                    const AccumulatorState&            from,
                    AccumulatorState&                  to,
                    const PSQFeatureSet::IndexList&    psqAdded,
                    const PSQFeatureSet::IndexList&    psqRemoved,
                    const ThreatFeatureSet::IndexList& thrAdded,
                    const ThreatFeatureSet::IndexList& thrRemoved) {

    const auto& fromAcc = from.accumulation[perspective];
    auto&       toAcc   = to.accumulation[perspective];

    const auto& fromPsqtAcc = from.psqtAccumulation[perspective];
    auto&       toPsqtAcc   = to.psqtAccumulation[perspective];

    Tile     acc;
    PsqtTile psqt;

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, fromAcc.data());

        acc = apply_psq_features<-1, true>(j, acc, psqRemoved, featureTransformer);
        acc = apply_psq_features<+1, true>(j, acc, psqAdded, featureTransformer);

        acc = apply_threat_features<-1>(j, acc, thrRemoved, featureTransformer);
        acc = apply_threat_features<+1>(j, acc, thrAdded, featureTransformer);

        store_tile(j, toAcc.data(), acc);
    }

    for (IndexType j = 0; j < PSQTBuckets; increment_psqt_index(j))
    {
        psqt = load_psqt(j, fromPsqtAcc.data());

        psqt = apply_psqt<-1>(j, psqt, psqRemoved, featureTransformer.psqtWeights.data());
        psqt = apply_psqt<+1>(j, psqt, psqAdded, featureTransformer.psqtWeights.data());

        psqt =
          apply_psqt<-1>(j, psqt, thrRemoved, featureTransformer.threatAndPpPsqtWeights.data());
        psqt = apply_psqt<+1>(j, psqt, thrAdded, featureTransformer.threatAndPpPsqtWeights.data());

        store_psqt(j, toPsqtAcc.data(), psqt);
    }
}"""

    if rowbatch:
        body_loop = """    // Pass 1: PSQ + first up to 4 rem/add threats in one pass from fromAcc -> toAcc
    int rIdx = 0, aIdx = 0;
    {
        const int rTake = std::min(nThrRem, 4);
        const int aTake = std::min(nThrAdd, 4);
        for (IndexType j = 0; j < Dimensions; increment_index(j))
        {
            const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
            const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
            const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);
            if (hasPsqRem1) {
                const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                    acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
            }
            if (hasPsqAdd1) {
                const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                    acc[k] = wasm_i16x8_add(acc[k], a1[k]);
            }
            apply_thr_list<-1>(acc, thrRemPtrs, rTake, j);
            apply_thr_list<+1>(acc, thrAddPtrs, aTake, j);
            vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                dst[k] = acc[k];
        }
        rIdx = rTake;
        aIdx = aTake;
    }
    while (rIdx < nThrRem) {
        const int cnt = std::min(nThrRem - rIdx, 4);
        const i8* const* batch = thrRemPtrs + rIdx;
        if (cnt == 4) {
            const i8* RESTRICT p0 = batch[0]; const i8* RESTRICT p1 = batch[1];
            const i8* RESTRICT p2 = batch[2]; const i8* RESTRICT p3 = batch[3];
            for (IndexType j = 0; j < Dimensions; increment_index(j)) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
                    v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(p0 + j + k * 8), wasm_i16x8_load8x8(p1 + j + k * 8));
                    v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(p2 + j + k * 8), wasm_i16x8_load8x8(p3 + j + k * 8));
                    dst[k] = wasm_i16x8_sub(dst[k], wasm_i16x8_add(s01, s23));
                }
            }
        } else {
            for (IndexType j = 0; j < Dimensions; increment_index(j)) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k) acc[k] = dst[k];
                apply_thr_list<-1>(acc, batch, cnt, j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k) dst[k] = acc[k];
            }
        }
        rIdx += cnt;
    }
    while (aIdx < nThrAdd) {
        const int cnt = std::min(nThrAdd - aIdx, 4);
        const i8* const* batch = thrAddPtrs + aIdx;
        if (cnt == 4) {
            const i8* RESTRICT p0 = batch[0]; const i8* RESTRICT p1 = batch[1];
            const i8* RESTRICT p2 = batch[2]; const i8* RESTRICT p3 = batch[3];
            for (IndexType j = 0; j < Dimensions; increment_index(j)) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
                    v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(p0 + j + k * 8), wasm_i16x8_load8x8(p1 + j + k * 8));
                    v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(p2 + j + k * 8), wasm_i16x8_load8x8(p3 + j + k * 8));
                    dst[k] = wasm_i16x8_add(dst[k], wasm_i16x8_add(s01, s23));
                }
            }
        } else {
            for (IndexType j = 0; j < Dimensions; increment_index(j)) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k) acc[k] = dst[k];
                apply_thr_list<+1>(acc, batch, cnt, j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k) dst[k] = acc[k];
            }
        }
        aIdx += cnt;
    }"""
    elif unswitch:
        body_loop = """    auto run_loop = [&](auto hasRem1Tag, auto hasAdd1Tag) {
        constexpr bool HasRem1 = decltype(hasRem1Tag)::value;
        constexpr bool HasAdd1 = decltype(hasAdd1Tag)::value;
        for (IndexType j = 0; j < Dimensions; increment_index(j))
        {
            const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
            const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
            const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
            if constexpr (!HasRem1 && !HasAdd1) {
                for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                    acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);
            } else if constexpr (HasRem1 && !HasAdd1) {
                const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                    acc[k] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k], r0[k]), r1[k]), a0[k]);
            } else if constexpr (!HasRem1 && HasAdd1) {
                const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                    acc[k] = wasm_i16x8_add(wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]), a1[k]);
            } else {
                const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
                const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
                for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                    acc[k] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k], r0[k]), r1[k]), wasm_i16x8_add(a0[k], a1[k]));
            }

            apply_thr_list<-1>(acc, thrRemPtrs, nThrRem, j);
            apply_thr_list<+1>(acc, thrAddPtrs, nThrAdd, j);

            vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                dst[k] = acc[k];
        }
    };
    if (!hasPsqRem1 && !hasPsqAdd1)      run_loop(std::false_type{}, std::false_type{});
    else if (hasPsqRem1 && !hasPsqAdd1)  run_loop(std::true_type{},  std::false_type{});
    else if (!hasPsqRem1 && hasPsqAdd1)  run_loop(std::false_type{}, std::true_type{});
    else                                 run_loop(std::true_type{},  std::true_type{});"""
    else:
        body_loop = """    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
        const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
        const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);

        if (hasPsqRem1) {
            const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
        }
        if (hasPsqAdd1) {
            const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_add(acc[k], a1[k]);
        }

        apply_thr_list<-1>(acc, thrRemPtrs, nThrRem, j);
        apply_thr_list<+1>(acc, thrAddPtrs, nThrAdd, j);

        vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            dst[k] = acc[k];
    }"""

    new_combined = helpers + f"""
void apply_combined(Color                              perspective,
                    const FeatureTransformer&          featureTransformer,
                    const AccumulatorState&            from,
                    AccumulatorState&                  to,
                    const PSQFeatureSet::IndexList&    psqAdded,
                    const PSQFeatureSet::IndexList&    psqRemoved,
                    const ThreatFeatureSet::IndexList& thrAdded,
                    const ThreatFeatureSet::IndexList& thrRemoved) {{

    const i16* RESTRICT fromAccPtr = from.accumulation[perspective].data();
    i16* RESTRICT       toAccPtr   = to.accumulation[perspective].data();

    const i16* RESTRICT psqWeights = featureTransformer.weights.data();
    const i16* RESTRICT psqRem0    = psqWeights + psqRemoved[0] * Dimensions;
    const bool          hasPsqRem1 = psqRemoved.size() > 1;
    const i16* RESTRICT psqRem1    = hasPsqRem1 ? (psqWeights + psqRemoved[1] * Dimensions) : nullptr;
    const i16* RESTRICT psqAdd0    = psqWeights + psqAdded[0] * Dimensions;
    const bool          hasPsqAdd1 = psqAdded.size() > 1;
    const i16* RESTRICT psqAdd1    = hasPsqAdd1 ? (psqWeights + psqAdded[1] * Dimensions) : nullptr;

    const i8* RESTRICT thrBase = featureTransformer.threatAndPpWeights.data();
    const int nThrRem = thrRemoved.ssize();
    const int nThrAdd = thrAdded.ssize();
    const i8* thrRemPtrs[256];
    const i8* thrAddPtrs[256];
    for (int i = 0; i < nThrRem; ++i)
        thrRemPtrs[i] = thrBase + usize(thrRemoved[i]) * Dimensions;
    for (int i = 0; i < nThrAdd; ++i)
        thrAddPtrs[i] = thrBase + usize(thrAdded[i]) * Dimensions;

    Tile acc;
{body_loop}

    // Hoisted 2-register PSQT update (PSQTBuckets == 8 == 2 x i32x4)
    static_assert(PSQTBuckets == 8);
    const v128_t* RESTRICT fp = reinterpret_cast<const v128_t*>(from.psqtAccumulation[perspective].data());
    v128_t* RESTRICT       tp = reinterpret_cast<v128_t*>(to.psqtAccumulation[perspective].data());
    v128_t p0 = fp[0], p1 = fp[1];
    const i32* RESTRICT pw = featureTransformer.psqtWeights.data();
    {{
        const v128_t* r0 = reinterpret_cast<const v128_t*>(pw + psqRemoved[0] * PSQTBuckets);
        const v128_t* a0 = reinterpret_cast<const v128_t*>(pw + psqAdded[0] * PSQTBuckets);
        p0 = wasm_i32x4_add(wasm_i32x4_sub(p0, r0[0]), a0[0]);
        p1 = wasm_i32x4_add(wasm_i32x4_sub(p1, r0[1]), a0[1]);
        if (hasPsqRem1) {{
            const v128_t* r1 = reinterpret_cast<const v128_t*>(pw + psqRemoved[1] * PSQTBuckets);
            p0 = wasm_i32x4_sub(p0, r1[0]);
            p1 = wasm_i32x4_sub(p1, r1[1]);
        }}
        if (hasPsqAdd1) {{
            const v128_t* a1 = reinterpret_cast<const v128_t*>(pw + psqAdded[1] * PSQTBuckets);
            p0 = wasm_i32x4_add(p0, a1[0]);
            p1 = wasm_i32x4_add(p1, a1[1]);
        }}
    }}
    const i32* RESTRICT tpw = featureTransformer.threatAndPpPsqtWeights.data();
    for (int i = 0; i < nThrRem; ++i) {{
        const v128_t* c = reinterpret_cast<const v128_t*>(tpw + usize(thrRemoved[i]) * PSQTBuckets);
        p0 = wasm_i32x4_sub(p0, c[0]);
        p1 = wasm_i32x4_sub(p1, c[1]);
    }}
    for (int i = 0; i < nThrAdd; ++i) {{
        const v128_t* c = reinterpret_cast<const v128_t*>(tpw + usize(thrAdded[i]) * PSQTBuckets);
        p0 = wasm_i32x4_add(p0, c[0]);
        p1 = wasm_i32x4_add(p1, c[1]);
    }}
    tp[0] = p0;
    tp[1] = p1;
}}"""
    assert old_combined in txt, "acc_v2 apply_combined anchor missing"
    txt = txt.replace(old_combined, new_combined, 1)

    # 3) Optimize update_accumulator_hybrid
    old_hyb = """    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, newEntry.accumulation.data());

        acc = apply_psq_features<-1>(j, acc, newRemove, featureTransformer);
        acc = apply_psq_features<+1>(j, acc, newAdd, featureTransformer);

        store_tile(j, newEntry.accumulation.data(), acc);

        // adding the old accumulator adds (most of) the threats and pp weights that we need
        acc = apply<1>(j, acc, fromAcc.data());
        // But we have added a whole bunch of psq weights for the wrong king bucket which
        // we need to remove
        // first we remove the cached psq accumulation for the old king position...
        acc = apply<-1>(j, acc, oldEntry.accumulation.data());

        // ... then we adjust
        acc = apply_psq_features<+1>(j, acc, oldRemove, featureTransformer);
        acc = apply_psq_features<-1>(j, acc, oldAdd, featureTransformer);

        acc = apply_threat_features<-1>(j, acc, thrRemoved, featureTransformer);
        acc = apply_threat_features<+1>(j, acc, thrAdded, featureTransformer);

        store_tile(j, toAcc.data(), acc);
    }"""
    new_hyb = """    const i16* RESTRICT psqW = featureTransformer.weights.data();
    const i8* RESTRICT  thrW = featureTransformer.threatAndPpWeights.data();
    const i16* nrPtrs[32]; const int nNR = newRemove.ssize();
    const i16* naPtrs[32]; const int nNA = newAdd.ssize();
    const i16* orPtrs[32]; const int nOR = oldRemove.ssize();
    const i16* oaPtrs[32]; const int nOA = oldAdd.ssize();
    const i8*  trPtrs[256]; const int nTR = thrRemoved.ssize();
    const i8*  taPtrs[256]; const int nTA = thrAdded.ssize();
    for (int i = 0; i < nNR; ++i) nrPtrs[i] = psqW + usize(newRemove[i]) * Dimensions;
    for (int i = 0; i < nNA; ++i) naPtrs[i] = psqW + usize(newAdd[i]) * Dimensions;
    for (int i = 0; i < nOR; ++i) orPtrs[i] = psqW + usize(oldRemove[i]) * Dimensions;
    for (int i = 0; i < nOA; ++i) oaPtrs[i] = psqW + usize(oldAdd[i]) * Dimensions;
    for (int i = 0; i < nTR; ++i) trPtrs[i] = thrW + usize(thrRemoved[i]) * Dimensions;
    for (int i = 0; i < nTA; ++i) taPtrs[i] = thrW + usize(thrAdded[i]) * Dimensions;

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, newEntry.accumulation.data());
        apply_psq_list<-1>(acc, nrPtrs, nNR, j);
        apply_psq_list<+1>(acc, naPtrs, nNA, j);
        store_tile(j, newEntry.accumulation.data(), acc);

        acc = apply<1>(j, acc, fromAcc.data());
        acc = apply<-1>(j, acc, oldEntry.accumulation.data());
        apply_psq_list<+1>(acc, orPtrs, nOR, j);
        apply_psq_list<-1>(acc, oaPtrs, nOA, j);
        apply_thr_list<-1>(acc, trPtrs, nTR, j);
        apply_thr_list<+1>(acc, taPtrs, nTA, j);
        store_tile(j, toAcc.data(), acc);
    }"""
    assert old_hyb in txt, "acc_v2 hybrid anchor missing"
    txt = txt.replace(old_hyb, new_hyb, 1)

    # 4) Optimize update_accumulator_refresh_cache (PSQ + threats hoisted + 4x balanced tree)
    old_ref = """    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, entry.accumulation.data());

        acc = apply_psq_features<-1>(j, acc, removed, featureTransformer);
        acc = apply_psq_features<+1>(j, acc, added, featureTransformer);

        store_tile(j, &entry.accumulation[0], acc);

        acc = apply_threat_features<+1>(j, acc, active, featureTransformer);

        store_tile(j, accumulator.accumulation[perspective].data(), acc);
    }"""
    new_ref = """    const i16* RESTRICT psqW = featureTransformer.weights.data();
    const i8* RESTRICT  thrW = featureTransformer.threatAndPpWeights.data();
    const i16* remPtrs[32]; const int nRem = removed.ssize();
    const i16* addPtrs[32]; const int nAdd = added.ssize();
    const i8*  actPtrs[256]; const int nAct = active.ssize();
    for (int i = 0; i < nRem; ++i) remPtrs[i] = psqW + usize(removed[i]) * Dimensions;
    for (int i = 0; i < nAdd; ++i) addPtrs[i] = psqW + usize(added[i]) * Dimensions;
    for (int i = 0; i < nAct; ++i) actPtrs[i] = thrW + usize(active[i]) * Dimensions;

    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        acc = load_tile(j, entry.accumulation.data());
        apply_psq_list<-1>(acc, remPtrs, nRem, j);
        apply_psq_list<+1>(acc, addPtrs, nAdd, j);
        store_tile(j, &entry.accumulation[0], acc);

        apply_thr_list<+1>(acc, actPtrs, nAct, j);
        store_tile(j, accumulator.accumulation[perspective].data(), acc);
    }"""
    assert old_ref in txt, "acc_v2 refresh anchor missing"
    txt = txt.replace(old_ref, new_ref, 1)

    p.write_text(txt)


def apply_movepick_opt(src_dir: Path):
    """
    Optimize MovePicker::score<QUIETS> (#3 hotspot, ~10% CPU):
      - Hoist pawn_entry(pos), mainHistory[us], continuationHistory[0,1,2,3,5] out of the move loop.
      - Hoist lowPlyHistory branch & eliminate runtime i32.div_s by (1 + ply).
    """
    p = src_dir / "movepick.cpp"
    txt = p.read_text()
    old = """    ExtMove* it = cur;
    for (auto move : ml)
    {
        ExtMove& m = *it++;
        m          = move;

        const Square    from          = m.from_sq();
        const Square    to            = m.to_sq();
        const Piece     pc            = pos.moved_piece(m);
        const PieceType pt            = type_of(pc);
        const Piece     capturedPiece = pos.piece_on(to);

        if constexpr (Type == CAPTURES)
            m.value = (*captureHistory)[pc][to][type_of(capturedPiece)]
                    + 7 * int(PieceValue[capturedPiece]);

        else if constexpr (Type == QUIETS)
        {
            // histories
            m.value = 2 * (*mainHistory)[us][m.raw()];
            m.value += 2 * sharedHistory->pawn_entry(pos)[pc][to];
            m.value += (*continuationHistory[0])[pc][to];
            m.value += (*continuationHistory[1])[pc][to];
            m.value += (*continuationHistory[2])[pc][to];
            m.value += (*continuationHistory[3])[pc][to];
            m.value += (*continuationHistory[5])[pc][to];

            // bonus for checks
            m.value += ((pos.check_squares(pt) & to) && pos.see_ge(m, -75)) * 16384;

            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            int v = 20 * (bool(threatByLesser[pt] & from) - bool(threatByLesser[pt] & to));
            m.value += PieceValue[pt] * v;


            if (ply < LOW_PLY_HISTORY_SIZE)
                m.value += 8 * (*lowPlyHistory)[ply][m.raw()] / (1 + ply);
        }"""
    new = """    [[maybe_unused]] const auto* pawnEntry = Type == QUIETS ? &sharedHistory->pawn_entry(pos) : nullptr;
    [[maybe_unused]] const auto* mainHistUs = Type == QUIETS ? &(*mainHistory)[us] : nullptr;
    [[maybe_unused]] const auto* ch0 = Type == QUIETS ? continuationHistory[0] : nullptr;
    [[maybe_unused]] const auto* ch1 = Type == QUIETS ? continuationHistory[1] : nullptr;
    [[maybe_unused]] const auto* ch2 = Type == QUIETS ? continuationHistory[2] : nullptr;
    [[maybe_unused]] const auto* ch3 = Type == QUIETS ? continuationHistory[3] : nullptr;
    [[maybe_unused]] const auto* ch5 = Type == QUIETS ? continuationHistory[5] : nullptr;
    [[maybe_unused]] const bool  hasLowPly = Type == QUIETS && ply < LOW_PLY_HISTORY_SIZE;
    [[maybe_unused]] const auto* lowPlyRow = hasLowPly ? &(*lowPlyHistory)[ply] : nullptr;

    ExtMove* it = cur;
    for (auto move : ml)
    {
        ExtMove& m = *it++;
        m          = move;

        const Square    from          = m.from_sq();
        const Square    to            = m.to_sq();
        const Piece     pc            = pos.moved_piece(m);
        const PieceType pt            = type_of(pc);
        const Piece     capturedPiece = pos.piece_on(to);

        if constexpr (Type == CAPTURES)
            m.value = (*captureHistory)[pc][to][type_of(capturedPiece)]
                    + 7 * int(PieceValue[capturedPiece]);

        else if constexpr (Type == QUIETS)
        {
            const u16 raw = m.raw();
            int val = 2 * (*mainHistUs)[raw]
                    + 2 * (*pawnEntry)[pc][to]
                    + (*ch0)[pc][to]
                    + (*ch1)[pc][to]
                    + (*ch2)[pc][to]
                    + (*ch3)[pc][to]
                    + (*ch5)[pc][to];

            // bonus for checks
            if ((pos.check_squares(pt) & to) && pos.see_ge(m, -75))
                val += 16384;

            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            int v = 20 * (bool(threatByLesser[pt] & from) - bool(threatByLesser[pt] & to));
            val += PieceValue[pt] * v;

            if (hasLowPly)
            {
                const int lp = (*lowPlyRow)[raw];
                switch (ply) {
                    case 0: val += lp * 8; break;
                    case 1: val += lp * 4; break;
                    case 2: val += (lp * 8) / 3; break;
                    case 3: val += lp * 2; break;
                    default: val += (lp * 8) / 5; break;
                }
            }
            m.value = val;
        }"""
    assert old in txt, "movepick anchor missing"
    p.write_text(txt.replace(old, new, 1))


def apply_hyperbola_v2_opt(src_dir: Path):
    """
    Optimized SIMD128 Hyperbola Quintessence v2:
      - Pre-stores aligned v128_t (maskDiag/maskAntidiag, r/r, rr/rr) so zero runtime splats!
      - Eliminates wasm_i64x2_make(..., 0) overhead in rook_attacks_bb.
      - Wires both_attacks_bb(s, occupied) and reuses occ/rs/rrs in QUEEN attacks.
    """
    ph = src_dir / "attacks.h"
    th = ph.read_text()
    old_guard = """#elif defined(USE_AVX2)
    #include <immintrin.h>
    #define USE_DUAL_HYPERBOLA_QUINT
#endif"""
    new_guard = """#elif defined(USE_AVX2)
    #include <immintrin.h>
    #define USE_DUAL_HYPERBOLA_QUINT
#elif defined(__wasm_simd128__)
    #include <wasm_simd128.h>
    #define USE_WASM_SIMD_HYPERBOLA
#endif"""
    assert old_guard in th
    th = th.replace(old_guard, new_guard, 1)

    wasm_struct = """#elif defined(USE_WASM_SIMD_HYPERBOLA)

struct alignas(64) WasmMagic {
    Bitboard maskDiag, maskAntidiag;
    Bitboard r0, r1;
    Bitboard rr0, rr1;
    Bitboard maskFile;
    const u8* RESTRICT rankAttacksLookup;
    int shift;

    static sf_always_inline v128_t bswap64x2(v128_t v) {
        return wasm_i8x16_shuffle(v, v, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    }

    sf_always_inline Bitboard bishop_attacks_bb(Bitboard occupied) const {
        const v128_t mask = wasm_v128_load(&maskDiag);
        const v128_t occ  = wasm_i64x2_splat(occupied);
        const v128_t rs   = wasm_v128_load(&r0);
        const v128_t rrs  = wasm_v128_load(&rr0);

        const v128_t o   = wasm_v128_and(mask, occ);
        const v128_t fwd = wasm_i64x2_sub(o, rs);
        const v128_t rev = bswap64x2(wasm_i64x2_sub(bswap64x2(o), rrs));
        const v128_t res = wasm_v128_and(wasm_v128_xor(fwd, rev), mask);

        return wasm_u64x2_extract_lane(res, 0) | wasm_u64x2_extract_lane(res, 1);
    }

    sf_always_inline Bitboard rook_attacks_bb(Bitboard occupied) const {
        const v128_t o   = wasm_i64x2_splat(occupied & maskFile);
        const v128_t rs  = wasm_v128_load(&r0);
        const v128_t rrs = wasm_v128_load(&rr0);

        const v128_t fwd = wasm_i64x2_sub(o, rs);
        const v128_t rev = bswap64x2(wasm_i64x2_sub(bswap64x2(o), rrs));
        const Bitboard fileAttacks = wasm_u64x2_extract_lane(wasm_v128_xor(fwd, rev), 0) & maskFile;

        const Bitboard rowOccupancy = rankAttacksLookup[(occupied >> (shift + 1)) & 0x3f];
        const Bitboard rankAttacks  = rowOccupancy << shift;
        return fileAttacks | rankAttacks;
    }

    sf_always_inline std::pair<Bitboard, Bitboard> both_attacks_bb(Bitboard occupied) const {
        const v128_t maskB = wasm_v128_load(&maskDiag);
        const v128_t occ   = wasm_i64x2_splat(occupied);
        const v128_t rs    = wasm_v128_load(&r0);
        const v128_t rrs   = wasm_v128_load(&rr0);

        const v128_t oB   = wasm_v128_and(maskB, occ);
        const v128_t fwdB = wasm_i64x2_sub(oB, rs);
        const v128_t revB = bswap64x2(wasm_i64x2_sub(bswap64x2(oB), rrs));
        const v128_t resB = wasm_v128_and(wasm_v128_xor(fwdB, revB), maskB);
        const Bitboard bishop = wasm_u64x2_extract_lane(resB, 0) | wasm_u64x2_extract_lane(resB, 1);

        const v128_t oR   = wasm_i64x2_splat(occupied & maskFile);
        const v128_t fwdR = wasm_i64x2_sub(oR, rs);
        const v128_t revR = bswap64x2(wasm_i64x2_sub(bswap64x2(oR), rrs));
        const Bitboard fileAttacks = wasm_u64x2_extract_lane(wasm_v128_xor(fwdR, revR), 0) & maskFile;
        const Bitboard rankAttacks = Bitboard(rankAttacksLookup[(occupied >> (shift + 1)) & 0x3f]) << shift;
        return {bishop, fileAttacks | rankAttacks};
    }
};

extern const std::array<WasmMagic, SQUARE_NB> WasmMagics;
inline const WasmMagic&                       wasm_magic(Square s) { return WasmMagics[s]; }

#else"""
    th = th.replace("#else\n// Magic holds all magic bitboards relevant data", wasm_struct + "\n// Magic holds all magic bitboards relevant data", 1)

    old_dispatch = """#ifdef USE_DUAL_HYPERBOLA_QUINT
    [[maybe_unused]] const auto [bishop, rook] = dual_magic(s).both_attacks_bb(occupied);

    switch (Pt)
    {
    case BISHOP :
        return bishop;
    case ROOK :
        return rook;
    case QUEEN :
        return bishop | rook;
    default :
        return PseudoAttacks[Pt][s];
    }
#else"""
    new_dispatch = """#ifdef USE_DUAL_HYPERBOLA_QUINT
    [[maybe_unused]] const auto [bishop, rook] = dual_magic(s).both_attacks_bb(occupied);

    switch (Pt)
    {
    case BISHOP :
        return bishop;
    case ROOK :
        return rook;
    case QUEEN :
        return bishop | rook;
    default :
        return PseudoAttacks[Pt][s];
    }
#elif defined(USE_WASM_SIMD_HYPERBOLA)
    switch (Pt)
    {
    case BISHOP :
        return wasm_magic(s).bishop_attacks_bb(occupied);
    case ROOK :
        return wasm_magic(s).rook_attacks_bb(occupied);
    case QUEEN : {
        const auto [b, r] = wasm_magic(s).both_attacks_bb(occupied);
        return b | r;
    }
    default :
        return PseudoAttacks[Pt][s];
    }
#else"""
    assert old_dispatch in th
    th = th.replace(old_dispatch, new_dispatch, 1)

    old_both = """inline std::pair<Bitboard, Bitboard> both_attacks_bb(Square s, Bitboard occupied) {
#ifdef USE_DUAL_HYPERBOLA_QUINT
    return dual_magic(s).both_attacks_bb(occupied);
#else
    return {attacks_bb<BISHOP>(s, occupied), attacks_bb<ROOK>(s, occupied)};
#endif
}"""
    new_both = """inline std::pair<Bitboard, Bitboard> both_attacks_bb(Square s, Bitboard occupied) {
#ifdef USE_DUAL_HYPERBOLA_QUINT
    return dual_magic(s).both_attacks_bb(occupied);
#elif defined(USE_WASM_SIMD_HYPERBOLA)
    return wasm_magic(s).both_attacks_bb(occupied);
#else
    return {attacks_bb<BISHOP>(s, occupied), attacks_bb<ROOK>(s, occupied)};
#endif
}"""
    assert old_both in th
    th = th.replace(old_both, new_both, 1)
    ph.write_text(th)

    pc = src_dir / "attacks.cpp"
    tc = pc.read_text()
    tc = tc.replace("#ifndef USE_DUAL_HYPERBOLA_QUINT", "#if !defined(USE_DUAL_HYPERBOLA_QUINT) && !defined(USE_WASM_SIMD_HYPERBOLA)")
    wasm_cpp = """#elif defined(USE_WASM_SIMD_HYPERBOLA)

alignas(64) constexpr auto RankAttacks = []() {
    std::array<std::array<u8, 64>, FILE_NB> table{};
    for (int file = 0; file < 8; ++file)
        for (int occ6 = 0; occ6 < 64; ++occ6)
            table[file][occ6] = u8(sliding_attack(ROOK, Square(file), occ6 << 1));
    return table;
}();

static constexpr auto make_wasm_magics() {
    std::array<WasmMagic, SQUARE_NB> magics{};
    for (Square s = SQ_A1; s <= SQ_H8; ++s)
    {
        WasmMagic& m        = magics[s];
        m.maskDiag          = line_mask(s, NORTH_EAST, SOUTH_WEST);
        m.maskAntidiag      = line_mask(s, NORTH_WEST, SOUTH_EAST);
        m.r0                = square_bb(s) * 2;
        m.r1                = m.r0;
        m.rr0               = square_bb(Square(63 - int(s))) * 2;
        m.rr1               = m.rr0;
        m.maskFile          = line_mask(s, NORTH, SOUTH);
        m.rankAttacksLookup = RankAttacks[int(file_of(s))].data();
        m.shift             = 8 * int(rank_of(s));
    }
    return magics;
}

alignas(64) extern constexpr std::array<WasmMagic, SQUARE_NB> WasmMagics = make_wasm_magics();

#else"""
    tc = tc.replace("#else\n\nnamespace {\nvoid init_magics(PieceType pt", wasm_cpp + "\n\nnamespace {\nvoid init_magics(PieceType pt", 1)
    tc = tc.replace("#elif !defined(USE_DUAL_HYPERBOLA_QUINT)", "#elif !defined(USE_DUAL_HYPERBOLA_QUINT) && !defined(USE_WASM_SIMD_HYPERBOLA)")
    pc.write_text(tc)


def apply_fast_startup_v2_opt(src_dir: Path):
    """
    In addition to fast_startup, eliminate 2x redundant 98.5MB Network copies inside
    LazyNumaReplicatedSystemWide::modify_and_replicate on WASM (single NUMA node, no OS shm).
    Saves ~100ms startup and ~200MB peak RAM!
    """
    apply_fast_startup_opt(src_dir)
    pn = src_dir / "numa.h"
    tn = pn.read_text()
    old = """    template<typename FuncT>
    void modify_and_replicate(FuncT&& f) {
        auto source = std::make_unique<T>(*instances[0]);
        std::forward<FuncT>(f)(*source);
        prepare_replicate_from(std::move(source));
    }"""
    new = """    template<typename FuncT>
    void modify_and_replicate(FuncT&& f) {
#ifdef __wasm__
        if (instances.size() == 1 && instances[0] != nullptr)
        {
            std::forward<FuncT>(f)(const_cast<T&>(*instances[0]));
            return;
        }
#endif
        auto source = std::make_unique<T>(*instances[0]);
        std::forward<FuncT>(f)(*source);
        prepare_replicate_from(std::move(source));
    }"""
    assert old in tn, "numa.h modify_and_replicate anchor missing"
    pn.write_text(tn.replace(old, new, 1))


def apply_sloppy_u64_opt(src_dir: Path):
    """
    Fix RelaxedAtomic<u64> on wasm32: Stockfish checks `sizeof(T) > sizeof(usize)` where
    sizeof(usize) == 4 on wasm32, forcing Worker::nodes++ to emit `i64.atomic.store`
    (which compiles to a LOCKed `xchg` memory barrier on EVERY SINGLE NODE in MT mode!).
    Allowing 64-bit non-atomic relaxed access for single-writer stats (nodes/tbHits/bestMoveChanges)
    eliminates millions of LOCK barriers/sec in MT builds with zero strength impact.
    """
    p = src_dir / "misc.h"
    txt = p.read_text()
    old = """#ifdef USE_SLOPPY_ATOMICS
      !std::atomic<T>::is_always_lock_free || sizeof(T) > sizeof(usize);"""
    new = """#ifdef USE_SLOPPY_ATOMICS
      !std::atomic<T>::is_always_lock_free || sizeof(T) > sizeof(u64);"""
    assert old in txt, "misc.h RelaxedAtomic anchor missing"
    p.write_text(txt.replace(old, new, 1))


def apply_tt_inline_opt(src_dir: Path):
    """
    Inline TranspositionTable::probe() & first_entry() directly in tt.h (with pow2 fast path)
    to eliminate the 20+ byte std::tuple sret stack round-trip on every single search node!
    Replaces tt_pow2 when enabled.
    """
    # Check tt.h & tt.cpp: move TTEntry/Cluster/probe/first_entry into tt.h cleanly
    ph = src_dir / "tt.h"
    th = ph.read_text()
    pc = src_dir / "tt.cpp"
    tc = pc.read_text()

    # Add sf_always_inline probe_fast / keep probe inline by defining TTEntry & Cluster in tt.h
    old_fwd = """struct TTEntry;
struct Cluster;"""
    new_defs = """static constexpr u8 TT_GENERATION_BITS = 5;
static constexpr u8 TT_GENERATION_MASK = (1 << TT_GENERATION_BITS) - 1;
static constexpr u8 TT_BOUND_SHIFT     = TT_GENERATION_BITS;
static constexpr u8 TT_BOUND_MASK      = 0b11 << TT_BOUND_SHIFT;
static constexpr u8 TT_PV_SHIFT        = TT_BOUND_SHIFT + 2;
static constexpr u8 TT_PV_MASK         = 1 << TT_PV_SHIFT;

struct TTEntry {
    TTData read() const {
        return TTData{Move(move16),
                      Value(value16),
                      Value(eval16),
                      Depth(DEPTH_NONE + depth8),
                      Bound((genBound8 & TT_BOUND_MASK) >> TT_BOUND_SHIFT),
                      bool(genBound8 & TT_PV_MASK)};
    }
    bool is_occupied() const { return bool(depth8); }
    void save(Key k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, u8 curr_generation);
    u8   relative_age(const u8 curr_generation) const {
        return (curr_generation - genBound8) & TT_GENERATION_MASK;
    }

   private:
    friend class TranspositionTable;
    friend struct TTWriter;

    RelaxedAtomic<u16>  key16;
    RelaxedAtomic<u8>   depth8;
    RelaxedAtomic<u8>   genBound8;
    RelaxedAtomic<Move> move16;
    RelaxedAtomic<i16>  value16;
    RelaxedAtomic<i16>  eval16;
};

static constexpr int TT_ClusterSize = 3;

struct Cluster {
    TTEntry entry[TT_ClusterSize];
    char    padding[2];
};

static_assert(sizeof(Cluster) == 32, "Suboptimal Cluster size");"""
    assert old_fwd in th, "tt.h fwd anchor missing"
    # TTEntry::read() uses TTData, so put TTEntry/Cluster AFTER TTWriter!
    th = th.replace(old_fwd, "struct TTEntry;\nstruct Cluster;", 1)

    old_writer_ctor = """    TTWriter(TTEntry* tte);
};"""
    new_writer_ctor = """    TTWriter(TTEntry* tte) : entry(tte) {}
};

""" + new_defs
    assert old_writer_ctor in th, "tt.h TTWriter anchor missing"
    th = th.replace(old_writer_ctor, new_writer_ctor, 1)

    old_methods = """    std::tuple<bool, TTData, TTWriter> probe(const Key key) const;

    // The hash function; its only external use is memory prefetching
    TTEntry* first_entry(const Key key) const;

   private:
    friend struct TTEntry;

    usize    clusterCount;
    Cluster* table = nullptr;

    u8 generation8 = 0;"""

    new_methods = """    sf_always_inline TTEntry* first_entry(const Key key) const {
        const usize idx = __builtin_expect(clusterShift != 0, 1)
                            ? usize(key >> clusterShift)
                            : mul_hi64(key, clusterCount);
        return &table[idx].entry[0];
    }

    sf_always_inline std::tuple<bool, TTData, TTWriter> probe(const Key key) const {
        TTEntry* const tte   = first_entry(key);
        const u16      key16 = u16(key);

        for (int i = 0; i < TT_ClusterSize; ++i)
            if (tte[i].key16 == key16)
                return {tte[i].is_occupied(), tte[i].read(), TTWriter(&tte[i])};

        TTEntry* replace = tte;
        for (int i = 1; i < TT_ClusterSize; ++i)
            if (replace->depth8 - 8 * replace->relative_age(generation8)
                > tte[i].depth8 - 8 * tte[i].relative_age(generation8))
                replace = &tte[i];

        return {false, TTData{Move::none(), VALUE_NONE, VALUE_NONE, DEPTH_NONE, BOUND_NONE, false},
                TTWriter(replace)};
    }

   private:
    friend struct TTEntry;

    usize    clusterCount = 0;
    u32      clusterShift = 0;
    Cluster* table        = nullptr;

    u8 generation8 = 0;"""
    assert old_methods in th, "tt.h methods anchor missing"
    ph.write_text(th.replace(old_methods, new_methods, 1))

    # Update tt.cpp: remove duplicate TTEntry/Cluster/TTWriter::TTWriter/relative_age/probe/first_entry definitions and set clusterShift in resize()
    old_struct_block = """struct TTEntry {

    // Extract data from the TT entry. We have to convert TT internal bitfields
    // to external types.
    TTData read() const {
        return TTData{Move(move16),
                      Value(value16),
                      Value(eval16),
                      Depth(DEPTH_NONE + depth8),
                      Bound((genBound8 & BOUND_MASK) >> BOUND_SHIFT),
                      bool(genBound8 & PV_MASK)};
    }

    // Check if the TT entry is occupied
    bool is_occupied() const { return bool(depth8); };

    // Insert data in the TT entry
    void save(Key k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, u8 curr_generation);

    // Return TT entry age
    u8 relative_age(const u8 curr_generation) const;

   private:
    friend class TranspositionTable;
    friend struct TTWriter;

    RelaxedAtomic<u16>  key16;
    RelaxedAtomic<u8>   depth8;
    RelaxedAtomic<u8>   genBound8;
    RelaxedAtomic<Move> move16;
    RelaxedAtomic<i16>  value16;
    RelaxedAtomic<i16>  eval16;
};"""
    assert old_struct_block in tc, "tt.cpp TTEntry anchor missing"
    tc = tc.replace(old_struct_block, "// TTEntry defined in tt.h", 1)

    old_age_writer = """u8 TTEntry::relative_age(const u8 curr_generation) const {
    return (curr_generation - genBound8) & GENERATION_MASK;
}


// TTWriter is but a very thin wrapper around the TTEntry pointer
TTWriter::TTWriter(TTEntry* tte) :
    entry(tte) {}"""
    assert old_age_writer in tc, "tt.cpp relative_age/TTWriter anchor missing"
    tc = tc.replace(old_age_writer, "// relative_age & TTWriter ctor defined in tt.h", 1)

    old_cluster = """struct Cluster {
    TTEntry entry[ClusterSize];
    char    padding[2];  // Pad to 32 bytes
};

static_assert(sizeof(Cluster) == 32, "Suboptimal Cluster size");"""
    assert old_cluster in tc, "tt.cpp Cluster anchor missing"
    tc = tc.replace(old_cluster, "// Cluster defined in tt.h", 1)

    old_resize = "    clusterCount  = mbSize * 1024 * 1024 / sizeof(Cluster);"
    new_resize = """    clusterCount  = mbSize * 1024 * 1024 / sizeof(Cluster);
    const bool pow2 = clusterCount > 0 && (clusterCount & (clusterCount - 1)) == 0;
    clusterShift  = pow2 ? (64u - u32(__builtin_ctzll(u64(clusterCount)))) : 0u;"""
    assert old_resize in tc, "tt.cpp resize anchor missing"
    tc = tc.replace(old_resize, new_resize, 1)

    old_probe = """std::tuple<bool, TTData, TTWriter> TranspositionTable::probe(const Key key) const {

    TTEntry* const tte   = first_entry(key);
    const u16      key16 = u16(key);  // Use the low 16 bits as key inside the cluster

    for (int i = 0; i < ClusterSize; ++i)
        if (tte[i].key16 == key16)
            // This gap is the main place for read races.
            // After `read()` completes that copy is final, but may be self-inconsistent.
            return {tte[i].is_occupied(), tte[i].read(), TTWriter(&tte[i])};

    // Find an entry to be replaced according to the replacement strategy
    TTEntry* replace = tte;
    for (int i = 1; i < ClusterSize; ++i)
        if (replace->depth8 - 8 * replace->relative_age(generation8)
            > tte[i].depth8 - 8 * tte[i].relative_age(generation8))
            replace = &tte[i];

    return {false, TTData{Move::none(), VALUE_NONE, VALUE_NONE, DEPTH_NONE, BOUND_NONE, false},
            TTWriter(replace)};
}


// The hash function; its only external use is memory prefetching
TTEntry* TranspositionTable::first_entry(const Key key) const {
    return &table[mul_hi64(key, clusterCount)].entry[0];
}"""
    assert old_probe in tc, "tt.cpp probe anchor missing"
    tc = tc.replace(old_probe, "// probe & first_entry defined inline in tt.h", 1)
    pc.write_text(tc)


def apply_icache_opt(src_dir: Path):
    """
    De-bloat hot TurboFan functions that exceed the 64KB L1 instruction cache:
      - evaluate_side (106KB!) -> outline cold/warm helpers (refresh_cache, hybrid, backward_update_incremental)
      - Worker::search (81KB!) -> outline update_all_stats
      - MovePicker::next_move (49KB!) -> outline partial_insertion_sort & score<EVASIONS>
    """
    # 1) nnue_accumulator.cpp: noinline + cold on refresh_cache, hybrid, backward_update_incremental
    pa = src_dir / "nnue" / "nnue_accumulator.cpp"
    ta = pa.read_text()
    for sig, repl in [
        (
            "void update_accumulator_refresh_cache(",
            "__attribute__((noinline, cold))\nvoid update_accumulator_refresh_cache(",
        ),
        (
            "void update_accumulator_hybrid(",
            "__attribute__((noinline, cold))\nvoid update_accumulator_hybrid(",
        ),
        (
            "void AccumulatorStack::backward_update_incremental(",
            "__attribute__((noinline, cold))\nvoid AccumulatorStack::backward_update_incremental(",
        ),
    ]:
        # Only mark the definitions (second occurrence if declared in anonymous namespace)
        if repl not in ta and sig in ta:
            idx = ta.rfind(sig)
            ta = ta[:idx] + repl + ta[idx + len(sig):]
    pa.write_text(ta)

    # 2) search.cpp: noinline update_all_stats (cold relative to per-node search loop)
    ps = src_dir / "search.cpp"
    ts = ps.read_text()
    old_uas = "\nvoid update_all_stats(const Position& pos,"
    new_uas = "\n__attribute__((noinline))\nvoid update_all_stats(const Position& pos,"
    if old_uas in ts and new_uas not in ts:
        idx = ts.rfind(old_uas)
        ts = ts[:idx] + new_uas + ts[idx + len(old_uas):]
        ps.write_text(ts)

    # 3) movepick.cpp: noinline partial_insertion_sort
    pm = src_dir / "movepick.cpp"
    tm = pm.read_text()
    old_pis = "void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {"
    new_pis = "__attribute__((noinline))\nvoid partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {"
    if old_pis in tm and new_pis not in tm:
        pm.write_text(tm.replace(old_pis, new_pis, 1))


def apply_acc_v3_opt(src_dir: Path, variant: str):
    """
    Next-gen apply_combined experiments (#1 hotspot, ~28.3% CPU):
      - acc_v3_v128: tile-major using v128.load + i16x8.extend_low/high (eliminates V8 load8x8 leaq overhead & halves load count)
      - acc_v3_stream4: zero-stack-array 4-threat row-batched streaming across L1-resident toAcc (4 contiguous HW-prefetched streams)
      - acc_v3_stream4_v128: row-batched 4-threat streaming with v128.load + extend_low/high
      - acc_v3_tile12: 12-register tile (96 i16 = 192B/iter -> 11 outer iters instead of 16, zero XMM spills!)
    Applies on top of acc_v2 (or standalone if acc_v2 wasn't applied).
    """
    p = src_dir / "nnue" / "nnue_accumulator.cpp"
    txt = p.read_text()

    if "apply_thr4" not in txt:
        apply_acc_v2_opt(src_dir, rowbatch=False, unswitch=False)
        txt = p.read_text()

    if variant == "acc_v3_v128":
        old_helpers = """template<int sign>
sf_always_inline void apply_thr1(Tile& acc, const i8* RESTRICT r0) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t w = wasm_i16x8_load8x8(r0 + k * 8);
        if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], w);
        else                      acc[k] = wasm_i16x8_sub(acc[k], w);
    }
}

template<int sign>
sf_always_inline void apply_thr2(Tile& acc, const i8* RESTRICT r0, const i8* RESTRICT r1) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t s = wasm_i16x8_add(wasm_i16x8_load8x8(r0 + k * 8), wasm_i16x8_load8x8(r1 + k * 8));
        if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], s);
        else                      acc[k] = wasm_i16x8_sub(acc[k], s);
    }
}

template<int sign>
sf_always_inline void apply_thr4(Tile& acc, const i8* RESTRICT r0, const i8* RESTRICT r1,
                                 const i8* RESTRICT r2, const i8* RESTRICT r3) {
    for (IndexType k = 0; k < Tiling::NumRegs; ++k) {
        v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(r0 + k * 8), wasm_i16x8_load8x8(r1 + k * 8));
        v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(r2 + k * 8), wasm_i16x8_load8x8(r3 + k * 8));
        v128_t s   = wasm_i16x8_add(s01, s23);
        if constexpr (sign == +1) acc[k] = wasm_i16x8_add(acc[k], s);
        else                      acc[k] = wasm_i16x8_sub(acc[k], s);
    }
}"""
        new_helpers = """template<int sign>
sf_always_inline void apply_thr1(Tile& acc, const i8* RESTRICT r0) {
    for (IndexType k = 0; k < Tiling::NumRegs; k += 2) {
        v128_t v0 = wasm_v128_load(r0 + k * 8);
        if constexpr (sign == +1) {
            acc[k]     = wasm_i16x8_add(acc[k],     wasm_i16x8_extend_low_i8x16(v0));
            acc[k + 1] = wasm_i16x8_add(acc[k + 1], wasm_i16x8_extend_high_i8x16(v0));
        } else {
            acc[k]     = wasm_i16x8_sub(acc[k],     wasm_i16x8_extend_low_i8x16(v0));
            acc[k + 1] = wasm_i16x8_sub(acc[k + 1], wasm_i16x8_extend_high_i8x16(v0));
        }
    }
}

template<int sign>
sf_always_inline void apply_thr2(Tile& acc, const i8* RESTRICT r0, const i8* RESTRICT r1) {
    for (IndexType k = 0; k < Tiling::NumRegs; k += 2) {
        v128_t v0 = wasm_v128_load(r0 + k * 8);
        v128_t v1 = wasm_v128_load(r1 + k * 8);
        v128_t lo = wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v0), wasm_i16x8_extend_low_i8x16(v1));
        v128_t hi = wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v0), wasm_i16x8_extend_high_i8x16(v1));
        if constexpr (sign == +1) {
            acc[k]     = wasm_i16x8_add(acc[k],     lo);
            acc[k + 1] = wasm_i16x8_add(acc[k + 1], hi);
        } else {
            acc[k]     = wasm_i16x8_sub(acc[k],     lo);
            acc[k + 1] = wasm_i16x8_sub(acc[k + 1], hi);
        }
    }
}

template<int sign>
sf_always_inline void apply_thr4(Tile& acc, const i8* RESTRICT r0, const i8* RESTRICT r1,
                                 const i8* RESTRICT r2, const i8* RESTRICT r3) {
    for (IndexType k = 0; k < Tiling::NumRegs; k += 2) {
        v128_t v0 = wasm_v128_load(r0 + k * 8);
        v128_t v1 = wasm_v128_load(r1 + k * 8);
        v128_t v2 = wasm_v128_load(r2 + k * 8);
        v128_t v3 = wasm_v128_load(r3 + k * 8);
        v128_t lo = wasm_i16x8_add(
            wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v0), wasm_i16x8_extend_low_i8x16(v1)),
            wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v2), wasm_i16x8_extend_low_i8x16(v3)));
        v128_t hi = wasm_i16x8_add(
            wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v0), wasm_i16x8_extend_high_i8x16(v1)),
            wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v2), wasm_i16x8_extend_high_i8x16(v3)));
        if constexpr (sign == +1) {
            acc[k]     = wasm_i16x8_add(acc[k],     lo);
            acc[k + 1] = wasm_i16x8_add(acc[k + 1], hi);
        } else {
            acc[k]     = wasm_i16x8_sub(acc[k],     lo);
            acc[k + 1] = wasm_i16x8_sub(acc[k + 1], hi);
        }
    }
}"""
        assert old_helpers in txt, "acc_v3_v128 helpers anchor missing"
        p.write_text(txt.replace(old_helpers, new_helpers, 1))
        return

    if variant in ("acc_v3_stream4", "acc_v3_stream4_v128"):
        use_v128 = variant == "acc_v3_stream4_v128"
        old_start = """    const i8* RESTRICT thrBase = featureTransformer.threatAndPpWeights.data();
    const int nThrRem = thrRemoved.ssize();
    const int nThrAdd = thrAdded.ssize();
    const i8* thrRemPtrs[256];
    const i8* thrAddPtrs[256];
    for (int i = 0; i < nThrRem; ++i)
        thrRemPtrs[i] = thrBase + usize(thrRemoved[i]) * Dimensions;
    for (int i = 0; i < nThrAdd; ++i)
        thrAddPtrs[i] = thrBase + usize(thrAdded[i]) * Dimensions;

    Tile acc;
    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
        const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
        const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);

        if (hasPsqRem1) {
            const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
        }
        if (hasPsqAdd1) {
            const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_add(acc[k], a1[k]);
        }

        apply_thr_list<-1>(acc, thrRemPtrs, nThrRem, j);
        apply_thr_list<+1>(acc, thrAddPtrs, nThrAdd, j);

        vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            dst[k] = acc[k];
    }"""
        if use_v128:
            stream_4 = """            for (IndexType j = 0; j < Dimensions; j += 64) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (int k = 0; k < 8; k += 2) {
                    v128_t v0 = wasm_v128_load(p0 + j + k * 8);
                    v128_t v1 = wasm_v128_load(p1 + j + k * 8);
                    v128_t v2 = wasm_v128_load(p2 + j + k * 8);
                    v128_t v3 = wasm_v128_load(p3 + j + k * 8);
                    v128_t lo = wasm_i16x8_add(
                        wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v0), wasm_i16x8_extend_low_i8x16(v1)),
                        wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v2), wasm_i16x8_extend_low_i8x16(v3)));
                    v128_t hi = wasm_i16x8_add(
                        wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v0), wasm_i16x8_extend_high_i8x16(v1)),
                        wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v2), wasm_i16x8_extend_high_i8x16(v3)));
                    dst[k]     = OP(dst[k], lo);
                    dst[k + 1] = OP(dst[k + 1], hi);
                }
            }"""
            stream_2 = """            for (IndexType j = 0; j < Dimensions; j += 64) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (int k = 0; k < 8; k += 2) {
                    v128_t v0 = wasm_v128_load(p0 + j + k * 8);
                    v128_t v1 = wasm_v128_load(p1 + j + k * 8);
                    dst[k]     = OP(dst[k],     wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v0),  wasm_i16x8_extend_low_i8x16(v1)));
                    dst[k + 1] = OP(dst[k + 1], wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v0), wasm_i16x8_extend_high_i8x16(v1)));
                }
            }"""
            stream_1 = """            for (IndexType j = 0; j < Dimensions; j += 64) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (int k = 0; k < 8; k += 2) {
                    v128_t v0 = wasm_v128_load(p0 + j + k * 8);
                    dst[k]     = OP(dst[k],     wasm_i16x8_extend_low_i8x16(v0));
                    dst[k + 1] = OP(dst[k + 1], wasm_i16x8_extend_high_i8x16(v0));
                }
            }"""
        else:
            stream_4 = """            for (IndexType j = 0; j < Dimensions; j += 64) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (int k = 0; k < 8; ++k) {
                    v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(p0 + j + k * 8), wasm_i16x8_load8x8(p1 + j + k * 8));
                    v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(p2 + j + k * 8), wasm_i16x8_load8x8(p3 + j + k * 8));
                    dst[k] = OP(dst[k], wasm_i16x8_add(s01, s23));
                }
            }"""
            stream_2 = """            for (IndexType j = 0; j < Dimensions; j += 64) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (int k = 0; k < 8; ++k) {
                    v128_t s = wasm_i16x8_add(wasm_i16x8_load8x8(p0 + j + k * 8), wasm_i16x8_load8x8(p1 + j + k * 8));
                    dst[k] = OP(dst[k], s);
                }
            }"""
            stream_1 = """            for (IndexType j = 0; j < Dimensions; j += 64) {
                vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
                for (int k = 0; k < 8; ++k) {
                    dst[k] = OP(dst[k], wasm_i16x8_load8x8(p0 + j + k * 8));
                }
            }"""

        new_start = f"""    const i8* RESTRICT thrBase = featureTransformer.threatAndPpWeights.data();
    const int nThrRem = thrRemoved.ssize();
    const int nThrAdd = thrAdded.ssize();

    // Pass 1: PSQ update (unswitched for the 4 common PSQ combinations, zero stack array!)
    if (!hasPsqRem1 && !hasPsqAdd1) {{
        for (IndexType j = 0; j < Dimensions; j += 64) {{
            const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
            const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
            const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
            vec_t* RESTRICT       dst = reinterpret_cast<vec_t*>(toAccPtr + j);
            for (int k = 0; k < 8; ++k)
                dst[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);
        }}
    }} else if (hasPsqRem1 && !hasPsqAdd1) {{
        for (IndexType j = 0; j < Dimensions; j += 64) {{
            const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
            const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
            const vec_t* RESTRICT r1  = reinterpret_cast<const vec_t*>(psqRem1 + j);
            const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
            vec_t* RESTRICT       dst = reinterpret_cast<vec_t*>(toAccPtr + j);
            for (int k = 0; k < 8; ++k)
                dst[k] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k], r0[k]), r1[k]), a0[k]);
        }}
    }} else {{
        for (IndexType j = 0; j < Dimensions; j += 64) {{
            const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
            const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
            const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
            vec_t* RESTRICT       dst = reinterpret_cast<vec_t*>(toAccPtr + j);
            for (int k = 0; k < 8; ++k) {{
                v128_t acc = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);
                if (hasPsqRem1) acc = wasm_i16x8_sub(acc, reinterpret_cast<const vec_t*>(psqRem1 + j)[k]);
                if (hasPsqAdd1) acc = wasm_i16x8_add(acc, reinterpret_cast<const vec_t*>(psqAdd1 + j)[k]);
                dst[k] = acc;
            }}
        }}
    }}

    // Pass 2: Stream 4 contiguous 1KB threat rows at a time into L1-resident toAcc
    {{
        int i = 0;
        for (; i + 3 < nThrRem; i += 4) {{
            const i8* RESTRICT p0 = thrBase + usize(thrRemoved[i + 0]) * Dimensions;
            const i8* RESTRICT p1 = thrBase + usize(thrRemoved[i + 1]) * Dimensions;
            const i8* RESTRICT p2 = thrBase + usize(thrRemoved[i + 2]) * Dimensions;
            const i8* RESTRICT p3 = thrBase + usize(thrRemoved[i + 3]) * Dimensions;
{stream_4.replace('OP', 'wasm_i16x8_sub')}
        }}
        if (i + 1 < nThrRem) {{
            const i8* RESTRICT p0 = thrBase + usize(thrRemoved[i + 0]) * Dimensions;
            const i8* RESTRICT p1 = thrBase + usize(thrRemoved[i + 1]) * Dimensions;
{stream_2.replace('OP', 'wasm_i16x8_sub')}
            i += 2;
        }}
        if (i < nThrRem) {{
            const i8* RESTRICT p0 = thrBase + usize(thrRemoved[i]) * Dimensions;
{stream_1.replace('OP', 'wasm_i16x8_sub')}
        }}
    }}
    {{
        int i = 0;
        for (; i + 3 < nThrAdd; i += 4) {{
            const i8* RESTRICT p0 = thrBase + usize(thrAdded[i + 0]) * Dimensions;
            const i8* RESTRICT p1 = thrBase + usize(thrAdded[i + 1]) * Dimensions;
            const i8* RESTRICT p2 = thrBase + usize(thrAdded[i + 2]) * Dimensions;
            const i8* RESTRICT p3 = thrBase + usize(thrAdded[i + 3]) * Dimensions;
{stream_4.replace('OP', 'wasm_i16x8_add')}
        }}
        if (i + 1 < nThrAdd) {{
            const i8* RESTRICT p0 = thrBase + usize(thrAdded[i + 0]) * Dimensions;
            const i8* RESTRICT p1 = thrBase + usize(thrAdded[i + 1]) * Dimensions;
{stream_2.replace('OP', 'wasm_i16x8_add')}
            i += 2;
        }}
        if (i < nThrAdd) {{
            const i8* RESTRICT p0 = thrBase + usize(thrAdded[i]) * Dimensions;
{stream_1.replace('OP', 'wasm_i16x8_add')}
        }}
    }}"""
        assert old_start in txt, "acc_v3_stream4 anchor missing"
        p.write_text(txt.replace(old_start, new_start, 1))
        return

    if variant == "acc_v3_tile12":
        # 12-register tile (96 i16 = 192B per iter: 10 iters of 96 + 1 tail iter of 64 = 11 iters vs 16!)
        old_loop = """    Tile acc;
    for (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
        const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
        const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);

        if (hasPsqRem1) {
            const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
        }
        if (hasPsqAdd1) {
            const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = wasm_i16x8_add(acc[k], a1[k]);
        }

        apply_thr_list<-1>(acc, thrRemPtrs, nThrRem, j);
        apply_thr_list<+1>(acc, thrAddPtrs, nThrAdd, j);

        vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            dst[k] = acc[k];
    }"""
        new_loop = """    auto run_tile_12 = [&](IndexType j) {
        constexpr int NRegs = 12;
        v128_t acc[NRegs];
        const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
        const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
        const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
        for (int k = 0; k < NRegs; ++k)
            acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);
        if (hasPsqRem1) {
            const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
            for (int k = 0; k < NRegs; ++k) acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
        }
        if (hasPsqAdd1) {
            const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
            for (int k = 0; k < NRegs; ++k) acc[k] = wasm_i16x8_add(acc[k], a1[k]);
        }
        {
            int i = 0;
            for (; i + 3 < nThrRem; i += 4) {
                const i8* RESTRICT p0 = thrRemPtrs[i + 0] + j;
                const i8* RESTRICT p1 = thrRemPtrs[i + 1] + j;
                const i8* RESTRICT p2 = thrRemPtrs[i + 2] + j;
                const i8* RESTRICT p3 = thrRemPtrs[i + 3] + j;
                for (int k = 0; k < NRegs; ++k) {
                    v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(p0 + k * 8), wasm_i16x8_load8x8(p1 + k * 8));
                    v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(p2 + k * 8), wasm_i16x8_load8x8(p3 + k * 8));
                    acc[k] = wasm_i16x8_sub(acc[k], wasm_i16x8_add(s01, s23));
                }
            }
            for (; i < nThrRem; ++i) {
                const i8* RESTRICT p0 = thrRemPtrs[i] + j;
                for (int k = 0; k < NRegs; ++k)
                    acc[k] = wasm_i16x8_sub(acc[k], wasm_i16x8_load8x8(p0 + k * 8));
            }
        }
        {
            int i = 0;
            for (; i + 3 < nThrAdd; i += 4) {
                const i8* RESTRICT p0 = thrAddPtrs[i + 0] + j;
                const i8* RESTRICT p1 = thrAddPtrs[i + 1] + j;
                const i8* RESTRICT p2 = thrAddPtrs[i + 2] + j;
                const i8* RESTRICT p3 = thrAddPtrs[i + 3] + j;
                for (int k = 0; k < NRegs; ++k) {
                    v128_t s01 = wasm_i16x8_add(wasm_i16x8_load8x8(p0 + k * 8), wasm_i16x8_load8x8(p1 + k * 8));
                    v128_t s23 = wasm_i16x8_add(wasm_i16x8_load8x8(p2 + k * 8), wasm_i16x8_load8x8(p3 + k * 8));
                    acc[k] = wasm_i16x8_add(acc[k], wasm_i16x8_add(s01, s23));
                }
            }
            for (; i < nThrAdd; ++i) {
                const i8* RESTRICT p0 = thrAddPtrs[i] + j;
                for (int k = 0; k < NRegs; ++k)
                    acc[k] = wasm_i16x8_add(acc[k], wasm_i16x8_load8x8(p0 + k * 8));
            }
        }
        vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
        for (int k = 0; k < NRegs; ++k) dst[k] = acc[k];
    };
    for (IndexType j = 0; j < 960; j += 96)
        run_tile_12(j);
    {
        const IndexType j = 960;
        Tile acc;
        const vec_t* RESTRICT src = reinterpret_cast<const vec_t*>(fromAccPtr + j);
        const vec_t* RESTRICT r0  = reinterpret_cast<const vec_t*>(psqRem0 + j);
        const vec_t* RESTRICT a0  = reinterpret_cast<const vec_t*>(psqAdd0 + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = wasm_i16x8_add(wasm_i16x8_sub(src[k], r0[k]), a0[k]);
        if (hasPsqRem1) {
            const vec_t* RESTRICT r1 = reinterpret_cast<const vec_t*>(psqRem1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k) acc[k] = wasm_i16x8_sub(acc[k], r1[k]);
        }
        if (hasPsqAdd1) {
            const vec_t* RESTRICT a1 = reinterpret_cast<const vec_t*>(psqAdd1 + j);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k) acc[k] = wasm_i16x8_add(acc[k], a1[k]);
        }
        apply_thr_list<-1>(acc, thrRemPtrs, nThrRem, j);
        apply_thr_list<+1>(acc, thrAddPtrs, nThrAdd, j);
        vec_t* RESTRICT dst = reinterpret_cast<vec_t*>(toAccPtr + j);
        for (IndexType k = 0; k < Tiling::NumRegs; ++k) dst[k] = acc[k];
    }"""
        assert old_loop in txt, "acc_v3_tile12 anchor missing"
        p.write_text(txt.replace(old_loop, new_loop, 1))


def apply_nnue_v3_opt(src_dir: Path):
    """
    NNUE forward pass v3:
      1) Native wasm_v128_load32_splat (single vpbroadcastd instruction!) in fc_0 & fc_1
      2) 4x unrolled while(bits) in fc_0 for Relaxed SIMD (32 straight vpdpbusd per loop iter, 2x less branch overhead)
    """
    # 1) fc_0
    p = src_dir / "nnue" / "layers" / "affine_transform_sparse_input.h"
    txt = p.read_text()
    if "#include <wasm_simd128.h>" not in txt:
        txt = txt.replace('#include "../simd.h"', '#include "../simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif', 1)

    old_vl = """    #else
        #define vec_load_32(a) vec_set_32(load_as<i32>(a))
    #endif"""
    new_vl = """    #elif defined(__wasm_simd128__)
        #define vec_load_32(a) wasm_v128_load32_splat(a)
    #else
        #define vec_load_32(a) vec_set_32(load_as<i32>(a))
    #endif"""
    assert old_vl in txt, "fc0 vec_load_32 anchor missing"
    txt = txt.replace(old_vl, new_vl, 1)

    # 4x unrolled while(bits) when __wasm_relaxed_simd__
    old_loop = """            while (bits)
            {
                isize i0 = pop_lsb(bits);
                const invec_t in0 = vec_load_32(base_addr + i0 * sizeof(i32));
                const auto col0 =
                  reinterpret_cast<const invec_t*>(&weights_base[i0 * OutputDimensions * ChunkSize]);

                if (bits)
                {
                    isize i1 = pop_lsb(bits);
                    const invec_t in1 = vec_load_32(base_addr + i1 * sizeof(i32));
                    const auto col1 =
                      reinterpret_cast<const invec_t*>(&weights_base[i1 * OutputDimensions * ChunkSize]);

                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in1, col1[l]);
                }
                else
                {
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    break;
                }
            }"""
    new_loop = """#if defined(__wasm_relaxed_simd__)
            while (bits)
            {
                const isize   i0   = pop_lsb(bits);
                const invec_t in0  = vec_load_32(base_addr + i0 * sizeof(i32));
                const auto    col0 = reinterpret_cast<const invec_t*>(&weights_base[i0 * OutputDimensions * ChunkSize]);
                for (IndexType l = 0; l < NumAccums; ++l)
                    vec_add_dpbusd_32(acc[l], in0, col0[l]);
                if (!bits) break;

                const isize   i1   = pop_lsb(bits);
                const invec_t in1  = vec_load_32(base_addr + i1 * sizeof(i32));
                const auto    col1 = reinterpret_cast<const invec_t*>(&weights_base[i1 * OutputDimensions * ChunkSize]);
                for (IndexType l = 0; l < NumAccums; ++l)
                    vec_add_dpbusd_32(acc[l], in1, col1[l]);
                if (!bits) break;

                const isize   i2   = pop_lsb(bits);
                const invec_t in2  = vec_load_32(base_addr + i2 * sizeof(i32));
                const auto    col2 = reinterpret_cast<const invec_t*>(&weights_base[i2 * OutputDimensions * ChunkSize]);
                for (IndexType l = 0; l < NumAccums; ++l)
                    vec_add_dpbusd_32(acc[l], in2, col2[l]);
                if (!bits) break;

                const isize   i3   = pop_lsb(bits);
                const invec_t in3  = vec_load_32(base_addr + i3 * sizeof(i32));
                const auto    col3 = reinterpret_cast<const invec_t*>(&weights_base[i3 * OutputDimensions * ChunkSize]);
                for (IndexType l = 0; l < NumAccums; ++l)
                    vec_add_dpbusd_32(acc[l], in3, col3[l]);
            }
#else
            while (bits)
            {
                isize i0 = pop_lsb(bits);
                const invec_t in0 = vec_load_32(base_addr + i0 * sizeof(i32));
                const auto col0 =
                  reinterpret_cast<const invec_t*>(&weights_base[i0 * OutputDimensions * ChunkSize]);

                if (bits)
                {
                    isize i1 = pop_lsb(bits);
                    const invec_t in1 = vec_load_32(base_addr + i1 * sizeof(i32));
                    const auto col1 =
                      reinterpret_cast<const invec_t*>(&weights_base[i1 * OutputDimensions * ChunkSize]);

                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in1, col1[l]);
                }
                else
                {
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    break;
                }
            }
#endif"""
    if old_loop in txt:
        txt = txt.replace(old_loop, new_loop, 1)
    p.write_text(txt)

    # 2) fc_1: wasm_v128_load32_splat
    p2 = src_dir / "nnue" / "layers" / "affine_transform.h"
    txt2 = p2.read_text()
    if "#include <wasm_simd128.h>" not in txt2:
        txt2 = txt2.replace('#include "../simd.h"', '#include "../simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif', 1)
    old_vl2 = "    #define vec_load_32(a) vec_set_32(load_as<i32>(a))"
    new_vl2 = """#if defined(__wasm_simd128__)
    #define vec_load_32(a) wasm_v128_load32_splat(a)
#else
    #define vec_load_32(a) vec_set_32(load_as<i32>(a))
#endif"""
    if old_vl2 in txt2:
        txt2 = txt2.replace(old_vl2, new_vl2, 1)
    p2.write_text(txt2)


def apply_fast_leb128_opt(src_dir: Path):
    """
    Fast-path 1-byte / 2-byte signed LEB128 decoder + 64KB buffer in nnue_common.h.
    Cuts 98MB NNUE load time by ~100ms with 100% bit-identical weights.
    """
    p = src_dir / "nnue" / "nnue_common.h"
    txt = p.read_text()
    old = """    u32   result = 0;
    usize shift = 0, i = 0;
    while (i < Count)
    {
        if (buf_pos == buf_end)
        {
            stream.read(reinterpret_cast<char*>(buf.data()),
                        std::min(usize(bytes_left), buf.size()));
            buf_pos = 0;
            buf_end = u32(stream.gcount());

            if (buf_end == 0)
            {
                stream.setstate(std::ios::failbit);
                return;
            }
        }

        u8 byte = buf[buf_pos++];
        --bytes_left;
        result |= u32(byte & 0x7f) << (shift % 32);
        shift += 7;

        if ((byte & 0x80) == 0)
        {
            out[i++] = IntType(
              (shift >= 32 || (byte & 0x40) == 0) ? result : result | ~((u32(1) << shift) - 1));
            result = 0;
            shift  = 0;
        }
    }"""
    new = """    const u8* RESTRICT ptr = buf.data();
    usize i = 0;
    while (i < Count)
    {
        if (buf_pos + 5 <= buf_end)
        {
            u32 pos = buf_pos;
            const u32 safeEnd = buf_end - 5;
            while (i < Count && pos <= safeEnd)
            {
                u8 b0 = ptr[pos++];
                if (__builtin_expect((b0 & 0x80) == 0, 1))
                {
                    out[i++] = IntType(i8(b0 << 1) >> 1);
                    continue;
                }
                u8 b1 = ptr[pos++];
                if (__builtin_expect((b1 & 0x80) == 0, 1))
                {
                    u32 v = u32(b0 & 0x7f) | (u32(b1 & 0x7f) << 7);
                    out[i++] = IntType((b1 & 0x40) ? (v | ~0x3fffu) : v);
                    continue;
                }
                u32 result = u32(b0 & 0x7f) | (u32(b1 & 0x7f) << 7);
                usize shift = 14;
                for (;;)
                {
                    u8 bx = ptr[pos++];
                    result |= u32(bx & 0x7f) << (shift % 32);
                    shift += 7;
                    if ((bx & 0x80) == 0)
                    {
                        out[i++] = IntType((shift >= 32 || (bx & 0x40) == 0)
                                             ? result
                                             : (result | ~((u32(1) << shift) - 1)));
                        break;
                    }
                }
            }
            bytes_left -= (pos - buf_pos);
            buf_pos = pos;
            if (i >= Count)
                break;
        }

        // Tail / refill path
        u32   result = 0;
        usize shift  = 0;
        for (;;)
        {
            if (buf_pos == buf_end)
            {
                stream.read(reinterpret_cast<char*>(buf.data()),
                            std::min(usize(bytes_left), buf.size()));
                buf_pos = 0;
                buf_end = u32(stream.gcount());

                if (buf_end == 0)
                {
                    stream.setstate(std::ios::failbit);
                    return;
                }
            }
            u8 byte = ptr[buf_pos++];
            --bytes_left;
            result |= u32(byte & 0x7f) << (shift % 32);
            shift += 7;
            if ((byte & 0x80) == 0)
            {
                out[i++] = IntType((shift >= 32 || (byte & 0x40) == 0)
                                     ? result
                                     : (result | ~((u32(1) << shift) - 1)));
                break;
            }
        }
    }"""
    assert old in txt, "read_leb_128_detail anchor missing"
    txt = txt.replace(old, new, 1)
    txt = txt.replace("constexpr usize BufSize = 8192;", "constexpr usize BufSize = 65536;", 1)
    p.write_text(txt)


def apply_nnz_u64_opt(src_dir: Path):
    """
    Eliminate x86-64 store-to-load forwarding stalls in NNZInfo:
    NNZCursor previously wrote 8 separate u8 bytes to bitset[], then fc_0 immediately
    read them back as u64 (causing 4x ~15-cycle store-forwarding stalls on EVERY eval!).
    Accumulate 8 mask bytes in a u64 register and issue 1 aligned u64 store per 8 chunks.
    """
    pn = src_dir / "nnue" / "nnz_helper.h"
    tn = pn.read_text()
    old_cursor = """    struct NNZCursor {
        u8* out;

        NNZCursor(NNZInfo& info, bool perspective) {
            out = info.bitset + perspective * Dimensions / 64;
        }

    #if (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX) || (USE_NEON >= 8))
        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {"""
    new_cursor = """    struct NNZCursor {
        u64* out64;
        u64  accum = 0;
        int  shift = 0;

        NNZCursor(NNZInfo& info, bool perspective) {
            out64 = reinterpret_cast<u64*>(info.bitset + perspective * Dimensions / 64);
        }

        ~NNZCursor() {
            if (shift != 0)
                *out64 = accum;
        }

    #if (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX) || (USE_NEON >= 8))
        sf_always_inline void emit_byte(u8 b) {
            accum |= u64(b) << shift;
            shift += 8;
            if (shift == 64) {
                *out64++ = accum;
                accum = 0;
                shift = 0;
            }
        }

        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {"""
    assert old_cursor in tn, "nnz_u64 cursor anchor missing"
    tn = tn.replace(old_cursor, new_cursor, 1)
    # Replace *out++ = u8(...) in the wasm branch (works with both nnz_bitmask and nnue_pipeline)
    if "*out++ = u8(~(m1 | (m2 << 4)));" in tn:
        tn = tn.replace("*out++ = u8(~(m1 | (m2 << 4)));", "emit_byte(u8(~(m1 | (m2 << 4))));", 1)
    elif "*out++ = u8(m1 | (m2 << 4));" in tn:
        tn = tn.replace("*out++ = u8(m1 | (m2 << 4));", "emit_byte(u8(m1 | (m2 << 4)));", 1)
    else:
        raise AssertionError("nnz_u64 wasm emit anchor missing")
    pn.write_text(tn)


def apply_movepick_v2_opt(src_dir: Path):
    """
    Skip computing attacks_by<KNIGHT/BISHOP/ROOK>(~us) in MovePicker::score<QUIETS>
    when side-to-move has no rooks/queens (100% bit-exact!).
    Also skips unused piece_on(to) lookup in QUIETS.
    """
    p = src_dir / "movepick.cpp"
    txt = p.read_text()
    old_tbl = """    [[maybe_unused]] Bitboard threatByLesser[KING + 1];
    if constexpr (Type == QUIETS)
    {
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pos.attacks_by<PAWN>(~us);
        threatByLesser[ROOK] =
          pos.attacks_by<KNIGHT>(~us) | pos.attacks_by<BISHOP>(~us) | threatByLesser[KNIGHT];
        threatByLesser[QUEEN] = pos.attacks_by<ROOK>(~us) | threatByLesser[ROOK];
        threatByLesser[KING]  = 0;
    }"""
    new_tbl = """    [[maybe_unused]] Bitboard threatByLesser[KING + 1];
    if constexpr (Type == QUIETS)
    {
        const Bitboard pawnAtk = pos.attacks_by<PAWN>(~us);
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pawnAtk;
        const bool hasQueen = pos.pieces(us, QUEEN) != 0;
        if (hasQueen || pos.pieces(us, ROOK) != 0)
        {
            const Bitboard minorAtk =
              pos.attacks_by<KNIGHT>(~us) | pos.attacks_by<BISHOP>(~us) | pawnAtk;
            threatByLesser[ROOK] = minorAtk;
            if (hasQueen)
                threatByLesser[QUEEN] = pos.attacks_by<ROOK>(~us) | minorAtk;
        }
        threatByLesser[KING] = 0;
    }"""
    assert old_tbl in txt, "movepick_v2 threatByLesser anchor missing"
    txt = txt.replace(old_tbl, new_tbl, 1)
    p.write_text(txt)


def apply_lite_acc_opt(src_dir: Path):
    """
    Specialized WASM SIMD128 accumulator optimization for Stockfish 19 Lite (sscg13/sf19-1mb, P_hm):
      - Unswitches the 3 exact incremental cases (1 rem / 1 add quiet ~75%, 2 rem / 1 add capture ~24%,
        2 rem / 2 add castle ~1%) OUTSIDE the j=0..1024 loop with RESTRICT pointers & zero inner branches!
      - Hoists 2-register PSQT update (PSQTBuckets == 8 == 2 x i32x4)
      - Native wasm_i8x16_ne + wasm_i8x16_bitmask in get_changed_pieces
    """
    p = src_dir / "nnue" / "nnue_accumulator.cpp"
    txt = p.read_text()

    inc_old = '#include "simd.h"'
    inc_new = '#include "simd.h"\n#ifdef __wasm_simd128__\n#include <wasm_simd128.h>\n#endif'
    if "#include <wasm_simd128.h>" not in txt:
        assert inc_old in txt
        txt = txt.replace(inc_old, inc_new, 1)

    old_apply = """#ifdef VECTOR
    using Tiling = SIMDTiling<Dimensions, Dimensions, PSQTBuckets>;

    vec_t      acc[Tiling::NumRegs];
    psqt_vec_t psqt[Tiling::NumPsqtRegs];

    const auto* weights = &featureTransformer.weights[0];

    for (IndexType j = 0; j < Dimensions / Tiling::TileHeight; ++j)
    {
        const usize tileOff  = j * Tiling::TileHeight;
        auto*       fromTile = reinterpret_cast<const vec_t*>(&fromAcc[tileOff]);
        auto*       toTile   = reinterpret_cast<vec_t*>(&toAcc[tileOff]);

        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = fromTile[k];

        for (int i = 0; i < removed.ssize(); ++i)
        {
            auto* row = reinterpret_cast<const vec_t*>(&weights[removed[i] * Dimensions + tileOff]);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = vec_sub_16(acc[k], row[k]);
        }

        for (int i = 0; i < added.ssize(); ++i)
        {
            auto* row = reinterpret_cast<const vec_t*>(&weights[added[i] * Dimensions + tileOff]);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = vec_add_16(acc[k], row[k]);
        }

        for (IndexType k = 0; k < Tiling::NumRegs; k++)
            vec_store(&toTile[k], acc[k]);
    }

    for (IndexType j = 0; j < PSQTBuckets / Tiling::PsqtTileHeight; ++j)
    {
        const usize psqtTileOff  = j * Tiling::PsqtTileHeight;
        auto*       fromTilePsqt = reinterpret_cast<const psqt_vec_t*>(&fromPsqtAcc[psqtTileOff]);
        auto*       toTilePsqt   = reinterpret_cast<psqt_vec_t*>(&toPsqtAcc[psqtTileOff]);

        for (IndexType k = 0; k < Tiling::NumPsqtRegs; ++k)
            psqt[k] = fromTilePsqt[k];

        for (int i = 0; i < removed.ssize(); ++i)
        {
            auto* columnPsqt = reinterpret_cast<const psqt_vec_t*>(
              &featureTransformer.psqtWeights[removed[i] * PSQTBuckets + psqtTileOff]);
            for (usize k = 0; k < Tiling::NumPsqtRegs; ++k)
                psqt[k] = vec_sub_psqt_32(psqt[k], columnPsqt[k]);
        }

        for (int i = 0; i < added.ssize(); ++i)
        {
            auto* columnPsqt = reinterpret_cast<const psqt_vec_t*>(
              &featureTransformer.psqtWeights[added[i] * PSQTBuckets + psqtTileOff]);
            for (usize k = 0; k < Tiling::NumPsqtRegs; ++k)
                psqt[k] = vec_add_psqt_32(psqt[k], columnPsqt[k]);
        }

        for (IndexType k = 0; k < Tiling::NumPsqtRegs; ++k)
            vec_store_psqt(&toTilePsqt[k], psqt[k]);
    }"""

    new_apply = """#if defined(__wasm_simd128__)
    constexpr IndexType NumVecs = Dimensions / 8; // 1024 / 8 = 128 v128s
    const i16* RESTRICT weights = featureTransformer.weights.data();
    const v128_t* RESTRICT src  = reinterpret_cast<const v128_t*>(fromAcc.data());
    v128_t* RESTRICT       dst  = reinterpret_cast<v128_t*>(toAcc.data());

    const int nRem = removed.ssize();
    const int nAdd = added.ssize();

    if (__builtin_expect(nRem == 1 && nAdd == 1, 1))
    {
        const v128_t* RESTRICT r0 = reinterpret_cast<const v128_t*>(weights + usize(removed[0]) * Dimensions);
        const v128_t* RESTRICT a0 = reinterpret_cast<const v128_t*>(weights + usize(added[0]) * Dimensions);
        for (IndexType k = 0; k < NumVecs; k += 8)
        {
            dst[k + 0] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 0], r0[k + 0]), a0[k + 0]);
            dst[k + 1] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 1], r0[k + 1]), a0[k + 1]);
            dst[k + 2] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 2], r0[k + 2]), a0[k + 2]);
            dst[k + 3] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 3], r0[k + 3]), a0[k + 3]);
            dst[k + 4] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 4], r0[k + 4]), a0[k + 4]);
            dst[k + 5] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 5], r0[k + 5]), a0[k + 5]);
            dst[k + 6] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 6], r0[k + 6]), a0[k + 6]);
            dst[k + 7] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 7], r0[k + 7]), a0[k + 7]);
        }
    }
    else if (__builtin_expect(nRem == 2 && nAdd == 1, 1))
    {
        const v128_t* RESTRICT r0 = reinterpret_cast<const v128_t*>(weights + usize(removed[0]) * Dimensions);
        const v128_t* RESTRICT r1 = reinterpret_cast<const v128_t*>(weights + usize(removed[1]) * Dimensions);
        const v128_t* RESTRICT a0 = reinterpret_cast<const v128_t*>(weights + usize(added[0]) * Dimensions);
        for (IndexType k = 0; k < NumVecs; k += 8)
        {
            dst[k + 0] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 0], r0[k + 0]), r1[k + 0]), a0[k + 0]);
            dst[k + 1] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 1], r0[k + 1]), r1[k + 1]), a0[k + 1]);
            dst[k + 2] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 2], r0[k + 2]), r1[k + 2]), a0[k + 2]);
            dst[k + 3] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 3], r0[k + 3]), r1[k + 3]), a0[k + 3]);
            dst[k + 4] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 4], r0[k + 4]), r1[k + 4]), a0[k + 4]);
            dst[k + 5] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 5], r0[k + 5]), r1[k + 5]), a0[k + 5]);
            dst[k + 6] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 6], r0[k + 6]), r1[k + 6]), a0[k + 6]);
            dst[k + 7] = wasm_i16x8_add(wasm_i16x8_sub(wasm_i16x8_sub(src[k + 7], r0[k + 7]), r1[k + 7]), a0[k + 7]);
        }
    }
    else if (nRem == 2 && nAdd == 2)
    {
        const v128_t* RESTRICT r0 = reinterpret_cast<const v128_t*>(weights + usize(removed[0]) * Dimensions);
        const v128_t* RESTRICT r1 = reinterpret_cast<const v128_t*>(weights + usize(removed[1]) * Dimensions);
        const v128_t* RESTRICT a0 = reinterpret_cast<const v128_t*>(weights + usize(added[0]) * Dimensions);
        const v128_t* RESTRICT a1 = reinterpret_cast<const v128_t*>(weights + usize(added[1]) * Dimensions);
        for (IndexType k = 0; k < NumVecs; k += 4)
        {
            dst[k + 0] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 0], wasm_i16x8_add(r0[k + 0], r1[k + 0])), wasm_i16x8_add(a0[k + 0], a1[k + 0]));
            dst[k + 1] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 1], wasm_i16x8_add(r0[k + 1], r1[k + 1])), wasm_i16x8_add(a0[k + 1], a1[k + 1]));
            dst[k + 2] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 2], wasm_i16x8_add(r0[k + 2], r1[k + 2])), wasm_i16x8_add(a0[k + 2], a1[k + 2]));
            dst[k + 3] = wasm_i16x8_add(wasm_i16x8_sub(src[k + 3], wasm_i16x8_add(r0[k + 3], r1[k + 3])), wasm_i16x8_add(a0[k + 3], a1[k + 3]));
        }
    }
    else
    {
        for (IndexType k = 0; k < NumVecs; ++k) dst[k] = src[k];
        for (int i = 0; i < nRem; ++i) {
            const v128_t* RESTRICT r = reinterpret_cast<const v128_t*>(weights + usize(removed[i]) * Dimensions);
            for (IndexType k = 0; k < NumVecs; ++k) dst[k] = wasm_i16x8_sub(dst[k], r[k]);
        }
        for (int i = 0; i < nAdd; ++i) {
            const v128_t* RESTRICT a = reinterpret_cast<const v128_t*>(weights + usize(added[i]) * Dimensions);
            for (IndexType k = 0; k < NumVecs; ++k) dst[k] = wasm_i16x8_add(dst[k], a[k]);
        }
    }

    static_assert(PSQTBuckets == 8);
    const v128_t* RESTRICT fp = reinterpret_cast<const v128_t*>(fromPsqtAcc.data());
    v128_t* RESTRICT       tp = reinterpret_cast<v128_t*>(toPsqtAcc.data());
    v128_t p0 = fp[0], p1 = fp[1];
    const i32* RESTRICT pw = featureTransformer.psqtWeights.data();
    for (int i = 0; i < nRem; ++i) {
        const v128_t* r = reinterpret_cast<const v128_t*>(pw + usize(removed[i]) * PSQTBuckets);
        p0 = wasm_i32x4_sub(p0, r[0]);
        p1 = wasm_i32x4_sub(p1, r[1]);
    }
    for (int i = 0; i < nAdd; ++i) {
        const v128_t* a = reinterpret_cast<const v128_t*>(pw + usize(added[i]) * PSQTBuckets);
        p0 = wasm_i32x4_add(p0, a[0]);
        p1 = wasm_i32x4_add(p1, a[1]);
    }
    tp[0] = p0;
    tp[1] = p1;
#elif defined(VECTOR)
    using Tiling = SIMDTiling<Dimensions, Dimensions, PSQTBuckets>;

    vec_t      acc[Tiling::NumRegs];
    psqt_vec_t psqt[Tiling::NumPsqtRegs];

    const auto* weights = &featureTransformer.weights[0];

    for (IndexType j = 0; j < Dimensions / Tiling::TileHeight; ++j)
    {
        const usize tileOff  = j * Tiling::TileHeight;
        auto*       fromTile = reinterpret_cast<const vec_t*>(&fromAcc[tileOff]);
        auto*       toTile   = reinterpret_cast<vec_t*>(&toAcc[tileOff]);

        for (IndexType k = 0; k < Tiling::NumRegs; ++k)
            acc[k] = fromTile[k];

        for (int i = 0; i < removed.ssize(); ++i)
        {
            auto* row = reinterpret_cast<const vec_t*>(&weights[removed[i] * Dimensions + tileOff]);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = vec_sub_16(acc[k], row[k]);
        }

        for (int i = 0; i < added.ssize(); ++i)
        {
            auto* row = reinterpret_cast<const vec_t*>(&weights[added[i] * Dimensions + tileOff]);
            for (IndexType k = 0; k < Tiling::NumRegs; ++k)
                acc[k] = vec_add_16(acc[k], row[k]);
        }

        for (IndexType k = 0; k < Tiling::NumRegs; k++)
            vec_store(&toTile[k], acc[k]);
    }

    for (IndexType j = 0; j < PSQTBuckets / Tiling::PsqtTileHeight; ++j)
    {
        const usize psqtTileOff  = j * Tiling::PsqtTileHeight;
        auto*       fromTilePsqt = reinterpret_cast<const psqt_vec_t*>(&fromPsqtAcc[psqtTileOff]);
        auto*       toTilePsqt   = reinterpret_cast<psqt_vec_t*>(&toPsqtAcc[psqtTileOff]);

        for (IndexType k = 0; k < Tiling::NumPsqtRegs; ++k)
            psqt[k] = fromTilePsqt[k];

        for (int i = 0; i < removed.ssize(); ++i)
        {
            auto* columnPsqt = reinterpret_cast<const psqt_vec_t*>(
              &featureTransformer.psqtWeights[removed[i] * PSQTBuckets + psqtTileOff]);
            for (usize k = 0; k < Tiling::NumPsqtRegs; ++k)
                psqt[k] = vec_sub_psqt_32(psqt[k], columnPsqt[k]);
        }

        for (int i = 0; i < added.ssize(); ++i)
        {
            auto* columnPsqt = reinterpret_cast<const psqt_vec_t*>(
              &featureTransformer.psqtWeights[added[i] * PSQTBuckets + psqtTileOff]);
            for (usize k = 0; k < Tiling::NumPsqtRegs; ++k)
                psqt[k] = vec_add_psqt_32(psqt[k], columnPsqt[k]);
        }

        for (IndexType k = 0; k < Tiling::NumPsqtRegs; ++k)
            vec_store_psqt(&toTilePsqt[k], psqt[k]);
    }"""
    assert old_apply in txt, "lite_acc apply anchor missing"
    txt = txt.replace(old_apply, new_apply, 1)

    # Also optimize get_changed_pieces with wasm_i8x16_ne + bitmask
    old_gcp = """#elif defined(USE_SSE2)
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&oldPieces[i]));
        const __m128i new_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&newPieces[i]));
        const __m128i same  = _mm_cmpeq_epi8(old_v, new_v);

        sameBB |= static_cast<Bitboard>(_mm_movemask_epi8(same)) << i;
    }

    return ~sameBB;"""
    new_gcp = """#elif defined(__wasm_simd128__)
    const v128_t* RESTRICT op = reinterpret_cast<const v128_t*>(oldPieces.data());
    const v128_t* RESTRICT np = reinterpret_cast<const v128_t*>(newPieces.data());
    u32 m0 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[0], np[0])));
    u32 m1 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[1], np[1])));
    u32 m2 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[2], np[2])));
    u32 m3 = u32(wasm_i8x16_bitmask(wasm_i8x16_ne(op[3], np[3])));
    return Bitboard(m0 | (m1 << 16)) | (Bitboard(m2 | (m3 << 16)) << 32);
#elif defined(USE_SSE2)
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&oldPieces[i]));
        const __m128i new_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&newPieces[i]));
        const __m128i same  = _mm_cmpeq_epi8(old_v, new_v);

        sameBB |= static_cast<Bitboard>(_mm_movemask_epi8(same)) << i;
    }

    return ~sameBB;"""
    if old_gcp in txt:
        txt = txt.replace(old_gcp, new_gcp, 1)
    p.write_text(txt)


def apply_opts(src_dir: Path, opts: list[str]):
    opt_set = set(opts)
    for m in ("acc_hoist", "acc_v128load", "acc_unroll2", "acc_v128_unroll2", "acc_all_unroll2", "acc_all_unroll4"):
        if m in opt_set:
            apply_acc_opt(src_dir, m)
    if "acc_v2_unswitch" in opt_set:
        apply_acc_v2_opt(src_dir, rowbatch=False, unswitch=True)
    elif "acc_v2" in opt_set:
        apply_acc_v2_opt(src_dir, rowbatch=False, unswitch=False)
    if "acc_rowbatch" in opt_set:
        apply_acc_v2_opt(src_dir, rowbatch=True, unswitch=False)
    for m in ("acc_v3_v128", "acc_v3_stream4", "acc_v3_stream4_v128", "acc_v3_tile12"):
        if m in opt_set:
            apply_acc_v3_opt(src_dir, m)
    if "lite_acc" in opt_set:
        apply_lite_acc_opt(src_dir)
    apply_nnue_layers_opt(src_dir, opt_set)
    if "nnue_pipeline" in opt_set:
        apply_nnue_pipeline_opt(src_dir)
    if "nnz_u64" in opt_set:
        apply_nnz_u64_opt(src_dir)
    if "simd128_dot16" in opt_set:
        apply_simd128_dot16_opt(src_dir)
    if "nnue_v3" in opt_set:
        apply_nnue_v3_opt(src_dir)
    if "tt_inline" in opt_set:
        apply_tt_inline_opt(src_dir)
    elif "tt_pow2" in opt_set:
        apply_tt_pow2_opt(src_dir)
    if "simd_hyperbola" in opt_set:
        apply_simd_hyperbola_opt(src_dir)
    if "hyperbola_v2" in opt_set:
        apply_hyperbola_v2_opt(src_dir)
    if "fast_startup_v2" in opt_set:
        apply_fast_startup_v2_opt(src_dir)
    elif "fast_startup" in opt_set:
        apply_fast_startup_opt(src_dir)
    if "fast_leb128" in opt_set:
        apply_fast_leb128_opt(src_dir)
    if "ft_restrict" in opt_set:
        apply_ft_restrict_opt(src_dir)
    if "ft_opt_a" in opt_set:
        apply_ft_transform_opt(src_dir, "ft_opt_a")
    elif "ft_opt_b" in opt_set:
        apply_ft_transform_opt(src_dir, "ft_opt_b")
    if "movepick_opt" in opt_set:
        apply_movepick_opt(src_dir)
    if "movepick_v2" in opt_set:
        apply_movepick_v2_opt(src_dir)
    if "sloppy_u64" in opt_set:
        apply_sloppy_u64_opt(src_dir)
    if "icache_opt" in opt_set:
        apply_icache_opt(src_dir)
