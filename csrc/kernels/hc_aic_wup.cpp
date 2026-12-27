#ifndef ASCEND_PLATFORM_310P
#define CATLASS_ARCH 2201
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
using namespace AscendC;
using namespace Catlass;

template <uint32_t M_TILE, uint32_t N_TILE, uint32_t K_TILE, uint32_t K_L0>
__aicore__ inline void RunHcWUp(GM_ADDR ws_act, GM_ADDR w_up_zn, GM_ADDR ws_gate, uint32_t T, uint32_t D, uint32_t R) {
    const uint32_t aicIdx = GetBlockIdx();
    const uint32_t aicNum = GetBlockNum();
    using Policy = Gemm::MmadAtlasA2Pingpong<true>;
    using AType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using BType = Gemm::GemmType<bfloat16_t, layout::zN>;
    using CType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using BlockMmad = Gemm::Block::BlockMmad<Policy, GemmShape<M_TILE, N_TILE, K_TILE>, GemmShape<M_TILE, N_TILE, K_L0>, AType, BType, CType>;
    Arch::Resource<Arch::AtlasA2> resource;
    BlockMmad mmad(resource);
    GlobalTensor<bfloat16_t> gmA, gmB, gmC;
    gmA.SetGlobalBuffer((__gm__ bfloat16_t*)ws_act);
    gmB.SetGlobalBuffer((__gm__ bfloat16_t*)w_up_zn);
    gmC.SetGlobalBuffer((__gm__ bfloat16_t*)ws_gate);
    layout::RowMajor layoutA{T, R};
    auto layoutB = layout::zN::MakeLayout<bfloat16_t>(R, D);
    layout::RowMajor layoutC{T, D};
    const uint32_t nTiles = (D + N_TILE - 1) / N_TILE;
    const uint32_t mTiles = (T + M_TILE - 1) / M_TILE;
    const uint32_t totalTasks = mTiles * nTiles;
    for (uint32_t task = aicIdx; task < totalTasks; task += aicNum) {
        uint32_t mIdx = task / nTiles;
        uint32_t nIdx = task % nTiles;
        uint32_t mOff = mIdx * M_TILE;
        uint32_t nOff = nIdx * N_TILE;
        uint32_t actualM = (mOff + M_TILE <= T) ? M_TILE : (T - mOff);
        uint32_t actualN = (nOff + N_TILE <= D) ? N_TILE : (D - nOff);
        mmad(gmA[layoutA.GetOffset(MatrixCoord{mOff, 0})], layoutA,
             gmB[layoutB.GetOffset(MatrixCoord{0, nOff})], layoutB,
             gmC[layoutC.GetOffset(MatrixCoord{mOff, nOff})], layoutC,
             GemmCoord{actualM, actualN, R});
    }
}

extern "C" __global__ __aicore__ void hc_aic_wup_bf16_kernel(
    GM_ADDR ws_act, GM_ADDR w_up_zn, GM_ADDR ws_gate, uint32_t T, uint32_t D, uint32_t R)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (T <= 16) {
        if (D <= 8192) RunHcWUp<16, 384, 256, 32>(ws_act, w_up_zn, ws_gate, T, D, R);
        else           RunHcWUp<16, 448, 160, 32>(ws_act, w_up_zn, ws_gate, T, D, R);
    } else if (T <= 32) {
        if (D <= 8192) RunHcWUp<32, 384, 256, 32>(ws_act, w_up_zn, ws_gate, T, D, R);
        else           RunHcWUp<32, 448, 160, 32>(ws_act, w_up_zn, ws_gate, T, D, R);
    } else {
        RunHcWUp<64, 256, 256, 64>(ws_act, w_up_zn, ws_gate, T, D, R);
    }
}
#endif

extern "C" void launch_hc_aic_wup_bf16(void* stream, void* ws_act, void* w_up_zn, void* ws_gate, uint32_t T, uint32_t D, uint32_t R) {
#ifndef ASCEND_PLATFORM_310P
    if (T == 0) return;
    hc_aic_wup_bf16_kernel<<<24, nullptr, stream>>>(ws_act, w_up_zn, ws_gate, T, D, R);
#endif
}
