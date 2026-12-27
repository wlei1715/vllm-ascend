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

template <uint32_t M_TILE, uint32_t N_TILE, uint32_t K_TILE>
__aicore__ inline void RunHcWDown(GM_ADDR ws_norm, GM_ADDR w_down_zn, GM_ADDR ws_down, uint32_t T, uint32_t D, uint32_t R_in) {
    constexpr uint32_t K_SPLIT = 4;
    const uint32_t K_CHUNK = D / K_SPLIT;
    const uint32_t aicIdx = GetBlockIdx();
    const uint32_t aicNum = GetBlockNum();
    using Policy = Gemm::MmadAtlasA2Pingpong<true>;
    using AType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using BType = Gemm::GemmType<bfloat16_t, layout::zN>;
    using CType = Gemm::GemmType<float, layout::RowMajor>;
    using BlockMmad = Gemm::Block::BlockMmad<Policy, GemmShape<M_TILE, N_TILE, K_TILE>, GemmShape<M_TILE, N_TILE, 64>, AType, BType, CType>;
    Arch::Resource<Arch::AtlasA2> resource;
    BlockMmad mmad(resource);
    GlobalTensor<bfloat16_t> gmA, gmB;
    GlobalTensor<float> gmC;
    gmA.SetGlobalBuffer((__gm__ bfloat16_t*)ws_norm);
    gmB.SetGlobalBuffer((__gm__ bfloat16_t*)w_down_zn);
    gmC.SetGlobalBuffer((__gm__ float*)ws_down);
    layout::RowMajor layoutA{T, D};
    auto layoutB = layout::zN::MakeLayout<bfloat16_t>(D, R_in);
    layout::RowMajor layoutC{T, R_in};
    const uint32_t nTiles = (R_in + N_TILE - 1) / N_TILE;
    const uint32_t mTiles = (T + M_TILE - 1) / M_TILE;
    const uint32_t totalTasks = mTiles * nTiles * K_SPLIT;
    for (uint32_t task = aicIdx; task < totalTasks; task += aicNum) {
        uint32_t kSplit = task / (mTiles * nTiles);
        uint32_t rem = task % (mTiles * nTiles);
        uint32_t mOff = (rem / nTiles) * M_TILE;
        uint32_t nOff = (rem % nTiles) * N_TILE;
        uint32_t actualM = (mOff + M_TILE <= T) ? M_TILE : (T - mOff);
        uint32_t actualN = (nOff + N_TILE <= R_in) ? N_TILE : (R_in - nOff);
        uint32_t kOff = kSplit * K_CHUNK;
        mmad(gmA[layoutA.GetOffset(MatrixCoord{mOff, kOff})], layoutA,
             gmB[layoutB.GetOffset(MatrixCoord{kOff, nOff})], layoutB,
             gmC[(int64_t)kSplit * T * R_in + layoutC.GetOffset(MatrixCoord{mOff, nOff})], layoutC,
             GemmCoord{actualM, actualN, K_CHUNK});
    }
}

extern "C" __global__ __aicore__ void hc_aic_wdown_ksplit_kernel(
    GM_ADDR ws_norm, GM_ADDR w_down_zn, GM_ADDR ws_down, uint32_t T, uint32_t D, uint32_t R_in)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (T <= 16) {
        if (R_in <= 288) RunHcWDown<16, 48, 512>(ws_norm, w_down_zn, ws_down, T, D, R_in);
        else             RunHcWDown<16, 64, 512>(ws_norm, w_down_zn, ws_down, T, D, R_in);
    } else if (T <= 32) {
        if (R_in <= 288) RunHcWDown<32, 48, 512>(ws_norm, w_down_zn, ws_down, T, D, R_in);
        else             RunHcWDown<32, 64, 512>(ws_norm, w_down_zn, ws_down, T, D, R_in);
    } else {
        RunHcWDown<64, 64, 256>(ws_norm, w_down_zn, ws_down, T, D, R_in);
    }
}
#endif

extern "C" void launch_hc_aic_wdown_ksplit(void* stream, void* ws_norm, void* w_down_zn, void* ws_down, uint32_t T, uint32_t D, uint32_t R_in) {
#ifndef ASCEND_PLATFORM_310P
    if (T == 0) return;
    hc_aic_wdown_ksplit_kernel<<<24, nullptr, stream>>>(ws_norm, w_down_zn, ws_down, T, D, R_in);
#endif
}
