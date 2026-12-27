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
__aicore__ inline void RunRouterGemm(GM_ADDR x_gm, GM_ADDR w_zn, GM_ADDR out_gm, uint32_t T, uint32_t H, uint32_t E) {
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
    gmA.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm);
    gmB.SetGlobalBuffer((__gm__ bfloat16_t*)w_zn);
    gmC.SetGlobalBuffer((__gm__ float*)out_gm);
    layout::RowMajor layoutA{T, H};
    auto layoutB = layout::zN::MakeLayout<bfloat16_t>(H, E);
    layout::RowMajor layoutC{T, E};
    const uint32_t nTiles = (E + N_TILE - 1) / N_TILE;
    const uint32_t mTiles = (T + M_TILE - 1) / M_TILE;
    const uint32_t totalTasks = mTiles * nTiles;
    for (uint32_t task = aicIdx; task < totalTasks; task += aicNum) {
        uint32_t mIdx = task / nTiles;
        uint32_t nIdx = task % nTiles;
        uint32_t mOff = mIdx * M_TILE;
        uint32_t nOff = nIdx * N_TILE;
        uint32_t actualM = (mOff + M_TILE <= T) ? M_TILE : (T - mOff);
        uint32_t actualN = (nOff + N_TILE <= E) ? N_TILE : (E - nOff);
        mmad(gmA[layoutA.GetOffset(MatrixCoord{mOff, 0})], layoutA,
             gmB[layoutB.GetOffset(MatrixCoord{0, nOff})], layoutB,
             gmC[layoutC.GetOffset(MatrixCoord{mOff, nOff})], layoutC,
             GemmCoord{actualM, actualN, H});
    }
}

extern "C" __global__ __aicore__ void router_aic_bf16_to_fp32_kernel(
    GM_ADDR x_gm, GM_ADDR w_zn, GM_ADDR out_gm, uint32_t T, uint32_t H, uint32_t E)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (T <= 16) {
        if (E <= 256) RunRouterGemm<16, 16, 512>(x_gm, w_zn, out_gm, T, H, E);
        else          RunRouterGemm<16, 32, 512>(x_gm, w_zn, out_gm, T, H, E);
    } else if (T <= 32) {
        if (E <= 256) RunRouterGemm<32, 16, 512>(x_gm, w_zn, out_gm, T, H, E);
        else          RunRouterGemm<32, 32, 512>(x_gm, w_zn, out_gm, T, H, E);
    } else {
        RunRouterGemm<64, 32, 256>(x_gm, w_zn, out_gm, T, H, E);
    }
}
#endif

extern "C" void launch_router_aic_bf16_to_fp32(void* stream, void* x, void* w_zn, void* out, uint32_t T, uint32_t H, uint32_t E) {
#ifndef ASCEND_PLATFORM_310P
    if (T == 0) return;
    router_aic_bf16_to_fp32_kernel<<<24, nullptr, stream>>>(x, w_zn, out, T, H, E);
#endif
}
