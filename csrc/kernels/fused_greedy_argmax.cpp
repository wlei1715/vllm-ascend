#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

template <typename T_IN>
class FusedGreedyArgMax {
public:
    static constexpr uint32_t TILE = 4096;
    __aicore__ inline FusedGreedyArgMax() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR out, GM_ADDR ws_val, GM_ADDR ws_idx, GM_ADDR sync_buf,
        uint32_t rows, uint32_t V)
    {
        this->rows = rows;
        this->V = V;
        this->coreIdx = GetBlockIdx();
        this->coreNum = GetBlockNum();

        xGm.SetGlobalBuffer((__gm__ T_IN*)x, (uint64_t)rows * V);
        outGm.SetGlobalBuffer((__gm__ int64_t*)out, rows);
        wsValGm.SetGlobalBuffer((__gm__ float*)ws_val, (uint64_t)rows * coreNum);
        wsIdxGm.SetGlobalBuffer((__gm__ int32_t*)ws_idx, (uint64_t)rows * coreNum);
        syncGm.SetGlobalBuffer((__gm__ int32_t*)sync_buf, coreNum * 8);

        pipe.InitBuffer(inQ, 2, TILE * sizeof(T_IN));
        pipe.InitBuffer(f32Buf, TILE * sizeof(float));
        pipe.InitBuffer(negInfBuf, TILE * sizeof(float));
        pipe.InitBuffer(selMaskBuf, TILE / 8);
        pipe.InitBuffer(workBuf, 2048 * sizeof(float));
        pipe.InitBuffer(resBuf, 64 * sizeof(float));
        pipe.InitBuffer(wsValUbBuf, 64 * sizeof(float));
        pipe.InitBuffer(wsIdxUbBuf, 64 * sizeof(int32_t));
        pipe.InitBuffer(outUbBuf, 16 * sizeof(int64_t));
        pipe.InitBuffer(syncWorkBuf, coreNum * 8 * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        uint32_t chunk = (V + coreNum - 1) / coreNum;
        chunk = ((chunk + 15) / 16) * 16;
        uint32_t start = coreIdx * chunk;
        uint32_t end = start + chunk;
        if (end > V) end = V;

        LocalTensor<float> negInf = negInfBuf.Get<float>();
        Duplicate<float>(negInf, -3.402823466e+38f, TILE);
        LocalTensor<float> f32 = f32Buf.Get<float>();
        LocalTensor<uint8_t> selMask = selMaskBuf.Get<uint8_t>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> res = resBuf.Get<float>();
        LocalTensor<float> wsValUb = wsValUbBuf.Get<float>();
        LocalTensor<int32_t> wsIdxUb = wsIdxUbBuf.Get<int32_t>();

        DataCopyExtParams st4B{1, 4, 0, 0, 0};

        for (uint32_t r = 0; r < rows; ++r) {
            float bestVal = -3.402823466e+38f;
            int32_t bestIdx = 0;
            bool hasAny = false;
            uint64_t rowBase = (uint64_t)r * V;

            for (uint32_t pos = start; pos < end; pos += TILE) {
                uint32_t cur = end - pos;
                if (cur > TILE) cur = TILE;
                uint32_t curAligned = ((cur + 15) / 16) * 16;

                LocalTensor<T_IN> xIn = inQ.AllocTensor<T_IN>();
                DataCopy(xIn, xGm[rowBase + pos], curAligned);
                inQ.EnQue(xIn);
                xIn = inQ.DeQue<T_IN>();
                if constexpr (std::is_same_v<T_IN, bfloat16_t>) {
                    Cast(f32, xIn, RoundMode::CAST_NONE, curAligned);
                } else {
                    DataCopy(f32, xIn, curAligned);
                }
                inQ.FreeTensor(xIn);

                uint32_t pad256 = ((cur + 63) / 64) * 64;
                if (pad256 > cur) {
                    for (uint32_t j = cur; j < pad256; ++j) {
                        f32.SetValue(j, -3.402823466e+38f);
                    }
                }
                Compare(selMask, f32, f32, CMPMODE::EQ, pad256);
                Select(f32, selMask, f32, negInf, SELMODE::VSEL_TENSOR_TENSOR_MODE, pad256);

                ReduceMax<float>(res, f32, work, cur, true);
                PipeBarrier<PIPE_ALL>();
                float tileVal = res.GetValue(0);
                uint32_t idxBits = res.ReinterpretCast<uint32_t>().GetValue(1);
                int32_t tileIdx = (int32_t)(pos + idxBits);
                if (!hasAny || tileVal > bestVal) {
                    bestVal = tileVal;
                    bestIdx = tileIdx;
                    hasAny = true;
                }
            }
            // Write 4 bytes cleanly via MTE3 DataCopyPad (zero D-cache false sharing!)
            wsValUb.SetValue(0, bestVal);
            wsIdxUb.SetValue(0, bestIdx);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(wsValGm[(uint64_t)r * coreNum + coreIdx], wsValUb, st4B);
            DataCopyPad(wsIdxGm[(uint64_t)r * coreNum + coreIdx], wsIdxUb, st4B);
            PipeBarrier<PIPE_ALL>();
        }

        LocalTensor<int32_t> sw = syncWorkBuf.Get<int32_t>();
        SyncAll(syncGm, sw);

        // Phase 2: 1 AIV per row reduces coreNum (48) partials via MTE2 DataCopy!
        LocalTensor<int64_t> outUb = outUbBuf.Get<int64_t>();
        DataCopyExtParams rdPart{1, (uint32_t)(coreNum * 4), 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, -3.402823466e+38f};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyExtParams st8B{1, 8, 0, 0, 0};

        for (uint32_t r = coreIdx; r < rows; r += coreNum) {
            DataCopyPad(wsValUb, wsValGm[(uint64_t)r * coreNum], rdPart, padF);
            DataCopyPad(wsIdxUb, wsIdxGm[(uint64_t)r * coreNum], rdPart, padI);
            PipeBarrier<PIPE_ALL>();

            float bestV = wsValUb.GetValue(0);
            int32_t bestI = wsIdxUb.GetValue(0);
            for (uint32_t c = 1; c < coreNum; ++c) {
                if (c * chunk >= V) break;
                float v = wsValUb.GetValue(c);
                int32_t idx = wsIdxUb.GetValue(c);
                if (v > bestV) {
                    bestV = v;
                    bestI = idx;
                }
            }
            outUb.SetValue(0, (int64_t)bestI);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(outGm[r], outUb, st8B);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;
    TBuf<QuePosition::VECCALC> f32Buf, negInfBuf, selMaskBuf, workBuf, resBuf, wsValUbBuf, wsIdxUbBuf, outUbBuf, syncWorkBuf;
    GlobalTensor<T_IN> xGm;
    GlobalTensor<int64_t> outGm;
    GlobalTensor<float> wsValGm;
    GlobalTensor<int32_t> wsIdxGm;
    GlobalTensor<int32_t> syncGm;
    uint32_t rows, V, coreIdx, coreNum;
};

extern "C" __global__ __aicore__ void fused_greedy_argmax_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR ws_val, GM_ADDR ws_idx, GM_ADDR sync_buf,
    uint32_t rows, uint32_t V, uint32_t is_bf16)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (is_bf16) {
        FusedGreedyArgMax<bfloat16_t> op;
        op.Init(x, out, ws_val, ws_idx, sync_buf, rows, V);
        op.Process();
    } else {
        FusedGreedyArgMax<float> op;
        op.Init(x, out, ws_val, ws_idx, sync_buf, rows, V);
        op.Process();
    }
}
#endif

extern "C" void launch_fused_greedy_argmax(
    void* stream, void* x, void* out, void* ws_val, void* ws_idx, void* sync_buf,
    uint32_t rows, uint32_t V, uint32_t is_bf16, uint32_t numCores)
{
#ifndef ASCEND_PLATFORM_310P
    if (rows == 0) return;
    fused_greedy_argmax_kernel<<<numCores, nullptr, stream>>>(
        x, out, ws_val, ws_idx, sync_buf, rows, V, is_bf16);
#endif
}
