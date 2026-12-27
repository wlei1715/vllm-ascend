#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

class FusedSharedGateDotAdd {
public:
    __aicore__ inline FusedSharedGateDotAdd() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR w_gate, GM_ADDR shared_out, GM_ADDR routed_out, GM_ADDR out,
        uint32_t T, uint32_t H)
    {
        this->T = T;
        this->H = H;
        this->coreIdx = GetBlockIdx();
        this->coreNum = GetBlockNum();
        this->H_pad = ((H + 63) / 64) * 64;

        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, (uint64_t)T * H);
        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_gate, H);
        sGm.SetGlobalBuffer((__gm__ bfloat16_t*)shared_out, (uint64_t)T * H);
        rGm.SetGlobalBuffer((__gm__ bfloat16_t*)routed_out, (uint64_t)T * H);
        oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, (uint64_t)T * H);

        pipe.InitBuffer(inQ_w, 1, H_pad * sizeof(bfloat16_t));
        pipe.InitBuffer(inQ_x, 1, H_pad * sizeof(bfloat16_t));
        pipe.InitBuffer(inQ_s, 1, H_pad * sizeof(bfloat16_t));
        pipe.InitBuffer(inQ_r, 1, H_pad * sizeof(bfloat16_t));
        pipe.InitBuffer(outQ_o, 1, H_pad * sizeof(bfloat16_t));

        pipe.InitBuffer(wBufF32, H_pad * sizeof(float));
        pipe.InitBuffer(xBufF32, H_pad * sizeof(float));
        pipe.InitBuffer(sBufF32, H_pad * sizeof(float));
        pipe.InitBuffer(rBufF32, H_pad * sizeof(float));
        pipe.InitBuffer(workBuf, ((H_pad + 63) / 64 + 64) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (coreIdx >= T) return;

        LocalTensor<bfloat16_t> wIn = inQ_w.AllocTensor<bfloat16_t>();
        DataCopy(wIn, wGm, H);
        inQ_w.EnQue(wIn);
        wIn = inQ_w.DeQue<bfloat16_t>();
        LocalTensor<float> wF32 = wBufF32.Get<float>();
        Cast(wF32, wIn, RoundMode::CAST_NONE, H);
        inQ_w.FreeTensor(wIn);

        LocalTensor<float> xF32 = xBufF32.Get<float>();
        LocalTensor<float> sF32 = sBufF32.Get<float>();
        LocalTensor<float> rF32 = rBufF32.Get<float>();
        LocalTensor<float> wTmp = workBuf.Get<float>();

        for (uint32_t t = coreIdx; t < T; t += coreNum) {
            uint64_t off = (uint64_t)t * H;
            LocalTensor<bfloat16_t> xIn = inQ_x.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> sIn = inQ_s.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> rIn = inQ_r.AllocTensor<bfloat16_t>();
            DataCopy(xIn, xGm[off], H);
            DataCopy(sIn, sGm[off], H);
            DataCopy(rIn, rGm[off], H);
            inQ_x.EnQue(xIn);
            inQ_s.EnQue(sIn);
            inQ_r.EnQue(rIn);

            xIn = inQ_x.DeQue<bfloat16_t>();
            Cast(xF32, xIn, RoundMode::CAST_NONE, H);
            inQ_x.FreeTensor(xIn);

            Mul(xF32, xF32, wF32, H);
            ReduceSum<float>(wTmp, xF32, sF32, H);
            Muls(wTmp, wTmp, -1.0f, 8);
            Exp(wTmp, wTmp, 8);
            PipeBarrier<PIPE_V>();
            float g = 1.0f / (1.0f + wTmp.GetValue(0));

            sIn = inQ_s.DeQue<bfloat16_t>();
            rIn = inQ_r.DeQue<bfloat16_t>();
            Cast(sF32, sIn, RoundMode::CAST_NONE, H);
            Cast(rF32, rIn, RoundMode::CAST_NONE, H);
            inQ_s.FreeTensor(sIn);
            inQ_r.FreeTensor(rIn);

            Axpy<float, float>(rF32, sF32, g, H);

            LocalTensor<bfloat16_t> oOut = outQ_o.AllocTensor<bfloat16_t>();
            Cast(oOut, rF32, RoundMode::CAST_RINT, H);
            outQ_o.EnQue(oOut);
            oOut = outQ_o.DeQue<bfloat16_t>();
            DataCopy(oGm[off], oOut, H);
            outQ_o.FreeTensor(oOut);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQ_w, inQ_x, inQ_s, inQ_r;
    TQue<QuePosition::VECOUT, 1> outQ_o;
    TBuf<QuePosition::VECCALC> wBufF32, xBufF32, sBufF32, rBufF32, workBuf;
    GlobalTensor<bfloat16_t> xGm, wGm, sGm, rGm, oGm;
    uint32_t T, H, H_pad, coreIdx, coreNum;
};

extern "C" __global__ __aicore__ void fused_shared_gate_dot_add_bf16(
    GM_ADDR x, GM_ADDR w_gate, GM_ADDR shared_out, GM_ADDR routed_out, GM_ADDR out,
    uint32_t T, uint32_t H)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FusedSharedGateDotAdd op;
    op.Init(x, w_gate, shared_out, routed_out, out, T, H);
    op.Process();
}
#endif

extern "C" void launch_fused_shared_gate_dot_add_bf16(
    void* stream, void* x, void* w_gate, void* shared_out, void* routed_out, void* out,
    uint32_t T, uint32_t H, uint32_t maxCores)
{
#ifndef ASCEND_PLATFORM_310P
    uint32_t blockDim = T < maxCores ? T : maxCores;
    if (blockDim == 0) return;
    fused_shared_gate_dot_add_bf16<<<blockDim, nullptr, stream>>>(
        x, w_gate, shared_out, routed_out, out, T, H);
#endif
}
