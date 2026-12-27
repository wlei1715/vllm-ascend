#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void hc_aiv_silu_inject_ksplit_kernel(
    GM_ADDR ws_down, GM_ADDR ws_act, GM_ADDR inj_out,
    uint32_t T, uint32_t R, uint32_t R_in, uint32_t use_combine)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    if (aivIdx >= T) return;

    TPipe pipe;
    const uint32_t R_pad = ((R_in + 63) / 64) * 64;
    const uint32_t R_align = ((R_in + 15) / 16) * 16;
    TQue<QuePosition::VECOUT, 1> outQ0, outQ1;
    TBuf<QuePosition::VECCALC> b0, b1, b2, b3;
    pipe.InitBuffer(outQ0, 1, R_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ1, 1, 64 * sizeof(bfloat16_t));
    pipe.InitBuffer(b0, R_pad * sizeof(float));
    pipe.InitBuffer(b1, R_pad * sizeof(float));
    pipe.InitBuffer(b2, R_pad * sizeof(float));
    pipe.InitBuffer(b3, R_pad * sizeof(float));

    GlobalTensor<float> wsDownGm;
    GlobalTensor<bfloat16_t> wsActGm, injOutGm;
    wsDownGm.SetGlobalBuffer((__gm__ float*)ws_down, (uint64_t)4 * T * R_in);
    wsActGm.SetGlobalBuffer((__gm__ bfloat16_t*)ws_act, (uint64_t)T * R);
    injOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)inj_out, (uint64_t)T * 4);

    LocalTensor<float> f0 = b0.Get<float>(), f1 = b1.Get<float>(), f2 = b2.Get<float>(), f3 = b3.Get<float>();
    const uint64_t splitStride = (uint64_t)T * R_in;

    for (uint32_t t = aivIdx; t < T; t += aivNum) {
        uint64_t base = (uint64_t)t * R_in;
        DataCopy(f0, wsDownGm[base], R_in);
        DataCopy(f1, wsDownGm[base + splitStride], R_in);
        DataCopy(f2, wsDownGm[base + 2 * splitStride], R_in);
        DataCopy(f3, wsDownGm[base + 3 * splitStride], R_in);
        PipeBarrier<PIPE_ALL>();

        Add(f0, f0, f1, R_align);
        Add(f2, f2, f3, R_align);
        Add(f0, f0, f2, R_align);
        Muls(f0, f0, 0.25f, R_align);

        Muls(f1, f0, -1.0f, R_align);
        Exp(f1, f1, R_align);
        Adds(f1, f1, 1.0f, R_align);
        Reciprocal(f1, f1, R_align);

        Mul(f2, f0, f1, R);
        LocalTensor<bfloat16_t> actOut = outQ0.AllocTensor<bfloat16_t>();
        Cast(actOut, f2, RoundMode::CAST_RINT, R);
        outQ0.EnQue(actOut);
        actOut = outQ0.DeQue<bfloat16_t>();
        DataCopy(wsActGm[(uint64_t)t * R], actOut, R);
        outQ0.FreeTensor(actOut);

        if (use_combine) {
            Muls(f1, f1, 2.0f, R_align);
            LocalTensor<bfloat16_t> injLoc = outQ1.AllocTensor<bfloat16_t>();
            Cast(injLoc, f1[R], RoundMode::CAST_RINT, 16);
            outQ1.EnQue(injLoc);
            injLoc = outQ1.DeQue<bfloat16_t>();
            DataCopyExtParams injCopy{1, (uint32_t)(4 * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(injOutGm[(uint64_t)t * 4], injLoc, injCopy);
            outQ1.FreeTensor(injLoc);
        }
    }
}
#endif

extern "C" void launch_hc_aiv_silu_inject_ksplit(
    void* stream, void* ws_down, void* ws_act, void* inj_out,
    uint32_t T, uint32_t R, uint32_t R_in, uint32_t uc)
{
#ifndef ASCEND_PLATFORM_310P
    uint32_t blk = (T < 48) ? T : 48;
    if (blk == 0) return;
    hc_aiv_silu_inject_ksplit_kernel<<<blk, nullptr, stream>>>(ws_down, ws_act, inj_out, T, R, R_in, uc);
#endif
}
