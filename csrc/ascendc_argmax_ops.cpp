#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" {
void launch_fused_greedy_argmax(
    void* stream, void* x, void* out, void* ws_val, void* ws_idx, void* sync_buf,
    uint32_t rows, uint32_t V, uint32_t is_bf16, uint32_t numCores);
}

namespace vllm_ascend {

at::Tensor fused_greedy_argmax(
    const at::Tensor& logits,
    const at::Tensor& ws_val,
    const at::Tensor& ws_idx,
    const at::Tensor& sync_buf)
{
    uint32_t rows = static_cast<uint32_t>(logits.size(0));
    uint32_t V = static_cast<uint32_t>(logits.size(1));
    uint32_t is_bf16 = (logits.scalar_type() == at::kBFloat16) ? 1 : 0;
    at::Tensor out = at::empty({rows}, logits.options().dtype(at::kLong));
    if (rows == 0) return out;
    void* p_x = logits.data_ptr();
    void* p_o = out.data_ptr();
    void* p_wv = ws_val.data_ptr();
    void* p_wi = ws_idx.data_ptr();
    void* p_sb = sync_buf.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("fused_greedy_argmax");
    cmd.SetCustomHandler([=]() -> int {
        launch_fused_greedy_argmax(stream, p_x, p_o, p_wv, p_wi, p_sb, rows, V, is_bf16, 48);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor fused_greedy_argmax_meta(
    const at::Tensor& logits,
    const at::Tensor& ws_val,
    const at::Tensor& ws_idx,
    const at::Tensor& sync_buf)
{
    return at::empty({logits.size(0)}, logits.options().dtype(at::kLong));
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("fused_greedy_argmax(Tensor logits, Tensor ws_val, Tensor ws_idx, Tensor sync_buf) -> Tensor");
    ops.impl("fused_greedy_argmax", torch::kPrivateUse1, &vllm_ascend::fused_greedy_argmax);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("fused_greedy_argmax", &vllm_ascend::fused_greedy_argmax_meta);
}
