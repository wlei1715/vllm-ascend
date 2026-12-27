#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" {
void launch_fused_shared_gate_dot_add_bf16(
    void* stream, void* x, void* w_gate, void* shared_out, void* routed_out, void* out,
    uint32_t T, uint32_t H, uint32_t maxCores);
void launch_router_aic_bf16_to_fp32(
    void* stream, void* x, void* w_zn, void* out,
    uint32_t T, uint32_t H, uint32_t E);
}

namespace vllm_ascend {

at::Tensor fused_shared_gate_dot_add(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const at::Tensor& shared_out,
    const at::Tensor& routed_out)
{
    uint32_t T = static_cast<uint32_t>(x.size(0));
    uint32_t H = static_cast<uint32_t>(x.size(1));
    at::Tensor out = at::empty_like(shared_out);
    if (T == 0) return out;
    void* p_x = x.data_ptr();
    void* p_w = w_gate.data_ptr();
    void* p_s = shared_out.data_ptr();
    void* p_r = routed_out.data_ptr();
    void* p_o = out.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("fused_shared_gate_dot_add");
    cmd.SetCustomHandler([=]() -> int {
        launch_fused_shared_gate_dot_add_bf16(stream, p_x, p_w, p_s, p_r, p_o, T, H, 48);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor fused_shared_gate_dot_add_meta(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const at::Tensor& shared_out,
    const at::Tensor& routed_out)
{
    return at::empty_like(shared_out);
}

at::Tensor router_aic_bf16_to_fp32(const at::Tensor& x, const at::Tensor& w_zn) {
    uint32_t T = static_cast<uint32_t>(x.size(0));
    uint32_t H = static_cast<uint32_t>(x.size(1));
    uint32_t E = static_cast<uint32_t>(w_zn.size(0));
    at::Tensor out = at::empty({T, E}, x.options().dtype(at::kFloat));
    if (T == 0) return out;
    void* p_x = x.data_ptr();
    void* p_w = w_zn.data_ptr();
    void* p_o = out.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("router_aic_bf16_to_fp32");
    cmd.SetCustomHandler([=]() -> int {
        launch_router_aic_bf16_to_fp32(stream, p_x, p_w, p_o, T, H, E);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor router_aic_bf16_to_fp32_meta(const at::Tensor& x, const at::Tensor& w_zn) {
    return at::empty({x.size(0), w_zn.size(0)}, x.options().dtype(at::kFloat));
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("fused_shared_gate_dot_add(Tensor x, Tensor w_gate, Tensor shared_out, Tensor routed_out) -> Tensor");
    ops.impl("fused_shared_gate_dot_add", torch::kPrivateUse1, &vllm_ascend::fused_shared_gate_dot_add);

    ops.def("router_aic_bf16_to_fp32(Tensor x, Tensor w_zn) -> Tensor");
    ops.impl("router_aic_bf16_to_fp32", torch::kPrivateUse1, &vllm_ascend::router_aic_bf16_to_fp32);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("fused_shared_gate_dot_add", &vllm_ascend::fused_shared_gate_dot_add_meta);
    ops.impl("router_aic_bf16_to_fp32", &vllm_ascend::router_aic_bf16_to_fp32_meta);
}
