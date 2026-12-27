#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" {
void launch_hc_aic_wup_bf16(
    void* stream, void* ws_act, void* w_up_zn, void* ws_gate,
    uint32_t T, uint32_t D, uint32_t R);
void launch_hc_aic_wdown_ksplit(
    void* stream, void* ws_norm, void* w_down_zn, void* ws_down,
    uint32_t T, uint32_t D, uint32_t R_in);
void launch_hc_aiv_silu_inject_ksplit(
    void* stream, void* ws_down, void* ws_act, void* inj_out,
    uint32_t T, uint32_t R, uint32_t R_in, uint32_t uc);
}

namespace vllm_ascend {

at::Tensor hc_aic_wup_bf16(const at::Tensor& act, const at::Tensor& w_up_zn) {
    uint32_t T = static_cast<uint32_t>(act.size(0));
    uint32_t R = static_cast<uint32_t>(act.size(1));
    uint32_t D = static_cast<uint32_t>(w_up_zn.size(0));
    at::Tensor out = at::empty({T, D}, act.options());
    if (T == 0) return out;
    void* p_act = act.data_ptr();
    void* p_wu = w_up_zn.data_ptr();
    void* p_out = out.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aic_wup_bf16");
    cmd.SetCustomHandler([=]() -> int {
        launch_hc_aic_wup_bf16(stream, p_act, p_wu, p_out, T, D, R);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor hc_aic_wup_bf16_meta(const at::Tensor& act, const at::Tensor& w_up_zn) {
    return at::empty({act.size(0), w_up_zn.size(0)}, act.options());
}

std::tuple<at::Tensor, at::Tensor> hc_aic_wdown_silu_inject_bf16(
    const at::Tensor& x_norm,
    const at::Tensor& w_down_zn,
    int64_t R,
    bool use_combine)
{
    uint32_t T = static_cast<uint32_t>(x_norm.size(0));
    uint32_t D = static_cast<uint32_t>(x_norm.size(1));
    uint32_t R_in = static_cast<uint32_t>(w_down_zn.size(0));
    uint32_t R_u = static_cast<uint32_t>(R);
    uint32_t uc = use_combine ? 1 : 0;

    at::Tensor act = at::empty({T, R_u}, x_norm.options());
    at::Tensor inj = at::empty({T, 4}, x_norm.options());
    if (T == 0) return std::make_tuple(act, inj);

    at::Tensor ws_down = at::empty({4, T, R_in}, x_norm.options().dtype(at::kFloat));
    void* p_xn = x_norm.data_ptr();
    void* p_wd = w_down_zn.data_ptr();
    void* p_ws = ws_down.data_ptr();
    void* p_act = act.data_ptr();
    void* p_inj = inj.data_ptr();
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aic_wdown_silu_inject_bf16");
    cmd.SetCustomHandler([=]() -> int {
        launch_hc_aic_wdown_ksplit(stream, p_xn, p_wd, p_ws, T, D, R_in);
        launch_hc_aiv_silu_inject_ksplit(stream, p_ws, p_act, p_inj, T, R_u, R_in, uc);
        return 0;
    });
    cmd.Run();
    return std::make_tuple(act, inj);
}

std::tuple<at::Tensor, at::Tensor> hc_aic_wdown_silu_inject_bf16_meta(
    const at::Tensor& x_norm,
    const at::Tensor& w_down_zn,
    int64_t R,
    bool use_combine)
{
    return std::make_tuple(
        at::empty({x_norm.size(0), R}, x_norm.options()),
        at::empty({x_norm.size(0), 4}, x_norm.options()));
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("hc_aic_wup_bf16(Tensor act, Tensor w_up_zn) -> Tensor");
    ops.impl("hc_aic_wup_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aic_wup_bf16);

    ops.def("hc_aic_wdown_silu_inject_bf16(Tensor x_norm, Tensor w_down_zn, int R, bool use_combine) -> (Tensor, Tensor)");
    ops.impl("hc_aic_wdown_silu_inject_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aic_wdown_silu_inject_bf16);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("hc_aic_wup_bf16", &vllm_ascend::hc_aic_wup_bf16_meta);
    ops.impl("hc_aic_wdown_silu_inject_bf16", &vllm_ascend::hc_aic_wdown_silu_inject_bf16_meta);
}
