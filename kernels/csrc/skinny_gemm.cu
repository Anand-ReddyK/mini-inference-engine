#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = 8; // 256 threads/block -> 8 output rows n per block
    template <int M>
    __global__ void skinny_gemm_fp16_kernel(
        const __half* __restrict__ x,       // [M, K]
        const __half* __restrict__ weight,  // [N, K]
        const __half* __restrict__ bias,    // [N] or nullptr
        __half* __restrict__ out,           // [M, N]
        int N,
        int K
    ) {
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        const int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;

        if (n >= N){
            return;
        }

        // M accumulators help in FP32 registers to preserve precision across K
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = 0.0f;
        }

        const int K2 = K / 2;
        const __half2* w_row2 = reinterpret_cast<const __half2*>(weight + static_cast<size_t>(n) * K);

        for (int idx = lane_id; idx < K2; idx += WARP_SIZE) {
            // Read weight[n, 2*idx : 2*idx+2] once and reuse across all M batch rows
            const __half2 w2 = __ldg(w_row2 + idx);
            const float2 wf = __half22float2(w2);

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const __half2* x_row2 = reinterpret_cast<const __half2*>(x + static_cast<size_t>(m) * K);
                const __half2 x2 = __ldg(x_row2 + idx);
                const float2 xf = __half22float2(x2);
                acc[m] = fmaf(xf.x, wf.x, acc[m]);
                acc[m] = fmaf(xf.y, wf.y, acc[m]);
            }
        }

        // Warp-level tree reduction across 32 lanes for each of the M batch rows
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                acc[m] += __shfl_down_sync(0xffffffff, acc[m], offset);
            }
        }

        if (lane_id == 0) {
            const float b = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                out[static_cast<size_t>(m) * N + n] = __float2half(acc[m] + b);
            }
        }
    }

    template <int M>
    void launch_skinny_gemm(
        const torch::Tensor& x,
        const torch::Tensor& weight,
        const c10::optional<torch::Tensor>& bias,
        torch::Tensor& out,
        int N,
        int K
    ) {
        const dim3 block(WARP_SIZE * WARPS_PER_BLOCK);
        const dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

        const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
        const __half* w_ptr = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
        const __half* b_ptr = bias.has_value() ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>()) : nullptr;
        __half* out_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

        skinny_gemm_fp16_kernel<M><<<grid, block>>>(x_ptr, w_ptr, b_ptr, out_ptr, N, K);
    }
} // namespace

torch::Tensor skinny_gemm_fp16(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat16 && weight.dtype() == torch::kFloat16, "skinny_gemm_fp16 requires float16 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "x and weight must be contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "x must be [M, K] and weight must be [N, K]");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(weight.size(0));

    TORCH_CHECK(weight.size(1) == K, "weight.size(1) must match x.size(1)");
    TORCH_CHECK(K % 2 == 0, "K must be even for half2 vectorized loads");
    TORCH_CHECK(M >= 2 && M <= 16, "skinny_gemm_fp16 supports 2 <= M <= 16");

    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda() && bias->dtype() == torch::kFloat16 && bias->is_contiguous(), "bias must be a contiguous CUDA float16 tensor");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == N, "bias must be of shape [N]");
    }

    auto out = torch::empty({M, N}, x.options());

    switch (M) {
        case 2: launch_skinny_gemm<2>(x, weight, bias, out, N, K); break;
        case 3: launch_skinny_gemm<3>(x, weight, bias, out, N, K); break;
        case 4: launch_skinny_gemm<4>(x, weight, bias, out, N, K); break;
        case 5: launch_skinny_gemm<5>(x, weight, bias, out, N, K); break;
        case 6: launch_skinny_gemm<6>(x, weight, bias, out, N, K); break;
        case 7: launch_skinny_gemm<7>(x, weight, bias, out, N, K); break;
        case 8: launch_skinny_gemm<8>(x, weight, bias, out, N, K); break;
        case 9: launch_skinny_gemm<9>(x, weight, bias, out, N, K); break;
        case 10: launch_skinny_gemm<10>(x, weight, bias, out, N, K); break;
        case 11: launch_skinny_gemm<11>(x, weight, bias, out, N, K); break;
        case 12: launch_skinny_gemm<12>(x, weight, bias, out, N, K); break;
        case 13: launch_skinny_gemm<13>(x, weight, bias, out, N, K); break;
        case 14: launch_skinny_gemm<14>(x, weight, bias, out, N, K); break;
        case 15: launch_skinny_gemm<15>(x, weight, bias, out, N, K); break;
        case 16: launch_skinny_gemm<16>(x, weight, bias, out, N, K); break;
        default: TORCH_CHECK(false, "Unsupported M value: ", M);
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("skinny_gemm_fp16", &skinny_gemm_fp16, "Skinny-M FP16 GEMM (2 <= M <= 16)");
}