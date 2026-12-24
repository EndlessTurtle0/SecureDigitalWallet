// CS426 SecureDigitalWallet — CUDA preprocessing kernel
// Parallel bilinear resize (H x W x 3 uint8 -> out_h x out_w float32, normalized, NCHW)
//
// Grid : dim3(ceil(out_h*out_w / 256), N)   -> blockIdx.y selects the image, blockIdx.x covers pixels
// Block: dim3(256)                           -> one thread computes one output pixel (3 channels)
// Every thread performs: bilinear sampling from the source image, scale 1/255, subtract mean, divide std.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void resize_normalize_kernel(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst,
    int n, int src_h, int src_w, int out_h, int out_w,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2)
{
    const int out_pixels = out_h * out_w;
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int img = blockIdx.y;

    if (img >= n || pixel >= out_pixels) {
        return;
    }

    const int oy = pixel / out_w;
    const int ox = pixel % out_w;

    // Half-pixel-center bilinear coordinates
    const float sy = (oy + 0.5f) * (float)src_h / (float)out_h - 0.5f;
    const float sx = (ox + 0.5f) * (float)src_w / (float)out_w - 0.5f;
    const int y0f = (int)floorf(sy);
    const int x0f = (int)floorf(sx);
    const float wy = sy - (float)y0f;
    const float wx = sx - (float)x0f;

    const int y0 = max(0, min(src_h - 1, y0f));
    const int x0 = max(0, min(src_w - 1, x0f));
    const int y1 = max(0, min(src_h - 1, y0f + 1));
    const int x1 = max(0, min(src_w - 1, x0f + 1));

    const unsigned char* base = src + (long)img * src_h * src_w * 3;
    const unsigned char* p00 = base + ((long)y0 * src_w + x0) * 3;
    const unsigned char* p01 = base + ((long)y0 * src_w + x1) * 3;
    const unsigned char* p10 = base + ((long)y1 * src_w + x0) * 3;
    const unsigned char* p11 = base + ((long)y1 * src_w + x1) * 3;

    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const float means[3] = {mean0, mean1, mean2};
    const float inv_stds[3] = {inv_std0, inv_std1, inv_std2};

    float* out_base = dst + (long)img * 3 * out_pixels + pixel;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float value = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
        out_base[(long)c * out_pixels] = (value / 255.0f - means[c]) * inv_stds[c];
    }
}

torch::Tensor resize_normalize(
    torch::Tensor images,
    int64_t out_h,
    int64_t out_w,
    double mean0, double mean1, double mean2,
    double std0, double std1, double std2)
{
    TORCH_CHECK(images.is_cuda(), "images must be a CUDA tensor");
    TORCH_CHECK(images.dtype() == torch::kUInt8, "images must be uint8 [N, H, W, 3]");
    TORCH_CHECK(images.dim() == 4 && images.size(3) == 3, "images must have shape [N, H, W, 3]");
    TORCH_CHECK(out_h > 0 && out_w > 0, "output size must be positive");

    const int n = (int)images.size(0);
    const int src_h = (int)images.size(1);
    const int src_w = (int)images.size(2);

    auto out = torch::empty({n, 3, out_h, out_w}, images.options().dtype(torch::kFloat32));

    const int out_pixels = (int)(out_h * out_w);
    const int threads = 256;
    const int blocks_x = (out_pixels + threads - 1) / threads;
    dim3 block(threads);
    dim3 grid(blocks_x, n);

    resize_normalize_kernel<<<grid, block>>>(
        images.data_ptr<unsigned char>(),
        out.data_ptr<float>(),
        n, src_h, src_w, (int)out_h, (int)out_w,
        (float)mean0, (float)mean1, (float)mean2,
        (float)(1.0 / std0), (float)(1.0 / std1), (float)(1.0 / std2));

    return out;
}
