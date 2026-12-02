// gemm_2d_registertiling_bf16.cu
// 2D Register Tiling GEMM for BF16 (accumulates in FP32) + test harness
//
// Convention: A is M x N, B is N x K, C is M x K, all row-major.
//             C = alpha * (A @ B) + beta * C
//
// Build:  nvcc -O3 -arch=native gemm_2d_registertiling_bf16.cu -o gemm_2d
//         (BF16 needs sm_80+ for best results; on older CUDA use e.g. -arch=sm_86)
// Run:    ./gemm_2d            (benchmarks at 4096)
//         ./gemm_2d 8192       (size must be a multiple of 128: the kernel has no bounds checks)

#include <iostream>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <vector>
#include <cstdio>

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err__), __FILE__, __LINE__);             \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/**
 * @brief 2D Register Tiling GEMM for BF16 (accumulates in FP32).
 */
template <const uint TILE_SIZE_M, const uint TILE_SIZE_N, const uint TILE_SIZE_K, const uint ROWS_PER_THREAD, const uint COLS_PER_THREAD>
__global__ void gemm_2D_registertiling_bf16(const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, float alpha, float beta) {
    // Allocate shared memory
    __shared__ __nv_bfloat16 sharedA[TILE_SIZE_M * TILE_SIZE_N];
    __shared__ __nv_bfloat16 sharedB[TILE_SIZE_N * TILE_SIZE_K];

    // Identify the tile of C this thread block is responsible for
    const uint block_row = blockIdx.y;
    const uint block_column = blockIdx.x;

    // Calculate position of thread within tile (Remapping from 1-D to 2-D) Note --> Each thread is a grid in itself hanlding ROWS_PER_THREAD x COLS_PER_THREAD
    const uint ty = threadIdx.x / (TILE_SIZE_K / COLS_PER_THREAD);
    const uint tx = threadIdx.x % (TILE_SIZE_K / COLS_PER_THREAD);

    // Move pointers from A[0], B[0] and C[0] to the starting positions of the tile
    A += block_row * TILE_SIZE_M * N;                                  // Move pointer (block_row * TILE_SIZE_M) rows down
    B += block_column * TILE_SIZE_K;                                   // Move pointer (block_column * TILE_SIZE_K) columns to the right
    C += (block_row * TILE_SIZE_M * K) + (block_column * TILE_SIZE_K); // Move pointer (block_row * TILE_SIZE_M * K) rows down then (block_column * TILE_SIZE_K) columns to the right

    // Calculate position of thread within shared memory tile (To be used while loading into proper postions in smem)
    const uint smem_ty_A = threadIdx.x / TILE_SIZE_N;
    const uint smem_tx_A = threadIdx.x % TILE_SIZE_N;

    const uint smem_ty_B = threadIdx.x / TILE_SIZE_K;
    const uint smem_tx_B = threadIdx.x % TILE_SIZE_K;

    // Total results calculated by a single tile in C
    const uint total_results_per_tile = TILE_SIZE_M * TILE_SIZE_K;
    // Calculate total threads needed per block
    const uint num_threads_per_block = total_results_per_tile / (ROWS_PER_THREAD * COLS_PER_THREAD);

    // Calculate the srides for loading sharedA and sharedB from GMEM.
    // Threads are assigned across columns and will walk down rows using these strides.
    // At each offset step, threads in a warp access the same row, but different columns,
    // which are contiguous in row-major layout so this achieves coalesced global loads.
    const uint strideA = num_threads_per_block / TILE_SIZE_N;
    const uint strideB = num_threads_per_block / TILE_SIZE_K;

    // Calculate how many tiles we have
    const uint num_tiles = CEIL_DIV(N, TILE_SIZE_N);
    float thread_results[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f};
    __nv_bfloat16 reg_m[ROWS_PER_THREAD] = {};
    __nv_bfloat16 reg_k[COLS_PER_THREAD] = {};

    // Outer loop iterate over tiles
    for (int t = 0; t < num_tiles; t++) {
        // Loop to load SMEM tiles
        for (int load_offset = 0; load_offset < TILE_SIZE_M; load_offset+=strideA) {
            sharedA[(smem_ty_A + load_offset) * TILE_SIZE_N + smem_tx_A] =
                A[(smem_ty_A + load_offset) * N + smem_tx_A]; // Remember A is already offset at the start of the tile so
                                                             // we only index locally. Thats the beauty of it!!
        }
        for (int load_offset = 0; load_offset < TILE_SIZE_N; load_offset+=strideB) {
            sharedB[(smem_ty_B + load_offset) * TILE_SIZE_K + smem_tx_B] =
                B[(smem_ty_B + load_offset) * K + smem_tx_B];
        }
        __syncthreads();

        // Outer loop over shared dimension N
        for (int i = 0; i < TILE_SIZE_N; i++) {
            // Load into registers one col from sharedA and one row from sharedB
            for (int row = 0; row < ROWS_PER_THREAD; row++) {
                uint global_smem_row_idx = ty * ROWS_PER_THREAD + row;
                reg_m[row] = sharedA[global_smem_row_idx * TILE_SIZE_N + i];
            }
            for (int col = 0; col < COLS_PER_THREAD; col++) {
                uint global_smem_col_idx = tx * COLS_PER_THREAD + col;
                reg_k[col] = sharedB[i * TILE_SIZE_K + global_smem_col_idx];
            }

            // Calculate outer product between reg_m and reg_k to produce the partial results matrix of the thread
            for (uint m = 0; m < ROWS_PER_THREAD; m++) {
                float am = __bfloat162float(reg_m[m]);
                for (uint k = 0; k < COLS_PER_THREAD; k++) {
                    thread_results[m * COLS_PER_THREAD + k] += am * __bfloat162float(reg_k[k]); // --> (ROWS_PER_THREAD x COLS_PER_THREAD) matrix
                }
            }
        }
        __syncthreads();

        A += TILE_SIZE_N; // Move right
        B += TILE_SIZE_N * K; // Move down
    }
    // Write results of the thread back to C
    for (uint row = 0; row < ROWS_PER_THREAD; row++) {
        for (uint col = 0; col < COLS_PER_THREAD; col++) {
            uint global_row_idx = ty * ROWS_PER_THREAD + row;
            uint global_col_idx = tx * COLS_PER_THREAD + col;
            C[global_row_idx * K + global_col_idx] = __float2bfloat16_rn(
                alpha * thread_results[row * COLS_PER_THREAD + col] + beta * __bfloat162float(C[global_row_idx * K + global_col_idx]));
        }
    }
}

// ===========================================================================
// Test harness
// ===========================================================================

// Kernel configuration (same as the blog post)
constexpr uint TM = 128;   // TILE_SIZE_M
constexpr uint TN = 8;     // TILE_SIZE_N (shared dimension chunk)
constexpr uint TK = 128;   // TILE_SIZE_K
constexpr uint RPT = 8;    // ROWS_PER_THREAD
constexpr uint CPT = 8;    // COLS_PER_THREAD
constexpr uint THREADS = (TM * TK) / (RPT * CPT);   // = 256

static void launch(const __nv_bfloat16* dA, const __nv_bfloat16* dB, __nv_bfloat16* dC,
                   int M, int N, int K, float alpha, float beta) {
    dim3 blockDim(THREADS);
    dim3 gridDim(CEIL_DIV(K, TK), CEIL_DIV(M, TM));   // x -> columns of C, y -> rows of C
    gemm_2D_registertiling_bf16<TM, TN, TK, RPT, CPT><<<gridDim, blockDim>>>(dA, dB, dC, M, N, K, alpha, beta);
    CUDA_CHECK(cudaGetLastError());
}

static void fill_random_bf16(std::vector<__nv_bfloat16>& v) {
    for (auto& x : v) x = __float2bfloat16((float)rand() / RAND_MAX * 2.0f - 1.0f);   // [-1, 1]
}

// CPU reference in FP32, using the same BF16-rounded inputs the GPU sees
static void cpu_gemm(const std::vector<__nv_bfloat16>& A, const std::vector<__nv_bfloat16>& B,
                     const std::vector<__nv_bfloat16>& C_in, std::vector<float>& ref,
                     int M, int N, int K, float alpha, float beta) {
    std::vector<float> acc((size_t)M * K, 0.0f);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float a = __bfloat162float(A[(size_t)m * N + n]);
            for (int k = 0; k < K; k++)
                acc[(size_t)m * K + k] += a * __bfloat162float(B[(size_t)n * K + k]);
        }
    ref.resize(acc.size());
    for (size_t i = 0; i < acc.size(); i++)
        ref[i] = alpha * acc[i] + beta * __bfloat162float(C_in[i]);
}

static bool verify(int S) {
    const int M = S, N = S, K = S;
    const float alpha = 1.0f, beta = 0.5f;   // beta != 0 so the C read path is tested too
    std::vector<__nv_bfloat16> A((size_t)M * N), B((size_t)N * K), C((size_t)M * K);
    fill_random_bf16(A); fill_random_bf16(B); fill_random_bf16(C);
    std::vector<float> ref;
    cpu_gemm(A, B, C, ref, M, N, K, alpha, beta);

    __nv_bfloat16 *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, A.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dB, B.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dC, C.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, C.data(), C.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    launch(dA, dB, dC, M, N, K, alpha, beta);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // BF16 output has ~3 significant digits, so the tolerance is looser than FP32
    bool ok = true;
    for (size_t i = 0; i < C.size(); i++) {
        float gpu = __bfloat162float(C[i]);
        if (fabsf(gpu - ref[i]) > 1e-2f * fmaxf(1.0f, fabsf(ref[i]))) {
            printf("  mismatch at (%zu, %zu): gpu=%f cpu=%f\n", i / K, i % K, gpu, ref[i]);
            ok = false;
            break;
        }
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return ok;
}

static double benchmark(int S, int reps = 10) {
    const int M = S, N = S, K = S;
    size_t count = (size_t)S * S;
    std::vector<__nv_bfloat16> h(count);
    fill_random_bf16(h);

    __nv_bfloat16 *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dB, count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dC, count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(dA, h.data(), count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, h.data(), count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, count * sizeof(__nv_bfloat16)));

    launch(dA, dB, dC, M, N, K, 1.0f, 0.0f);   // warm-up
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < reps; r++) launch(dA, dB, dC, M, N, K, 1.0f, 0.0f);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= reps;

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 2.0 * M * N * K / (ms * 1e-3) / 1e9;   // GFLOP/s
}

int main(int argc, char** argv) {
    int S = (argc > 1) ? atoi(argv[1]) : 4096;
    if (S % TM != 0 || S % TK != 0 || S % TN != 0) {
        fprintf(stderr, "Size must be a multiple of %u (the kernel has no bounds checks)\n", TM);
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Config: block tile %ux%u, TILE_SIZE_N=%u, thread tile %ux%u, %u threads/block\n\n",
           TM, TK, TN, RPT, CPT, THREADS);

    const int verify_size = 512;   // small enough for the CPU reference to be quick
    printf("Correctness check (%dx%d): %s\n\n", verify_size, verify_size,
           verify(verify_size) ? "PASS" : "FAIL");

    double g = benchmark(S);
    printf("Benchmark (%dx%d): %.1f GFLOP/s\n", S, S, g);
    return 0;
}
