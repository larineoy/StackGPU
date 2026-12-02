// sgemm_tiled.cu
// Kernel 1 (global-memory coalesced) vs Kernel 2 (shared-memory tiling)
//
// Convention (same as the blog post):
//   A is M x N, B is N x K, C is M x K, all row-major.
//   C = alpha * (A @ B) + beta * C
//
// Build:  nvcc -O3 -arch=native sgemm_tiled.cu -o sgemm_tiled
//         (on older CUDA, replace -arch=native with your GPU, e.g. -arch=sm_86)
// Run:    ./sgemm_tiled            (benchmarks at 4096)
//         ./sgemm_tiled 2048       (benchmarks at 2048; must be a multiple of 32)

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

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

// ---------------------------------------------------------------------------
// Kernel 1: global memory coalescing (the "right side" of your first diagram)
// ---------------------------------------------------------------------------
template <const uint BLOCK_SIZE>
__global__ void sgemm_coalesced(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                int M, int N, int K, float alpha, float beta) {
    const uint row    = blockIdx.y * BLOCK_SIZE + (threadIdx.x / BLOCK_SIZE);
    const uint column = blockIdx.x * BLOCK_SIZE + (threadIdx.x % BLOCK_SIZE);

    if (row < M && column < K) {
        float cumulative_sum = 0.0f;
        for (int n = 0; n < N; n++) {
            cumulative_sum += A[row * N + n] * B[n * K + column];
        }
        C[row * K + column] = alpha * cumulative_sum + beta * C[row * K + column];
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: shared memory tiling (straight from the post)
// NOTE: no bounds checks -> M, N, K must be multiples of TILE_SIZE.
// ---------------------------------------------------------------------------
template <const uint TILE_SIZE>
__global__ void sgemm_tiled_shared(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                   int M, int N, int K, float alpha, float beta) {
    __shared__ float sharedA[TILE_SIZE * TILE_SIZE];
    __shared__ float sharedB[TILE_SIZE * TILE_SIZE];

    // Which tile of C this block owns
    const uint block_row    = blockIdx.y;
    const uint block_column = blockIdx.x;

    // Thread position inside the tile (1-D -> 2-D remap)
    const uint ty = threadIdx.x / TILE_SIZE;
    const uint tx = threadIdx.x % TILE_SIZE;

    // Move pointers to the start of this block's tiles
    A += block_row * TILE_SIZE * N;                                   // down block_row tiles
    B += block_column * TILE_SIZE;                                    // right block_column tiles
    C += (block_row * TILE_SIZE * K) + (block_column * TILE_SIZE);    // down, then right

    const uint num_tiles = CEIL_DIV(N, TILE_SIZE);
    float cumulative_sum = 0.0f;

    for (int t = 0; t < num_tiles; t++) {
        // Phase 1: each thread loads one element of A and one of B (both coalesced)
        sharedA[ty * TILE_SIZE + tx] = A[ty * N + tx];
        sharedB[ty * TILE_SIZE + tx] = B[ty * K + tx];

        __syncthreads();   // wait until the whole tile is loaded

        // Phase 2: dot product of a row of sharedA and a column of sharedB
        for (int i = 0; i < TILE_SIZE; i++) {
            cumulative_sum += sharedA[ty * TILE_SIZE + i] * sharedB[i * TILE_SIZE + tx];
        }

        __syncthreads();   // don't overwrite tiles while others still read them

        A += TILE_SIZE;        // next tile of A: move right
        B += TILE_SIZE * K;    // next tile of B: move down
    }

    C[ty * K + tx] = (alpha * cumulative_sum) + (beta * C[ty * K + tx]);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
static void cpu_sgemm(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C,
                      int M, int N, int K, float alpha, float beta) {
    std::vector<float> acc((size_t)M * K, 0.0f);
    // m-n-k loop order so the inner loop walks memory contiguously (fast on CPU)
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float a = A[(size_t)m * N + n];
            for (int k = 0; k < K; k++)
                acc[(size_t)m * K + k] += a * B[(size_t)n * K + k];
        }
    for (size_t i = 0; i < acc.size(); i++) C[i] = alpha * acc[i] + beta * C[i];
}

static void fill_random(std::vector<float>& v) {
    for (auto& x : v) x = (float)rand() / RAND_MAX * 2.0f - 1.0f;   // [-1, 1]
}

enum KernelId { COALESCED = 1, TILED = 2 };
constexpr uint TILE = 32;

static void launch(KernelId id, const float* dA, const float* dB, float* dC,
                   int M, int N, int K, float alpha, float beta) {
    dim3 blockDim(TILE * TILE);                         // 1024 threads, 1-D
    dim3 gridDim(CEIL_DIV(K, TILE), CEIL_DIV(M, TILE)); // x -> columns of C, y -> rows of C
    if (id == COALESCED)
        sgemm_coalesced<TILE><<<gridDim, blockDim>>>(dA, dB, dC, M, N, K, alpha, beta);
    else
        sgemm_tiled_shared<TILE><<<gridDim, blockDim>>>(dA, dB, dC, M, N, K, alpha, beta);
    CUDA_CHECK(cudaGetLastError());
}

// Returns true if the GPU result matches the CPU reference
static bool verify(KernelId id, int S) {
    const int M = S, N = S, K = S;
    const float alpha = 1.0f, beta = 0.5f;   // beta != 0 so the C read path is tested too
    std::vector<float> A((size_t)M * N), B((size_t)N * K), C((size_t)M * K), ref;
    fill_random(A); fill_random(B); fill_random(C);
    ref = C;

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, C.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch(id, dA, dB, dC, M, N, K, alpha, beta);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cpu_sgemm(A, B, ref, M, N, K, alpha, beta);

    bool ok = true;
    for (size_t i = 0; i < C.size(); i++) {
        float diff = fabsf(C[i] - ref[i]);
        if (diff > 1e-3f * fmaxf(1.0f, fabsf(ref[i]))) {
            printf("  mismatch at (%zu, %zu): gpu=%f cpu=%f\n", i / K, i % K, C[i], ref[i]);
            ok = false;
            break;
        }
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return ok;
}

// Returns GFLOP/s
static double benchmark(KernelId id, int S, int reps = 10) {
    const int M = S, N = S, K = S;
    float *dA, *dB, *dC;
    size_t bytes = (size_t)S * S * sizeof(float);
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    std::vector<float> h((size_t)S * S);
    fill_random(h);
    CUDA_CHECK(cudaMemcpy(dA, h.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, h.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, bytes));

    launch(id, dA, dB, dC, M, N, K, 1.0f, 0.0f);   // warm-up
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < reps; r++) launch(id, dA, dB, dC, M, N, K, 1.0f, 0.0f);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= reps;

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 2.0 * M * N * K / (ms * 1e-3) / 1e9;   // 2 flops (mul + add) per inner step
}

int main(int argc, char** argv) {
    int S = (argc > 1) ? atoi(argv[1]) : 4096;
    if (S % TILE != 0) {
        fprintf(stderr, "Size must be a multiple of %u (the tiled kernel has no bounds checks)\n", TILE);
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n\n", prop.name);

    const int verify_size = 512;   // small enough for the CPU reference to be quick
    printf("Correctness check (%dx%d):\n", verify_size, verify_size);
    printf("  Kernel 1 (coalesced): %s\n", verify(COALESCED, verify_size) ? "PASS" : "FAIL");
    printf("  Kernel 2 (tiled smem): %s\n\n", verify(TILED, verify_size) ? "PASS" : "FAIL");

    printf("Benchmark (%dx%d):\n", S, S);
    double g1 = benchmark(COALESCED, S);
    double g2 = benchmark(TILED, S);
    printf("  Kernel 1 (coalesced):  %8.1f GFLOP/s\n", g1);
    printf("  Kernel 2 (tiled smem): %8.1f GFLOP/s  (%.2fx)\n", g2, g2 / g1);
    return 0;
}
