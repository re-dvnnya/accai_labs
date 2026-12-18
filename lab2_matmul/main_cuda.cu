#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdlib>

// Проверка ошибок CUDA
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = (call);                           \
        if (error != cudaSuccess) {                           \
            std::cerr << "CUDA error: "                       \
                      << cudaGetErrorString(error)            \
                      << " at line " << __LINE__ << std::endl;\
            std::exit(EXIT_FAILURE);                          \
        }                                                     \
    } while (0)

// Наивное CUDA-ядро: 1 поток вычисляет 1 элемент C[row, col]
__global__ void matmul_naive_kernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// CUDA-ядро с разделяемой памятью (Shared Memory Tiling)
constexpr int TILE_SIZE = 16;

__global__ void matmul_shared_kernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// CUDA-ядро с регистровым блокированием (2D Register Blocking)
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;

__global__ void matmul_regblock_kernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * (BN / TN) + tx;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    float acc[TM][TN] = {};
    float reg_a[TM];
    float reg_b[TN];

    const int num_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < num_tiles; t++) {
        const int k_base = t * BK;

        #pragma unroll
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 256;
            int a_r = idx / BK;
            int a_c = idx % BK;
            int g_r = block_row + a_r;
            int g_c = k_base + a_c;
            As[a_c][a_r] = (g_r < M && g_c < K) ? A[g_r * K + g_c] : 0.0f;
        }

        #pragma unroll
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 256;
            int b_r = idx / BN;
            int b_c = idx % BN;
            int g_r = k_base + b_r;
            int g_c = block_col + b_c;
            Bs[b_r][b_c] = (g_r < K && g_c < N) ? B[g_r * N + g_c] : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int m = 0; m < TM; m++) {
                reg_a[m] = As[k][ty * TM + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                reg_b[n] = Bs[k][tx * TN + n];
            }
            #pragma unroll
            for (int m = 0; m < TM; m++) {
                #pragma unroll
                for (int n = 0; n < TN; n++) {
                    acc[m][n] = fmaf(reg_a[m], reg_b[n], acc[m][n]);
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int g_r = block_row + ty * TM + m;
        if (g_r < M) {
            #pragma unroll
            for (int n = 0; n < TN; n++) {
                int g_c = block_col + tx * TN + n;
                if (g_c < N) {
                    C[g_r * N + g_c] = acc[m][n];
                }
            }
        }
    }
}

// Эталонная CPU-реализация для проверки корректности
void matmul_cpu_reference(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int K,
    int N
) {
    std::fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < M; i++) {
        const float* a_row = A.data() + i * K;
        float* c_row = C.data() + i * N;
        for (int k = 0; k < K; k++) {
            float a_ik = a_row[k];
            const float* b_row = B.data() + k * N;
            for (int j = 0; j < N; j++) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

void check_errors(
    const std::vector<float>& gpu_res,
    const std::vector<float>& cpu_ref,
    double& max_abs_error,
    double& max_rel_error
) {
    max_abs_error = 0.0;
    max_rel_error = 0.0;
    for (size_t i = 0; i < gpu_res.size(); i++) {
        double r = static_cast<double>(cpu_ref[i]);
        double d = std::abs(static_cast<double>(gpu_res[i]) - r);
        max_abs_error = std::max(max_abs_error, d);
        max_rel_error = std::max(max_rel_error, d / std::max(std::abs(r), 1e-6));
    }
}

template <typename LaunchFn>
float benchmark_kernel(LaunchFn launch, cudaEvent_t start, cudaEvent_t stop, int warmup_runs, int timed_runs) {
    for (int i = 0; i < warmup_runs; i++) {
        launch();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times;
    times.reserve(timed_runs);

    for (int i = 0; i < timed_runs; i++) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        times.push_back(elapsed);
    }

    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    std::cout << "GPU: " << props.name << std::endl;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int sizes[] = {64, 128, 256, 512, 1024, 2048, 4096, 8192};

    for (int N : sizes) {
        int warmup_runs = (N <= 1024) ? 5 : (N <= 2048 ? 3 : 2);
        int timed_runs  = (N <= 1024) ? 21 : (N <= 2048 ? 9 : (N == 4096 ? 5 : 3));

        std::vector<float> h_A(N * N);
        std::vector<float> h_B(N * N);
        std::vector<float> h_C(N * N);

        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
        for (int i = 0; i < N * N; i++) h_A[i] = distribution(generator);
        for (int i = 0; i < N * N; i++) h_B[i] = distribution(generator);

        float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
        size_t bytes = h_A.size() * sizeof(float);

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_A), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_B), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_C), bytes));

        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

        bool run_ref = (N <= 1024);
        std::vector<float> h_ref;
        if (run_ref) {
            h_ref.resize(N * N);
            matmul_cpu_reference(h_A, h_B, h_ref, N, N, N);
        }

        std::cout << "\n=== Size " << N << "x" << N << "x" << N << " ===" << std::endl;

        // CUDA Naive
        {
            dim3 block(16, 16);
            dim3 grid((N + 15) / 16, (N + 15) / 16);
            float t = benchmark_kernel([&]() {
                matmul_naive_kernel<<<grid, block>>>(d_A, d_B, d_C, N, N, N);
            }, start, stop, warmup_runs, timed_runs);

            CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
            std::cout << "CUDA Naive:            " << t << " ms";
            if (run_ref) {
                double max_abs, max_rel;
                check_errors(h_C, h_ref, max_abs, max_rel);
                std::cout << " | max_abs=" << max_abs << ", max_rel=" << max_rel;
            }
            std::cout << std::endl;
        }

        // CUDA Shared Memory
        {
            dim3 block(TILE_SIZE, TILE_SIZE);
            dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
            float t = benchmark_kernel([&]() {
                matmul_shared_kernel<<<grid, block>>>(d_A, d_B, d_C, N, N, N);
            }, start, stop, warmup_runs, timed_runs);

            CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
            std::cout << "CUDA Shared Memory:    " << t << " ms";
            if (run_ref) {
                double max_abs, max_rel;
                check_errors(h_C, h_ref, max_abs, max_rel);
                std::cout << " | max_abs=" << max_abs << ", max_rel=" << max_rel;
            }
            std::cout << std::endl;
        }

        // CUDA Register Blocking
        {
            dim3 block(BN / TN, BM / TM);
            dim3 grid((N + BN - 1) / BN, (N + BM - 1) / BM);
            float t = benchmark_kernel([&]() {
                matmul_regblock_kernel<<<grid, block>>>(d_A, d_B, d_C, N, N, N);
            }, start, stop, warmup_runs, timed_runs);

            CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
            std::cout << "CUDA Register Blocking:" << t << " ms";
            if (run_ref) {
                double max_abs, max_rel;
                check_errors(h_C, h_ref, max_abs, max_rel);
                std::cout << " | max_abs=" << max_abs << ", max_rel=" << max_rel;
            }
            std::cout << std::endl;
        }

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}
