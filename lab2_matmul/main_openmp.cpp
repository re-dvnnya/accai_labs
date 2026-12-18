#include <omp.h>
#include <chrono>
#include <random>
#include <iostream>
#include <vector>
#include <algorithm>

// Параллельная реализация умножения матриц на CPU с OpenMP
void matmul_cpu_omp(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int K,
    int N
) {
    #pragma omp parallel for
    for (int i = 0; i < M; i++) {
        const int k_dim = K;
        const int n_dim = N;
        const float* a_row = A.data() + i * k_dim;
        float* c_row = C.data() + i * n_dim;

        for (int j = 0; j < n_dim; j++) {
            float sum = 0.0f;

            for (int k = 0; k < k_dim; k++) {
                sum += a_row[k] * B[k * n_dim + j];
            }

            c_row[j] = sum;
        }
    }
}

// Измеряет время выполнения Matmul и возвращает медиану (мс)
double measure_median(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int K,
    int N,
    int num_threads
) {
    omp_set_num_threads(num_threads);

    for (int i = 0; i < 3; i++) {
        matmul_cpu_omp(A, B, C, M, K, N);
    }

    std::vector<double> times;
    times.reserve(7);

    for (int i = 0; i < 7; i++) {
        auto start = std::chrono::steady_clock::now();

        matmul_cpu_omp(A, B, C, M, K, N);

        auto end = std::chrono::steady_clock::now();

        std::chrono::duration<double, std::milli> elapsed = end - start;
        times.push_back(elapsed.count());
    }

    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    int sizes[] = {64, 128, 256, 512, 1024, 2048};
    int thread_counts[] = {1, 2, 4};

    for (int N : sizes) {
        std::vector<float> A(N * N);
        std::vector<float> B(N * N);
        std::vector<float> C(N * N, 0.0f);

        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(0.0f, 1.0f);

        for (int i = 0; i < N * N; i++) {
            A[i] = distribution(generator);
        }
        for (int i = 0; i < N * N; i++) {
            B[i] = distribution(generator);
        }
        
        std::cout << "=== Size " << N << "x" << N << "x" << N << " ===" << std::endl;

        for (int threads : thread_counts) {
            double median_time = measure_median(A, B, C, N, N, N, threads);

            std::cout << "OpenMP (" << threads << " threads): " << median_time << " ms" << std::endl;
        }
    }

    return 0;
}
