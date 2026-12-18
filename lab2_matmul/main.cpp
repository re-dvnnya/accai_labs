#include <chrono>
#include <random>
#include <iostream>
#include <vector>
#include <algorithm>

// Последовательная реализация умножения матриц C = A * B на CPU
void matmul_cpu(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M,
    int K,
    int N
) {
    for (int i = 0; i < M; i++) {
        const float* a_row = A.data() + i * K;
        float* c_row = C.data() + i * N;

        for (int j = 0; j < N; j++) {
            float sum = 0.0f;

            for (int k = 0; k < K; k++) {
                sum += a_row[k] * B[k * N + j];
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
    int N
) {

    for (int i = 0; i < 3; i++) {
        matmul_cpu(A, B, C, M, K, N);
    }

    std::vector<double> times;
    times.reserve(7);

    for (int i = 0; i < 7; i++) {
        auto start = std::chrono::steady_clock::now();

        matmul_cpu(A, B, C, M, K, N);

        auto end = std::chrono::steady_clock::now();

        std::chrono::duration<double, std::milli> elapsed = end - start;
        times.push_back(elapsed.count());
    }

    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main() {
    int sizes[] = {64, 128, 256, 512, 1024, 2048};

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

        double median_time = measure_median(A, B, C, N, N, N);

        std::cout << "Size " << N << "x" << N << "x" << N << " Naive CPU: " << median_time << " ms" << std::endl;
    }

    return 0;
}
