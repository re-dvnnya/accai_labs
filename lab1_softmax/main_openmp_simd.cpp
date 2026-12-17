#include <omp.h>
#include <chrono>
#include <random>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

// Параллельная реализация Softmax на CPU с SIMD-векторизацией
void softmax_cpu_simd(
    const std::vector<float>& input,
    std::vector<float>& output,
    int M,
    int N
) {
    #pragma omp parallel for
    for (int i = 0; i < M; i++) {

        const int n = N;
        const float* in_row = input.data() + i * n;
        float* out_row = output.data() + i * n;

        // Находим максимальный элемент строки
        float max_value = in_row[0];
        #pragma omp simd
        for (int j = 1; j < n; j++) {
            if (in_row[j] > max_value) {
                max_value = in_row[j];
            }
        }

        // Вычисляем экспоненты с использованием SIMD
        #pragma omp simd
        for (int j = 0; j < n; j++) {
            out_row[j] = std::exp(in_row[j] - max_value);
        }

        float sum = 0.0f;

        // Суммируем экспоненты
        #pragma omp simd 
        for (int j = 0; j < n; j++) {
            sum += out_row[j];
        }

        // Нормализуем значения с использованием SIMD
        #pragma omp simd
        for (int j = 0; j < n; j++) {
            out_row[j] /= sum;
        }
    }
}

// Измеряет время выполнения Softmax и возвращает медиану
double measure_median(
    const std::vector<float>& input,
    std::vector<float>& output,
    int M,
    int N,
    int num_threads
) {
    omp_set_num_threads(num_threads);

    // Выполняем 5 прогревочных запусков
    for (int i = 0; i < 5; i++) {
        softmax_cpu_simd(input, output, M, N);
    }

    std::vector<double> times;
    times.reserve(21);

    for (int i = 0; i < 21; i++) {

        auto start = std::chrono::steady_clock::now();

        softmax_cpu_simd(input, output, M, N);

        auto end = std::chrono::steady_clock::now();

        std::chrono::duration<double, std::milli> elapsed = end - start;

        times.push_back(elapsed.count());
    }

    std::sort(times.begin(), times.end());

    // Возвращаем медиану измеренного времени
    return times[times.size() / 2];
}

int main() {
    int M = 1024;
    int N = 1024;

    std::vector<float> input(M * N);
    std::vector<float> output(M * N);

    std::mt19937 generator(42);

    std::uniform_real_distribution<float> distribution(-5.0f, 5.0f);

    for (int i = 0; i < M * N; i++) {
        input[i] = distribution(generator);
    }

    // Задаём количество потоков для эксперимента
    int thread_counts[] = {1, 2, 4};

    // Последовательно проверяем каждое количество потоков
    for (int threads : thread_counts) {

        double median_time = measure_median(
            input,
            output,
            M,
            N,
            threads
        );

        std::cout << "OpenMP + SIMD (" << threads << " threads): "
                  << median_time << " ms" << std::endl;
    }

    // Проверяем сумму элементов первой строки результата
    float sum = 0.0f;

    for (int j = 0; j < N; j++) {
        sum += output[j];
    }

    std::cout << "First row sum = " << sum << std::endl;

    return 0;
}