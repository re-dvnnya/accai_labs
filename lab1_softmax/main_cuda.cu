#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdlib>

// Количество потоков в одном CUDA-блоке
constexpr int BLOCK_SIZE = 256;

// Проверка ошибок CUDA
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = (call);                           \
        if (error != cudaSuccess) {                           \
            std::cerr << "CUDA error: "                        \
                      << cudaGetErrorString(error)            \
                      << std::endl;                           \
            std::exit(EXIT_FAILURE);                          \
        }                                                     \
    } while (0)


// CUDA-ядро Softmax
__global__ void softmax_kernel(
    const float* input,
    float* output,
    int M,
    int N
) {
    // Номер строки, которую обрабатывает блок
    int row = blockIdx.x;

    // Номер потока внутри блока
    int tid = threadIdx.x;

    if (row >= M) return;

    int row_offset = row * N;

    // Общая память для обмена данными между потоками блока
    __shared__ float shared[BLOCK_SIZE];

    float local_max = -FLT_MAX;

    for (int j = tid; j < N; j += blockDim.x) {
        local_max = fmaxf(
            local_max,
            input[row_offset + j]
        );
    }

    shared[tid] = local_max;

    __syncthreads();

    // Редукция максимума внутри блока
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {

        if (tid < stride) {
            shared[tid] = fmaxf(
                shared[tid],
                shared[tid + stride]
            );
        }

        __syncthreads();
    }

    float max_value = shared[0];
    __syncthreads();
    
    float local_sum = 0.0f;

    for (int j = tid; j < N; j += blockDim.x) {

        float value = expf(
            input[row_offset + j] - max_value
        );

        output[row_offset + j] = value;

        local_sum += value;
    }

    shared[tid] = local_sum;

    __syncthreads();

    // Редукция суммы внутри блока
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float inv_sum = 1.0f / shared[0];

    for (int j = tid; j < N; j += blockDim.x) {
        output[row_offset + j] *= inv_sum;
    }
}


// Эталонная CPU-реализация для проверки корректности
void softmax_cpu_reference(
    const std::vector<float>& input,
    std::vector<float>& output,
    int M,
    int N
) {
    for (int i = 0; i < M; i++) {

        const int n = N;
        const float* in_row = input.data() + i * n;
        float* out_row = output.data() + i * n;

        // Находим максимальный элемент строки
        float max_value = in_row[0];
        for (int j = 1; j < n; j++) {
            if (in_row[j] > max_value) {
                max_value = in_row[j];
            }
        }

        // Вычисляем экспоненты
        for (int j = 0; j < n; j++) {
            out_row[j] = std::exp(in_row[j] - max_value);
        }

        float sum = 0.0f;

        // Суммируем экспоненты
        for (int j = 0; j < n; j++) {
            sum += out_row[j];
        }

        // Нормализуем значения
        for (int j = 0; j < n; j++) {
            out_row[j] /= sum;
        }
    }
}

int main() {

    int M = 1024;
    int N = 1024;

    std::vector<float> input(M * N);
    std::vector<float> output_gpu(M * N);
    std::vector<float> output_cpu(M * N);

    // Генерируем исходные данные
    std::mt19937 generator(42);

    std::uniform_real_distribution<float> distribution(-5.0f, 5.0f);

    for (int i = 0; i < M * N; i++) {
        input[i] = distribution(generator);
    }

    // Вычисляем эталонный результат на CPU
    softmax_cpu_reference(input, output_cpu, M, N);


    // Получаем информацию о GPU
    int device = 0;

    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp properties{};

    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    std::cout << "GPU: " << properties.name << std::endl;


    // Выделяем память на GPU
    float* d_input = nullptr;
    float* d_output = nullptr;

    size_t bytes = input.size() * sizeof(float);

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_input),
        bytes
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_output),
        bytes
    ));


    // Копируем данные с CPU на GPU
    CUDA_CHECK(cudaMemcpy(
        d_input,
        input.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));


    // Прогревочные запуски
    for (int i = 0; i < 5; i++) {

        softmax_kernel<<<M, BLOCK_SIZE>>>(
            d_input,
            d_output,
            M,
            N
        );

        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());


    // Создаём CUDA-события для измерения времени
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> times;
    times.reserve(21);


    // Выполняем 21 измерение
    for (int i = 0; i < 21; i++) {

        CUDA_CHECK(cudaEventRecord(start));

        softmax_kernel<<<M, BLOCK_SIZE>>>(
            d_input,
            d_output,
            M,
            N
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));

        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed,
            start,
            stop
        ));

        times.push_back(elapsed);
    }

    std::sort(times.begin(), times.end());

    float median_time = times[times.size() / 2];


    // Копируем результат обратно на CPU
    CUDA_CHECK(cudaMemcpy(
        output_gpu.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));


    // Проверяем максимальную абсолютную и относительную ошибки
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;

    for (int i = 0; i < M * N; i++) {

        double reference = output_cpu[i];

        double difference = std::abs(
            static_cast<double>(output_gpu[i]) - reference
        );

        max_abs_error = std::max(
            max_abs_error,
            difference
        );

        double relative_error = difference /
            std::max(std::abs(reference), 1e-12);

        max_rel_error = std::max(
            max_rel_error,
            relative_error
        );
    }


    // Проверяем суммы всех строк
    double max_row_error = 0.0;

    for (int i = 0; i < M; i++) {

        double row_sum = 0.0;

        for (int j = 0; j < N; j++) {
            row_sum += output_gpu[i * N + j];
        }

        max_row_error = std::max(
            max_row_error,
            std::abs(row_sum - 1.0)
        );
    }


    // Вывод результатов
    std::cout << "CUDA median time: "
              << median_time << " ms" << std::endl;

    std::cout << "Maximum absolute error: "
              << max_abs_error << std::endl;

    std::cout << "Maximum relative error: "
              << max_rel_error << std::endl;

    std::cout << "Maximum row sum error: "
              << max_row_error << std::endl;


    // Освобождаем ресурсы
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    return 0;
}