// Micro-benchmark: ggml Q8_0 GEMV on V100.
// Compare timing and numerical output with our PTX cubin kernel.
#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void bench_gemv(ggml_backend_t backend, int n_cols, int n_rows, const char* label) {
    int nb = n_cols / 32;

    struct ggml_init_params params = { .mem_size = 256*1024*1024, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context* ctx = ggml_init(params);

    struct ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_cols, n_rows);
    struct ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_cols);
    struct ggml_tensor* y = ggml_mul_mat(ctx, w, x);

    struct ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_reserve(alloc, graph);
    ggml_gallocr_alloc_graph(alloc, graph);

    // Fill with deterministic data
    {
        int w_bytes = n_rows * nb * 34;
        int8_t* h_w = malloc(w_bytes);
        for (int i = 0; i < w_bytes; i++) h_w[i] = (int8_t)((i * 7 + 13) % 256 - 128);
        for (int r = 0; r < n_rows; r++) {
            for (int b = 0; b < nb; b++) {
                int off = (r * nb + b) * 34;
                h_w[off] = 0x00; h_w[off+1] = 0x38; // FP16 0.5
            }
        }
        ggml_backend_tensor_set(w, h_w, 0, w_bytes);
        free(h_w);

        float* h_x = malloc(n_cols * sizeof(float));
        for (int i = 0; i < n_cols; i++) h_x[i] = sinf(i * 0.01f);
        ggml_backend_tensor_set(x, h_x, 0, n_cols * sizeof(float));
        free(h_x);
    }

    // Warmup
    ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);

    int niter = 100;
    double t0 = now_ms();
    for (int i = 0; i < niter; i++) {
        ggml_backend_graph_compute(backend, graph);
    }
    ggml_backend_synchronize(backend);
    double t1 = now_ms();
    double us = (t1 - t0) / niter * 1000.0;
    double bytes = (double)n_rows * nb * 34;
    double gbs = bytes / (us / 1e6) / 1e9;

    float* h_y = malloc(n_rows * sizeof(float));
    ggml_backend_tensor_get(y, h_y, 0, n_rows * sizeof(float));

    double l2 = 0;
    for (int i = 0; i < n_rows; i++) l2 += (double)h_y[i] * h_y[i];
    l2 = sqrt(l2);

    printf("  %-22s %7.1f us  %4.0f GB/s\n", label, us, gbs);
    printf("    y[0..3]= %.6f %.6f %.6f %.6f\n", h_y[0], h_y[1], h_y[2], h_y[3]);
    printf("    L2_norm= %.4f\n", l2);
    free(h_y);

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

int main(void) {
    ggml_backend_t backend = ggml_backend_cuda_init(1); // GPU1 V100 32GB
    if (!backend) { fprintf(stderr, "CUDA init failed\n"); return 1; }

    printf("=== ggml Q8_0 GEMV on V100 (SM70) ===\n");
    bench_gemv(backend, 7168,  1536,  "wq_a  [7168,1536]");
    bench_gemv(backend, 1536,  12288, "wq_b  [1536,12288]");
    bench_gemv(backend, 7168,  576,   "wkv_a [7168,576]");
    bench_gemv(backend, 512,   8192,  "wv_b  [512,8192]");
    bench_gemv(backend, 8192,  7168,  "wo    [8192,7168]");

    ggml_backend_free(backend);
    return 0;
}
