#include "turnsense.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int first = 1;
    turnsense_backend_t backend = TURNSENSE_BACKEND_CPU;
    if (argc > 1 && strcmp(argv[1], "--vulkan") == 0) {
        backend = TURNSENSE_BACKEND_VULKAN;
        first++;
    } else if (argc > 1 && strcmp(argv[1], "--cuda") == 0) {
        backend = TURNSENSE_BACKEND_CUDA;
        first++;
    }
    if (argc - first < 2) {
        fprintf(stderr, "usage: %s [--vulkan|--cuda] MODEL.gguf TOKEN_ID...\n", argv[0]);
        return 2;
    }
    const int n_tokens = argc - first - 1;
    if (n_tokens > 256) {
        fprintf(stderr, "too many tokens\n");
        return 2;
    }
    int32_t tokens[256];
    for (int i = 0; i < n_tokens; ++i) {
        char *end = NULL;
        errno = 0;
        long value = strtol(argv[i + first + 1], &end, 10);
        if (errno || !end || *end || value < 0 || value > INT32_MAX) {
            fprintf(stderr, "invalid token ID: %s\n", argv[i + first + 1]);
            return 2;
        }
        tokens[i] = (int32_t)value;
    }
    turnsense_params params = turnsense_default_params();
    params.model_path = argv[first];
    params.backend = backend;
    turnsense_ctx *ctx = turnsense_load(&params);
    if (!ctx) {
        fprintf(stderr, "load failed: %s\n", turnsense_last_error());
        return 1;
    }
    turnsense_result result = turnsense_predict_tokens(ctx, tokens, n_tokens);
    if (!isfinite(result.prob_non_eou) || !isfinite(result.prob_eou)) {
        fprintf(stderr, "inference failed: %s\n", turnsense_last_error());
        turnsense_free(ctx);
        return 1;
    }
    turnsense_result repeated = turnsense_predict_tokens(ctx, tokens, n_tokens);
    if (!isfinite(repeated.prob_non_eou) || !isfinite(repeated.prob_eou) ||
        fabsf(repeated.prob_non_eou - result.prob_non_eou) > 1e-7f ||
        fabsf(repeated.prob_eou - result.prob_eou) > 1e-7f) {
        fprintf(stderr, "repeated inference failed or changed: %s\n", turnsense_last_error());
        turnsense_free(ctx);
        return 1;
    }
    printf("%.9g %.9g %d\n", result.prob_non_eou, result.prob_eou, result.label);
    turnsense_free(ctx);
    return 0;
}
