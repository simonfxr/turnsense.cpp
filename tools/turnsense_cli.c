#include "turnsense.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *program) {
    fprintf(stderr,
            "Usage: %s --model MODEL.gguf [--backend auto|cpu|vulkan|metal|cuda] "
            "[--threads N] [--json] TEXT\n"
            "       echo 'transcript' | %s --model MODEL.gguf [options]\n",
            program, program);
}

int main(int argc, char **argv) {
    turnsense_params params = turnsense_default_params();
    const char *text = NULL;
    int json = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            params.model_path = argv[++i];
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char *value = argv[++i];
            if (strcmp(value, "auto") == 0)
                params.backend = TURNSENSE_BACKEND_AUTO;
            else if (strcmp(value, "cpu") == 0)
                params.backend = TURNSENSE_BACKEND_CPU;
            else if (strcmp(value, "vulkan") == 0)
                params.backend = TURNSENSE_BACKEND_VULKAN;
            else if (strcmp(value, "metal") == 0)
                params.backend = TURNSENSE_BACKEND_METAL;
            else if (strcmp(value, "cuda") == 0)
                params.backend = TURNSENSE_BACKEND_CUDA;
            else {
                fprintf(stderr, "invalid backend: %s\n", value);
                return 2;
            }
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            long value = strtol(argv[++i], &end, 10);
            if (errno || !end || *end || value < 0 || value > 1024) {
                fprintf(stderr, "invalid thread count\n");
                return 2;
            }
            params.n_threads = (int)value;
        } else if (strcmp(argv[i], "--json") == 0) {
            json = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        } else if (!text) {
            text = argv[i];
        } else {
            fprintf(stderr, "only one transcript argument is accepted\n");
            return 2;
        }
    }
    if (!params.model_path) {
        usage(argv[0]);
        return 2;
    }

    char input[65536];
    if (!text) {
        if (!fgets(input, sizeof(input), stdin)) {
            fprintf(stderr, "failed to read transcript from stdin\n");
            return 2;
        }
        input[strcspn(input, "\r\n")] = '\0';
        text = input;
    }

    turnsense_ctx *ctx = turnsense_load(&params);
    if (!ctx) {
        fprintf(stderr, "failed to load model: %s\n", turnsense_last_error());
        return 1;
    }
    turnsense_result result = turnsense_predict_text(ctx, text);
    if (result.label < 0) {
        fprintf(stderr, "inference failed: %s\n", turnsense_last_error());
        turnsense_free(ctx);
        return 1;
    }
    if (json) {
        printf("{\"non_eou\":%.9g,\"eou\":%.9g,\"label\":%d}\n", result.prob_non_eou,
               result.prob_eou, result.label);
    } else {
        printf("EOU probability: %.6f\nlabel: %s (%d)\n", result.prob_eou,
               result.label ? "EOU" : "NON_EOU", result.label);
    }
    turnsense_free(ctx);
    return 0;
}
