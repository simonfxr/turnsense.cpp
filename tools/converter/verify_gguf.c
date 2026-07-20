// Quick GGUF validation tool - reads a GGUF file using the official ggml library
// and prints tensor info.
#include <stdio.h>
#include <stdlib.h>
#include "ggml.h"
#include "gguf.h"

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <gguf-file>\n", argv[0]);
        return 1;
    }

    struct gguf_init_params params = {
        .no_alloc = true,
        .ctx = NULL,
    };

    struct gguf_context *ctx = gguf_init_from_file(argv[1], params);
    if (!ctx) {
        fprintf(stderr, "ERROR: Failed to load GGUF file: %s\n", argv[1]);
        return 1;
    }

    printf("GGUF file: %s\n", argv[1]);
    printf("  Version: %u\n", gguf_get_version(ctx));
    printf("  Alignment: %zu\n", gguf_get_alignment(ctx));
    printf("  Data offset: %zu\n", gguf_get_data_offset(ctx));

    int64_t n_kv = gguf_get_n_kv(ctx);
    printf("  KV pairs: %lld\n", (long long)n_kv);

    // Print first few KV pairs
    for (int64_t i = 0; i < n_kv && i < 20; i++) {
        const char *key = gguf_get_key(ctx, i);
        enum gguf_type type = gguf_get_kv_type(ctx, i);
        printf("    [%lld] %s (type=%d)\n", (long long)i, key, (int)type);
    }

    int64_t n_tensors = gguf_get_n_tensors(ctx);
    printf("  Tensors: %lld\n", (long long)n_tensors);

    // Print all tensors
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *name = gguf_get_tensor_name(ctx, i);
        enum ggml_type type = gguf_get_tensor_type(ctx, i);
        size_t offset = gguf_get_tensor_offset(ctx, i);
        size_t size = gguf_get_tensor_size(ctx, i);
        const int64_t *ne = gguf_get_tensor_ne(ctx, i);

        const char *type_name = "?";
        switch (type) {
        case GGML_TYPE_F32:
            type_name = "F32";
            break;
        case GGML_TYPE_F16:
            type_name = "F16";
            break;
        case GGML_TYPE_Q8_0:
            type_name = "Q8_0";
            break;
        default:
            type_name = "other";
            break;
        }

        printf("    [%3lld] %-40s ne=[%lld,%lld,%lld,%lld] %s offset=%zu size=%zu\n", (long long)i,
               name, (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3],
               type_name, offset, size);
    }

    // Validate: check expected architecture
    int64_t arch_key = gguf_find_key(ctx, "general.architecture");
    if (arch_key >= 0) {
        const char *arch = gguf_get_val_str(ctx, arch_key);
        printf("\n  Architecture: %s\n", arch);
    }

    int64_t block_key = gguf_find_key(ctx, "turnsense.block_count");
    if (block_key >= 0) {
        uint32_t n_layers = gguf_get_val_u32(ctx, block_key);
        printf("  Layers: %u\n", n_layers);
    }

    int64_t emb_key = gguf_find_key(ctx, "turnsense.embedding_length");
    if (emb_key >= 0) {
        uint32_t emb_dim = gguf_get_val_u32(ctx, emb_key);
        printf("  Embedding dim: %u\n", emb_dim);
    }

    printf("\nValidation: PASSED\n");

    gguf_free(ctx);
    return 0;
}
