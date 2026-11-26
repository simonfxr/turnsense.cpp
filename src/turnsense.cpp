/* turnsense.cpp — SmolLM2-based turn-taking classifier (GGUF inference)
 *
 * Architecture: SmolLM2 — vocab 49152, hidden 576, 30 layers,
 * 9 Q heads / 3 KV heads (GQA), head dim 64, FFN 1536,
 * RMS norm eps 1e-5, NeoX RoPE base 100000, max 256 tokens,
 * no biases, causal attention, SwiGLU, final RMS norm,
 * classifier [576,2], select last real token, softmax.
 *
 * GGUF: 273 tensors total (9 per layer × 30 + 3 global).
 * Metadata under turnsense.* plus general.architecture=turnsense.
 *
 * Copyright (c) 2026 TurnSense.cpp authors. MIT License.
 */

#include "turnsense.h"
#include "tokenizer.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#ifdef TURNSENSE_HAS_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef TURNSENSE_HAS_METAL
#include "ggml-metal.h"
#endif
#ifdef TURNSENSE_HAS_CUDA
#include "ggml-cuda.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>
#include <math.h>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>
#ifndef _WIN32
#include <sys/types.h>
#endif

/* ── Thread-local error state ────────────────────────────────── */

#ifndef _WIN32
static thread_local char g_last_error[512] = "";
#else
static __declspec(thread) char g_last_error[512] = "";
#endif

static void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
}

static void clear_error(void) {
    g_last_error[0] = '\0';
}

/* ── Model constants (SmolLM2 for turn-taking) ───────────────── */

#define TS_VOCAB 49152
#define TS_HIDDEN 576
#define TS_N_LAYERS 30
#define TS_N_Q8_0_WEIGHTS (1 + 7 * TS_N_LAYERS)
#define TS_N_Q_HEADS 9
#define TS_N_KV_HEADS 3
#define TS_HEAD_DIM 64
#define TS_FFN_DIM 1536
#define TS_RMS_EPS 1e-5f
#define TS_ROPE_BASE 100000.0f
#define TS_MAX_SEQ 256
#define TS_N_CLASSES 2
#define TS_N_TENSORS 273 /* 9 per layer × 30 + 3 global */

/* ── Error result helper ─────────────────────────────────────── */

static turnsense_result make_error_result(void) {
    turnsense_result r;
    r.prob_non_eou = NAN;
    r.prob_eou = NAN;
    r.label = -1;
    return r;
}

/* ── Context structure ───────────────────────────────────────── */

struct turnsense_ctx {
    /* Serializes scheduler use and tokenizer callback replacement. Recursive
     * because text prediction composes the public tokenize/token APIs. */
    mutable std::recursive_mutex mutex;

    ggml_backend_t backend;
    ggml_backend_t backend_cpu;
    ggml_backend_buffer_t buf_weights;
    struct ggml_context *ctx_weights;
    ggml_backend_sched_t sched;

    /* Tokenizer callback */
    turnsense_tokenize_fn tokenize_fn;
    void *tokenize_user_data;
    turnsense::Tokenizer tokenizer;

    /* Info strings */
    char model_info[512];
    char backend_str[64];
};

static bool load_tokenizer_metadata(const struct gguf_context *gguf_ctx,
                                    turnsense::Tokenizer *tokenizer) {
    const int64_t tokens_key = gguf_find_key(gguf_ctx, "tokenizer.ggml.tokens");
    const int64_t types_key = gguf_find_key(gguf_ctx, "tokenizer.ggml.token_type");
    const int64_t merges_key = gguf_find_key(gguf_ctx, "tokenizer.ggml.merges");
    const int64_t pad_key = gguf_find_key(gguf_ctx, "tokenizer.ggml.padding_token_id");
    if (tokens_key < 0 || types_key < 0 || merges_key < 0 || pad_key < 0) {
        set_error("GGUF is missing required embedded tokenizer metadata");
        return false;
    }
    if (gguf_get_kv_type(gguf_ctx, tokens_key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf_ctx, tokens_key) != GGUF_TYPE_STRING ||
        gguf_get_kv_type(gguf_ctx, types_key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf_ctx, types_key) != GGUF_TYPE_INT32 ||
        gguf_get_kv_type(gguf_ctx, merges_key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf_ctx, merges_key) != GGUF_TYPE_STRING ||
        gguf_get_kv_type(gguf_ctx, pad_key) != GGUF_TYPE_UINT32) {
        set_error("GGUF embedded tokenizer metadata has an invalid type");
        return false;
    }
    const size_t n_tokens = gguf_get_arr_n(gguf_ctx, tokens_key);
    const size_t n_types = gguf_get_arr_n(gguf_ctx, types_key);
    const size_t n_merges = gguf_get_arr_n(gguf_ctx, merges_key);
    if (n_tokens != TS_VOCAB || n_types != TS_VOCAB || n_merges == 0 ||
        n_merges > turnsense::TokenizerConfig::MAX_MERGES) {
        set_error("GGUF embedded tokenizer sizes are invalid");
        return false;
    }
    const uint32_t pad_id = gguf_get_val_u32(gguf_ctx, pad_key);
    if (pad_id != 2) {
        set_error("GGUF tokenizer padding token mismatch: expected 2, got %u", pad_id);
        return false;
    }

    turnsense::TokenizerConfig config;
    config.vocab.resize(n_tokens);
    config.merges.reserve(n_merges);
    config.pad_id = (int32_t)pad_id;
    config.max_length = TS_MAX_SEQ;
    const int32_t *token_types =
        static_cast<const int32_t *>(gguf_get_arr_data(gguf_ctx, types_key));
    for (size_t i = 0; i < n_tokens; ++i) {
        const char *token = gguf_get_arr_str(gguf_ctx, tokens_key, i);
        if (!token) {
            set_error("GGUF tokenizer token %zu is null", i);
            return false;
        }
        config.vocab[i].token = token;
        config.vocab[i].special = token_types[i] == 2;
    }
    for (size_t i = 0; i < n_merges; ++i) {
        const char *merge = gguf_get_arr_str(gguf_ctx, merges_key, i);
        if (!merge) {
            set_error("GGUF tokenizer merge %zu is null", i);
            return false;
        }
        const char *separator = strchr(merge, ' ');
        if (!separator || separator == merge || separator[1] == '\0') {
            set_error("GGUF tokenizer merge %zu is malformed", i);
            return false;
        }
        config.merges.push_back(
            {std::string(merge, (size_t)(separator - merge)), std::string(separator + 1)});
    }
    const turnsense::TokenizerError error = tokenizer->load(std::move(config));
    if (error != turnsense::TokenizerError::Ok) {
        set_error("Failed to load embedded tokenizer: %s", turnsense::tokenizer_error_str(error));
        return false;
    }
    return true;
}

/* ── Tensor lookup helper ────────────────────────────────────── */

static struct ggml_tensor *get_weight(struct turnsense_ctx *ctx, const char *name) {
    return ggml_get_tensor(ctx->ctx_weights, name);
}

/* ── GGUF validation ─────────────────────────────────────────── */

/* Supported GGUF storage types for weight tensors */
static bool is_supported_type(enum ggml_type t) {
    switch (t) {
    case GGML_TYPE_F32:
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        return true;
    default:
        return false;
    }
}

static bool has_suffix(const char *value, const char *suffix) {
    const size_t value_length = strlen(value);
    const size_t suffix_length = strlen(suffix);
    return value_length >= suffix_length &&
           strcmp(value + value_length - suffix_length, suffix) == 0;
}

static bool is_q8_0_matrix(const char *name) {
    if (strcmp(name, "token_embd.weight") == 0) {
        return true;
    }
    if (strncmp(name, "blk.", 4) != 0) {
        return false;
    }
    static const char *suffixes[] = {
        ".attn_q.weight",   ".attn_k.weight", ".attn_v.weight",   ".attn_output.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
    };
    for (const char *suffix : suffixes) {
        if (has_suffix(name, suffix)) {
            return true;
        }
    }
    return false;
}

static bool validate_tensor(const struct gguf_context *gguf_ctx, const char *name, int64_t ne0,
                            int64_t ne1) {
    int64_t id = gguf_find_tensor(gguf_ctx, name);
    if (id < 0) {
        set_error("GGUF missing tensor: %s", name);
        return false;
    }
    enum ggml_type type = gguf_get_tensor_type(gguf_ctx, id);
    if (!is_supported_type(type)) {
        set_error("Tensor %s has unsupported type %d", name, (int)type);
        return false;
    }
    const int64_t *ne = gguf_get_tensor_ne(gguf_ctx, id);
    if (ne[0] != ne0 || ne[1] != ne1 || ne[2] != 1 || ne[3] != 1) {
        set_error("Tensor %s shape mismatch: expected [%lld,%lld], got [%lld,%lld]", name,
                  (long long)ne0, (long long)ne1, (long long)ne[0], (long long)ne[1]);
        return false;
    }
    return true;
}

static int seek_model_file(FILE *file, uint64_t offset) {
#ifdef _WIN32
    if (offset > INT64_MAX) {
        return -1;
    }
    return _fseeki64(file, (__int64)offset, SEEK_SET);
#else
    const off_t converted = (off_t)offset;
    if (converted < 0 || (uint64_t)converted != offset) {
        return -1;
    }
    return fseeko(file, converted, SEEK_SET);
#endif
}

static bool validate_all_tensors(const struct gguf_context *gguf_ctx) {
    /* Expect exactly 273 tensors: 9 per layer × 30 layers + 3 global */
    int64_t n = gguf_get_n_tensors(gguf_ctx);
    if (n != TS_N_TENSORS) {
        set_error("GGUF has %lld tensors; expected %d", (long long)n, TS_N_TENSORS);
        return false;
    }

    /* token_embd.weight: [hidden, vocab] in ggml row-major convention */
    if (!validate_tensor(gguf_ctx, "token_embd.weight", TS_HIDDEN, TS_VOCAB))
        return false;

    for (int i = 0; i < TS_N_LAYERS; i++) {
        char name[128];

        /* 9 tensors per layer */
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, 1))
            return false;

        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, TS_N_Q_HEADS * TS_HEAD_DIM))
            return false;

        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, TS_N_KV_HEADS * TS_HEAD_DIM))
            return false;

        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, TS_N_KV_HEADS * TS_HEAD_DIM))
            return false;

        snprintf(name, sizeof(name), "blk.%d.attn_output.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_N_Q_HEADS * TS_HEAD_DIM, TS_HIDDEN))
            return false;

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, 1))
            return false;

        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, TS_FFN_DIM))
            return false;

        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_HIDDEN, TS_FFN_DIM))
            return false;

        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", i);
        if (!validate_tensor(gguf_ctx, name, TS_FFN_DIM, TS_HIDDEN))
            return false;
    }

    if (!validate_tensor(gguf_ctx, "output_norm.weight", TS_HIDDEN, 1))
        return false;
    if (!validate_tensor(gguf_ctx, "classifier.weight", TS_HIDDEN, TS_N_CLASSES))
        return false;

    return true;
}

static bool validate_storage_policy(const struct gguf_context *gguf_ctx) {
    const int64_t quantization_id = gguf_find_key(gguf_ctx, "general.quantization");
    const int64_t file_type_id = gguf_find_key(gguf_ctx, "general.file_type");
    if (quantization_id < 0 || file_type_id < 0 ||
        gguf_get_kv_type(gguf_ctx, quantization_id) != GGUF_TYPE_STRING ||
        gguf_get_kv_type(gguf_ctx, file_type_id) != GGUF_TYPE_UINT32) {
        set_error("GGUF is missing valid quantization metadata");
        return false;
    }

    const char *quantization = gguf_get_val_str(gguf_ctx, quantization_id);
    const bool is_f32 = strcmp(quantization, "f32") == 0;
    const bool is_q8_0 = strcmp(quantization, "q8_0") == 0;
    if (!is_f32 && !is_q8_0) {
        set_error("Unsupported GGUF quantization policy: %s", quantization);
        return false;
    }
    const uint32_t expected_file_type = is_q8_0 ? 7U : 0U;
    if (gguf_get_val_u32(gguf_ctx, file_type_id) != expected_file_type) {
        set_error("GGUF file type does not match quantization policy %s", quantization);
        return false;
    }

    if (is_q8_0) {
        const int64_t policy_id = gguf_find_key(gguf_ctx, "general.quantization.policy");
        const int64_t source_id = gguf_find_key(gguf_ctx, "general.quantization.source");
        if (policy_id < 0 || gguf_get_kv_type(gguf_ctx, policy_id) != GGUF_TYPE_STRING ||
            strcmp(gguf_get_val_str(gguf_ctx, policy_id), "q8_0-matrices-f32-norms-classifier") !=
                0) {
            set_error("GGUF has an unsupported Q8_0 tensor policy");
            return false;
        }
        if (source_id < 0 || gguf_get_kv_type(gguf_ctx, source_id) != GGUF_TYPE_STRING ||
            strcmp(gguf_get_val_str(gguf_ctx, source_id), "canonical-f32-gguf") != 0) {
            set_error("GGUF Q8_0 model was not derived from canonical F32 GGUF");
            return false;
        }
    }

    int64_t quantized_count = 0;
    const int64_t tensor_count = gguf_get_n_tensors(gguf_ctx);
    for (int64_t index = 0; index < tensor_count; ++index) {
        const char *name = gguf_get_tensor_name(gguf_ctx, index);
        const enum ggml_type expected =
            is_q8_0 && is_q8_0_matrix(name) ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        const enum ggml_type actual = gguf_get_tensor_type(gguf_ctx, index);
        if (actual != expected) {
            set_error("Tensor %s has type %s; policy %s requires %s", name, ggml_type_name(actual),
                      quantization, ggml_type_name(expected));
            return false;
        }
        if (actual == GGML_TYPE_Q8_0) {
            ++quantized_count;
        }
    }
    if (is_q8_0 && quantized_count != TS_N_Q8_0_WEIGHTS) {
        set_error("Q8_0 tensor policy selected %lld tensors; expected %d",
                  (long long)quantized_count, TS_N_Q8_0_WEIGHTS);
        return false;
    }
    return true;
}

static bool validate_u32_metadata(const struct gguf_context *gguf_ctx, const char *key,
                                  uint32_t expected) {
    const int64_t id = gguf_find_key(gguf_ctx, key);
    if (id < 0) {
        set_error("GGUF missing metadata key: %s", key);
        return false;
    }
    if (gguf_get_kv_type(gguf_ctx, id) != GGUF_TYPE_UINT32) {
        set_error("GGUF metadata %s has wrong type (expected uint32)", key);
        return false;
    }
    const uint32_t actual = gguf_get_val_u32(gguf_ctx, id);
    if (actual != expected) {
        set_error("GGUF metadata %s mismatch: expected %u, got %u", key, expected, actual);
        return false;
    }
    return true;
}

static bool validate_f32_metadata(const struct gguf_context *gguf_ctx, const char *key,
                                  float expected) {
    const int64_t id = gguf_find_key(gguf_ctx, key);
    if (id < 0) {
        set_error("GGUF missing metadata key: %s", key);
        return false;
    }
    if (gguf_get_kv_type(gguf_ctx, id) != GGUF_TYPE_FLOAT32) {
        set_error("GGUF metadata %s has wrong type (expected float32)", key);
        return false;
    }
    const float actual = gguf_get_val_f32(gguf_ctx, id);
    if (fabsf(actual - expected) > 1e-6f * fmaxf(1.0f, fabsf(expected))) {
        set_error("GGUF metadata %s mismatch: expected %.9g, got %.9g", key, (double)expected,
                  (double)actual);
        return false;
    }
    return true;
}

static bool validate_architecture_metadata(const struct gguf_context *gguf_ctx) {
    return validate_u32_metadata(gguf_ctx, "turnsense.file_version", 1) &&
           validate_u32_metadata(gguf_ctx, "turnsense.block_count", TS_N_LAYERS) &&
           validate_u32_metadata(gguf_ctx, "turnsense.context_length", TS_MAX_SEQ) &&
           validate_u32_metadata(gguf_ctx, "turnsense.embedding_length", TS_HIDDEN) &&
           validate_u32_metadata(gguf_ctx, "turnsense.feed_forward_length", TS_FFN_DIM) &&
           validate_u32_metadata(gguf_ctx, "turnsense.attention.head_count", TS_N_Q_HEADS) &&
           validate_u32_metadata(gguf_ctx, "turnsense.attention.head_count_kv", TS_N_KV_HEADS) &&
           validate_u32_metadata(gguf_ctx, "turnsense.attention.key_length", TS_HEAD_DIM) &&
           validate_u32_metadata(gguf_ctx, "turnsense.attention.value_length", TS_HEAD_DIM) &&
           validate_u32_metadata(gguf_ctx, "turnsense.vocab_size", TS_VOCAB) &&
           validate_u32_metadata(gguf_ctx, "classifier.num_labels", TS_N_CLASSES) &&
           validate_f32_metadata(gguf_ctx, "turnsense.attention.layer_norm_rms_epsilon",
                                 TS_RMS_EPS) &&
           validate_f32_metadata(gguf_ctx, "turnsense.rope.freq_base", TS_ROPE_BASE);
}

/* ── Graph construction: SmolLM2 ─────────────────────────────── */

static struct ggml_cgraph *build_graph(struct turnsense_ctx *model_ctx, struct ggml_context *ctx,
                                       struct ggml_tensor *inp_tokens, int n_tokens) {
    const int seq_len = n_tokens;

    /* Token embedding lookup: token_embd.weight is [hidden, vocab] */
    struct ggml_tensor *embd_w = get_weight(model_ctx, "token_embd.weight");
    struct ggml_tensor *x = ggml_get_rows(ctx, embd_w, inp_tokens);
    /* x: [hidden, seq_len] */

    /* Position IDs for RoPE: [seq_len] int32 = {0, 1, ..., seq_len-1} */
    struct ggml_tensor *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);

    /* Causal mask for flash attention: [seq_len, seq_len] F16
     * Upper triangle = -inf, lower triangle + diagonal = 0 */
    struct ggml_tensor *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, seq_len, seq_len);
    ggml_set_name(mask, "causal_mask");
    ggml_set_input(mask);

    /* ── Transformer layers ── */
    for (int layer = 0; layer < TS_N_LAYERS; layer++) {
        char name[128];

        /* Pre-attention RMS norm */
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
        struct ggml_tensor *attn_norm_w = get_weight(model_ctx, name);
        struct ggml_tensor *norm_x = ggml_rms_norm(ctx, x, TS_RMS_EPS);
        norm_x = ggml_mul(ctx, norm_x, attn_norm_w);

        /* QKV projections (no biases) */
        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", layer);
        struct ggml_tensor *wq = get_weight(model_ctx, name);
        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", layer);
        struct ggml_tensor *wk = get_weight(model_ctx, name);
        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
        struct ggml_tensor *wv = get_weight(model_ctx, name);

        struct ggml_tensor *q = ggml_mul_mat(ctx, wq, norm_x);
        struct ggml_tensor *k = ggml_mul_mat(ctx, wk, norm_x);
        struct ggml_tensor *v = ggml_mul_mat(ctx, wv, norm_x);

        /* Reshape for RoPE: [head_dim, n_heads, seq_len] */
        q = ggml_reshape_3d(ctx, q, TS_HEAD_DIM, TS_N_Q_HEADS, seq_len);
        k = ggml_reshape_3d(ctx, k, TS_HEAD_DIM, TS_N_KV_HEADS, seq_len);
        v = ggml_reshape_3d(ctx, v, TS_HEAD_DIM, TS_N_KV_HEADS, seq_len);

        /* NeoX RoPE on Q and K */
        q = ggml_rope_ext(ctx, q, pos, NULL, TS_HEAD_DIM, GGML_ROPE_TYPE_NEOX, TS_MAX_SEQ,
                          TS_ROPE_BASE, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, NULL, TS_HEAD_DIM, GGML_ROPE_TYPE_NEOX, TS_MAX_SEQ,
                          TS_ROPE_BASE, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        /* Permute for flash_attn_ext:
         * expects q:[head_dim, n_batch, n_head], k/v:[head_dim, n_kv, n_head_kv]
         * Current: [head_dim, n_heads, seq_len]
         * Need:    [head_dim, seq_len, n_heads] via permute(0,2,1,3) */
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        float scale = 1.0f / sqrtf((float)TS_HEAD_DIM);
        /* GQA: n_q_heads(9) % n_kv_heads(3) == 0 — broadcast handled by ggml */
        struct ggml_tensor *attn = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);

        /* Output: [head_dim, n_q_heads, seq_len] → reshape [hidden, seq_len] */
        attn = ggml_reshape_2d(ctx, attn, TS_HIDDEN, seq_len);

        /* Output projection */
        snprintf(name, sizeof(name), "blk.%d.attn_output.weight", layer);
        struct ggml_tensor *wo = get_weight(model_ctx, name);
        struct ggml_tensor *attn_out = ggml_mul_mat(ctx, wo, attn);

        /* Residual */
        x = ggml_add(ctx, x, attn_out);

        /* Pre-FFN RMS norm */
        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", layer);
        struct ggml_tensor *ffn_norm_w = get_weight(model_ctx, name);
        struct ggml_tensor *ffn_inp = ggml_rms_norm(ctx, x, TS_RMS_EPS);
        ffn_inp = ggml_mul(ctx, ffn_inp, ffn_norm_w);

        /* SwiGLU FFN */
        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", layer);
        struct ggml_tensor *w_gate = get_weight(model_ctx, name);
        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", layer);
        struct ggml_tensor *w_up = get_weight(model_ctx, name);
        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", layer);
        struct ggml_tensor *w_down = get_weight(model_ctx, name);

        struct ggml_tensor *gate = ggml_mul_mat(ctx, w_gate, ffn_inp);
        struct ggml_tensor *up = ggml_mul_mat(ctx, w_up, ffn_inp);
        struct ggml_tensor *ffn_h = ggml_swiglu_split(ctx, gate, up);
        struct ggml_tensor *ffn_out = ggml_mul_mat(ctx, w_down, ffn_h);

        /* Residual */
        x = ggml_add(ctx, x, ffn_out);
    }

    /* Final RMS norm */
    struct ggml_tensor *out_norm_w = get_weight(model_ctx, "output_norm.weight");
    x = ggml_rms_norm(ctx, x, TS_RMS_EPS);
    x = ggml_mul(ctx, x, out_norm_w);

    /* Select last real token hidden state:
     * x: ne[0]=hidden=576, ne[1]=seq_len
     * Last token at column index (seq_len-1) */
    struct ggml_tensor *last_hidden = ggml_view_1d(
        ctx, x, TS_HIDDEN, (int64_t)(seq_len - 1) * TS_HIDDEN * ggml_type_size(GGML_TYPE_F32));

    /* Classifier [hidden, n_classes=2] → softmax */
    struct ggml_tensor *cls_w = get_weight(model_ctx, "classifier.weight");
    struct ggml_tensor *logits = ggml_mul_mat(ctx, cls_w, last_hidden);
    struct ggml_tensor *probs = ggml_soft_max(ctx, logits);

    ggml_set_name(probs, "output");
    ggml_set_output(probs);

    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(graph, probs);
    return graph;
}

static bool validate_q8_0_backend_placement(turnsense_ctx *ctx, struct ggml_cgraph *graph) {
    int q8_0_operations = 0;
    const int node_count = ggml_graph_n_nodes(graph);
    for (int index = 0; index < node_count; ++index) {
        struct ggml_tensor *node = ggml_graph_node(graph, index);
        if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_GET_ROWS) || !node->src[0] ||
            node->src[0]->type != GGML_TYPE_Q8_0) {
            continue;
        }
        ++q8_0_operations;
        if (!ggml_backend_supports_op(ctx->backend, node)) {
            set_error("%s backend does not support upstream Q8_0 %s for %s", ctx->backend_str,
                      ggml_op_name(node->op), node->src[0]->name);
            return false;
        }
        ggml_backend_t assigned = ggml_backend_sched_get_tensor_backend(ctx->sched, node);
        if (assigned != ctx->backend) {
            set_error("Q8_0 %s for %s unexpectedly fell back from %s", ggml_op_name(node->op),
                      node->src[0]->name, ctx->backend_str);
            return false;
        }
    }
    if (q8_0_operations != 0 && q8_0_operations != TS_N_Q8_0_WEIGHTS) {
        set_error("Q8_0 graph contains %d accelerated weight operations; expected %d",
                  q8_0_operations, TS_N_Q8_0_WEIGHTS);
        return false;
    }
    return true;
}

/* ── Public API ──────────────────────────────────────────────── */

extern "C" {

TURNSENSE_API const char *turnsense_version(void) {
    return "1.1.0";
}

TURNSENSE_API turnsense_params turnsense_default_params(void) {
    turnsense_params p;
    memset(&p, 0, sizeof(p));
    p.model_path = NULL;
    p.backend = TURNSENSE_BACKEND_AUTO;
    p.n_threads = 0;
    return p;
}

TURNSENSE_API turnsense_ctx *turnsense_load(const turnsense_params *params) {
    clear_error();

    if (!params || !params->model_path || params->model_path[0] == '\0') {
        set_error("params or model_path is NULL/empty");
        return NULL;
    }
    using backend_underlying_t = std::underlying_type_t<turnsense_backend_t>;
    backend_underlying_t backend_value;
    memcpy(&backend_value, &params->backend, sizeof(backend_value));
    if (backend_value != static_cast<backend_underlying_t>(TURNSENSE_BACKEND_AUTO) &&
        backend_value != static_cast<backend_underlying_t>(TURNSENSE_BACKEND_CPU) &&
        backend_value != static_cast<backend_underlying_t>(TURNSENSE_BACKEND_VULKAN) &&
        backend_value != static_cast<backend_underlying_t>(TURNSENSE_BACKEND_METAL) &&
        backend_value != static_cast<backend_underlying_t>(TURNSENSE_BACKEND_CUDA)) {
        set_error("Invalid backend value: %d", (int)backend_value);
        return NULL;
    }
    const turnsense_backend_t requested = static_cast<turnsense_backend_t>(backend_value);
    if (params->n_threads < 0) {
        set_error("n_threads must be >= 0");
        return NULL;
    }

    /* Load GGUF metadata */
    struct ggml_context *ctx_meta = NULL;
    struct gguf_init_params gguf_params = {};
    gguf_params.no_alloc = true;
    gguf_params.ctx = &ctx_meta;

    struct gguf_context *gguf_ctx = gguf_init_from_file(params->model_path, gguf_params);
    if (!gguf_ctx) {
        set_error("Failed to load GGUF file: %s", params->model_path);
        return NULL;
    }

    /* Validate architecture */
    int64_t arch_key = gguf_find_key(gguf_ctx, "general.architecture");
    if (arch_key < 0) {
        set_error("GGUF missing general.architecture key");
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }
    const char *arch = gguf_get_val_str(gguf_ctx, arch_key);
    if (strcmp(arch, "turnsense") != 0) {
        set_error("Unsupported architecture: %s (expected turnsense)", arch);
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }
    if (!validate_architecture_metadata(gguf_ctx)) {
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }
    turnsense::Tokenizer tokenizer;
    if (!load_tokenizer_metadata(gguf_ctx, &tokenizer)) {
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }

    /* Validate all tensor names, types, shapes */
    if (!validate_all_tensors(gguf_ctx)) {
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }
    if (!validate_storage_policy(gguf_ctx)) {
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }

    /* Backend selection */
    ggml_backend_t backend = NULL;
    ggml_backend_t backend_cpu = NULL;
    const char *backend_name_str = "CPU";

    bool want_metal =
        (requested == TURNSENSE_BACKEND_METAL) || (requested == TURNSENSE_BACKEND_AUTO);

    if (want_metal) {
#ifdef TURNSENSE_HAS_METAL
        backend = ggml_backend_metal_init();
        if (backend) {
            backend_name_str = "Metal";
            backend_cpu = ggml_backend_cpu_init();
        } else if (requested == TURNSENSE_BACKEND_METAL) {
            set_error("Failed to initialize Metal backend");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
#else
        if (requested == TURNSENSE_BACKEND_METAL) {
            set_error("Metal backend not compiled in");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
#endif
    }

    bool want_cuda =
        (requested == TURNSENSE_BACKEND_CUDA) ||
        (requested == TURNSENSE_BACKEND_AUTO && !backend);

    if (!backend && want_cuda) {
#ifdef TURNSENSE_HAS_CUDA
        if (ggml_backend_cuda_get_device_count() > 0) {
            backend = ggml_backend_cuda_init(0);
        }
        if (backend) {
            backend_name_str = "CUDA";
            backend_cpu = ggml_backend_cpu_init();
        } else if (requested == TURNSENSE_BACKEND_CUDA) {
            set_error("Failed to initialize CUDA backend");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
#else
        if (requested == TURNSENSE_BACKEND_CUDA) {
            set_error("CUDA backend not compiled in");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
#endif
    }

    bool want_vulkan =
        (requested == TURNSENSE_BACKEND_VULKAN) ||
        (requested == TURNSENSE_BACKEND_AUTO && !backend);

    if (!backend && want_vulkan) {
#ifdef TURNSENSE_HAS_VULKAN
        backend = ggml_backend_vk_init(0);
        if (backend) {
            backend_name_str = "Vulkan";
            backend_cpu = ggml_backend_cpu_init();
        } else if (requested == TURNSENSE_BACKEND_VULKAN) {
            set_error("Failed to initialize Vulkan backend");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
#else
        if (requested == TURNSENSE_BACKEND_VULKAN) {
            set_error("Vulkan backend not compiled in");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
#endif
    }

    if (!backend) {
        backend = ggml_backend_cpu_init();
        if (!backend) {
            set_error("Failed to initialize CPU backend");
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
        backend_name_str = "CPU";
    }

    int n_threads = params->n_threads > 0 ? params->n_threads : 4;
    ggml_backend_t cpu_be = backend_cpu ? backend_cpu : backend;
    ggml_backend_cpu_set_n_threads(cpu_be, n_threads);

    /* Allocate weight context */
    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    struct ggml_init_params ctx_params = {};
    ctx_params.mem_size = ggml_tensor_overhead() * (size_t)n_tensors;
    ctx_params.mem_buffer = NULL;
    ctx_params.no_alloc = true;

    struct ggml_context *ctx_weights = ggml_init(ctx_params);
    if (!ctx_weights) {
        set_error("Failed to allocate weight context");
        ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }

    /* Create tensors from GGUF metadata */
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *tname = gguf_get_tensor_name(gguf_ctx, i);
        const int64_t *ne = gguf_get_tensor_ne(gguf_ctx, i);
        enum ggml_type type = gguf_get_tensor_type(gguf_ctx, i);

        int n_dims = 0;
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            if (ne[d] > 1)
                n_dims = d + 1;
        }
        if (n_dims == 0)
            n_dims = 1;
        /* classifier.weight [hidden,2] must stay rank-2 */
        if (strcmp(tname, "classifier.weight") == 0)
            n_dims = 2;

        struct ggml_tensor *t = ggml_new_tensor(ctx_weights, type, n_dims, ne);
        ggml_set_name(t, tname);
    }

    /* Allocate backend buffer for weights */
    ggml_backend_buffer_t buf_weights = ggml_backend_alloc_ctx_tensors(ctx_weights, backend);
    if (!buf_weights) {
        set_error("Failed to allocate weight buffer");
        ggml_free(ctx_weights);
        ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }
    ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    /* Read weights from GGUF file */
    FILE *f = ggml_fopen(params->model_path, "rb");
    if (!f) {
        set_error("Failed to open model file for weight reading");
        ggml_backend_buffer_free(buf_weights);
        ggml_free(ctx_weights);
        ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }

    size_t data_offset = gguf_get_data_offset(gguf_ctx);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *tname = gguf_get_tensor_name(gguf_ctx, i);
        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, i);
        size_t tensor_size = gguf_get_tensor_size(gguf_ctx, i);
        if ((uint64_t)tensor_offset > UINT64_MAX - (uint64_t)data_offset) {
            fclose(f);
            set_error("Tensor file offset overflow: %s", tname);
            ggml_backend_buffer_free(buf_weights);
            ggml_free(ctx_weights);
            ggml_backend_free(backend);
            if (backend_cpu)
                ggml_backend_free(backend_cpu);
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
        const uint64_t file_offset = (uint64_t)data_offset + (uint64_t)tensor_offset;

        struct ggml_tensor *t = ggml_get_tensor(ctx_weights, tname);
        if (!t) {
            fclose(f);
            set_error("Tensor not found in context: %s", tname);
            ggml_backend_buffer_free(buf_weights);
            ggml_free(ctx_weights);
            ggml_backend_free(backend);
            if (backend_cpu)
                ggml_backend_free(backend_cpu);
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }

        void *buf = malloc(tensor_size);
        if (!buf) {
            fclose(f);
            set_error("Out of memory loading tensor %s", tname);
            ggml_backend_buffer_free(buf_weights);
            ggml_free(ctx_weights);
            ggml_backend_free(backend);
            if (backend_cpu)
                ggml_backend_free(backend_cpu);
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }

        if (seek_model_file(f, file_offset) != 0) {
            free(buf);
            fclose(f);
            set_error("Failed to seek to tensor %s", tname);
            ggml_backend_buffer_free(buf_weights);
            ggml_free(ctx_weights);
            ggml_backend_free(backend);
            if (backend_cpu)
                ggml_backend_free(backend_cpu);
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }
        if (fread(buf, 1, tensor_size, f) != tensor_size) {
            free(buf);
            fclose(f);
            set_error("Failed to read tensor %s", tname);
            ggml_backend_buffer_free(buf_weights);
            ggml_free(ctx_weights);
            ggml_backend_free(backend);
            if (backend_cpu)
                ggml_backend_free(backend_cpu);
            gguf_free(gguf_ctx);
            ggml_free(ctx_meta);
            return NULL;
        }

        ggml_backend_tensor_set(t, buf, 0, tensor_size);
        free(buf);
    }
    fclose(f);

    /* Allocate context struct */
    turnsense_ctx *ctx = new (std::nothrow) turnsense_ctx();
    if (!ctx) {
        set_error("Out of memory allocating context");
        ggml_backend_buffer_free(buf_weights);
        ggml_free(ctx_weights);
        ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }

    ctx->backend = backend;
    ctx->backend_cpu = backend_cpu;
    ctx->buf_weights = buf_weights;
    ctx->ctx_weights = ctx_weights;
    ctx->tokenizer = std::move(tokenizer);
    strncpy(ctx->backend_str, backend_name_str, sizeof(ctx->backend_str) - 1);

    /* Scheduler with CPU fallback for GPU backends */
    if (backend_cpu && backend_cpu != backend) {
        ggml_backend_t backends[] = {backend, backend_cpu};
        ctx->sched = ggml_backend_sched_new(backends, NULL, 2, 16384, false, true);
    } else {
        ggml_backend_t backends[] = {backend};
        ctx->sched = ggml_backend_sched_new(backends, NULL, 1, 16384, false, true);
    }

    if (!ctx->sched) {
        set_error("Failed to create backend scheduler");
        turnsense_free(ctx);
        gguf_free(gguf_ctx);
        ggml_free(ctx_meta);
        return NULL;
    }

    snprintf(ctx->model_info, sizeof(ctx->model_info),
             "model=turnsense arch=SmolLM2 format=GGUF tensors=%lld "
             "hidden=%d layers=%d q_heads=%d kv_heads=%d backend=%s threads=%d",
             (long long)n_tensors, TS_HIDDEN, TS_N_LAYERS, TS_N_Q_HEADS, TS_N_KV_HEADS,
             backend_name_str, n_threads);

    gguf_free(gguf_ctx);
    ggml_free(ctx_meta);
    return ctx;
}

TURNSENSE_API void turnsense_free(turnsense_ctx *ctx) {
    if (!ctx)
        return;
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    if (ctx->buf_weights)
        ggml_backend_buffer_free(ctx->buf_weights);
    if (ctx->ctx_weights)
        ggml_free(ctx->ctx_weights);
    if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend)
        ggml_backend_free(ctx->backend_cpu);
    if (ctx->backend)
        ggml_backend_free(ctx->backend);
    delete ctx;
}

TURNSENSE_API turnsense_result turnsense_predict_tokens(turnsense_ctx *ctx, const int32_t *tokens,
                                                        int n_tokens) {
    clear_error();

    if (!ctx) {
        set_error("ctx is NULL");
        return make_error_result();
    }
    const std::lock_guard<std::recursive_mutex> lock(ctx->mutex);
    if (!tokens) {
        set_error("tokens is NULL");
        return make_error_result();
    }
    if (n_tokens <= 0) {
        set_error("n_tokens must be > 0");
        return make_error_result();
    }
    if (n_tokens > TS_MAX_SEQ) {
        set_error("n_tokens (%d) exceeds max sequence length (%d)", n_tokens, TS_MAX_SEQ);
        return make_error_result();
    }

    /* Validate token range */
    for (int i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= TS_VOCAB) {
            set_error("Token %d at position %d out of range [0, %d)", tokens[i], i, TS_VOCAB);
            return make_error_result();
        }
    }

    /* Compute context */
    size_t buf_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(16384, false);
    struct ggml_init_params gparams = {};
    gparams.mem_size = buf_size;
    gparams.mem_buffer = NULL;
    gparams.no_alloc = true;

    struct ggml_context *ctx_compute = ggml_init(gparams);
    if (!ctx_compute) {
        set_error("Failed to allocate compute context");
        return make_error_result();
    }

    /* Input tensor */
    struct ggml_tensor *inp_tokens = ggml_new_tensor_1d(ctx_compute, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_tokens, "tokens");
    ggml_set_input(inp_tokens);

    /* Build graph */
    struct ggml_cgraph *graph = build_graph(ctx, ctx_compute, inp_tokens, n_tokens);

    /* Allocate graph */
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, graph)) {
        set_error("Failed to allocate computation graph");
        ggml_free(ctx_compute);
        return make_error_result();
    }
    if (!validate_q8_0_backend_placement(ctx, graph)) {
        ggml_free(ctx_compute);
        return make_error_result();
    }

    /* Set token IDs */
    ggml_backend_tensor_set(inp_tokens, tokens, 0, (size_t)n_tokens * sizeof(int32_t));

    /* Set position IDs */
    struct ggml_tensor *pos_tensor = ggml_graph_get_tensor(graph, "pos");
    if (pos_tensor) {
        int32_t *pos_data = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
        if (!pos_data) {
            set_error("Out of memory for position IDs");
            ggml_free(ctx_compute);
            return make_error_result();
        }
        for (int i = 0; i < n_tokens; i++)
            pos_data[i] = i;
        ggml_backend_tensor_set(pos_tensor, pos_data, 0, (size_t)n_tokens * sizeof(int32_t));
        free(pos_data);
    }

    /* Set causal mask: lower-triangle+diag = 0, upper = -inf (F16) */
    struct ggml_tensor *mask_tensor = ggml_graph_get_tensor(graph, "causal_mask");
    if (mask_tensor) {
        size_t mask_elems = (size_t)n_tokens * (size_t)n_tokens;
        uint16_t *mask_data = (uint16_t *)malloc(mask_elems * sizeof(uint16_t));
        if (!mask_data) {
            set_error("Out of memory for causal mask");
            ggml_free(ctx_compute);
            return make_error_result();
        }
        const uint16_t f16_zero = 0x0000;
        const uint16_t f16_neg_inf = 0xFC00;
        for (int row = 0; row < n_tokens; row++) {
            for (int col = 0; col < n_tokens; col++) {
                /* ne[0] = col (KV dim), ne[1] = row (query dim) */
                mask_data[row * n_tokens + col] = (col <= row) ? f16_zero : f16_neg_inf;
            }
        }
        ggml_backend_tensor_set(mask_tensor, mask_data, 0, mask_elems * sizeof(uint16_t));
        free(mask_data);
    }

    /* Compute */
    enum ggml_status status = ggml_backend_sched_graph_compute(ctx->sched, graph);
    if (status != GGML_STATUS_SUCCESS) {
        set_error("Graph computation failed: %s", ggml_status_to_string(status));
        ggml_free(ctx_compute);
        return make_error_result();
    }

    /* Read output probabilities */
    struct ggml_tensor *output = ggml_graph_get_tensor(graph, "output");
    if (!output) {
        set_error("Output tensor not found in graph");
        ggml_free(ctx_compute);
        return make_error_result();
    }

    float probs[TS_N_CLASSES];
    ggml_backend_tensor_get(output, probs, 0, sizeof(probs));
    ggml_free(ctx_compute);

    turnsense_result result;
    result.prob_non_eou = probs[0];
    result.prob_eou = probs[1];
    result.label = (probs[1] > probs[0]) ? 1 : 0;
    return result;
}

TURNSENSE_API void turnsense_set_tokenizer(turnsense_ctx *ctx, turnsense_tokenize_fn tokenize_fn,
                                           void *user_data) {
    if (!ctx)
        return;
    const std::lock_guard<std::recursive_mutex> lock(ctx->mutex);
    ctx->tokenize_fn = tokenize_fn;
    ctx->tokenize_user_data = user_data;
}

TURNSENSE_API turnsense_result turnsense_predict_text(turnsense_ctx *ctx, const char *text) {
    clear_error();

    if (!ctx) {
        set_error("ctx is NULL");
        return make_error_result();
    }
    const std::lock_guard<std::recursive_mutex> lock(ctx->mutex);
    if (!text) {
        set_error("text is NULL");
        return make_error_result();
    }
    int32_t token_buf[TS_MAX_SEQ];
    int n;
    if (ctx->tokenize_fn) {
        n = ctx->tokenize_fn(text, token_buf, TS_MAX_SEQ, ctx->tokenize_user_data);
    } else {
        n = turnsense_tokenize(ctx, text, token_buf, TS_MAX_SEQ);
    }
    if (n <= 0) {
        if (g_last_error[0] == '\0') {
            set_error("Tokenization failed or produced 0 tokens");
        }
        return make_error_result();
    }
    if (n > TS_MAX_SEQ)
        n = TS_MAX_SEQ;

    return turnsense_predict_tokens(ctx, token_buf, n);
}

TURNSENSE_API int turnsense_tokenize(const turnsense_ctx *ctx, const char *text,
                                     int32_t *out_tokens, int capacity) {
    clear_error();
    if (!ctx) {
        set_error("ctx is NULL");
        return -1;
    }
    const std::lock_guard<std::recursive_mutex> lock(ctx->mutex);
    if (!text) {
        set_error("text is NULL");
        return -1;
    }
    if (!out_tokens || capacity <= 0) {
        set_error("out_tokens is NULL or capacity is not positive");
        return -1;
    }
    const std::vector<int32_t> tokens = ctx->tokenizer.encode_user_turn(text);
    if (tokens.empty()) {
        set_error("Embedded tokenizer produced no tokens");
        return -1;
    }
    const int count = (int)fmin((double)tokens.size(), (double)capacity);
    memcpy(out_tokens, tokens.data(), (size_t)count * sizeof(int32_t));
    return count;
}

TURNSENSE_API const char *turnsense_last_error(void) {
    return g_last_error;
}

TURNSENSE_API const char *turnsense_backend_name(const turnsense_ctx *ctx) {
    if (!ctx)
        return "none";
    return ctx->backend_str;
}

TURNSENSE_API const char *turnsense_model_info(const turnsense_ctx *ctx) {
    if (!ctx)
        return "";
    return ctx->model_info;
}

/* ── Memory accounting ─────────────────────────────────────────── */

TURNSENSE_API int turnsense_mem_usage_get(const turnsense_ctx *ctx, turnsense_mem_usage *usage) {
    clear_error();
    if (!usage) {
        set_error("usage is NULL");
        return -1;
    }
    memset(usage, 0, sizeof(*usage));
    if (!ctx) {
        set_error("ctx is NULL");
        return -1;
    }

    const std::lock_guard<std::recursive_mutex> lock(ctx->mutex);
    struct ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(ggml_backend_get_device(ctx->backend), &props);
    const bool primary_is_cpu = props.type == GGML_BACKEND_DEVICE_TYPE_CPU;
    const int64_t weight_bytes = (int64_t)ggml_backend_buffer_get_size(ctx->buf_weights);
    const int64_t sched_primary =
        (int64_t)ggml_backend_sched_get_buffer_size(ctx->sched, ctx->backend);
    int64_t sched_fallback = 0;
    if (ctx->backend_cpu && ctx->backend_cpu != ctx->backend) {
        sched_fallback = (int64_t)ggml_backend_sched_get_buffer_size(ctx->sched, ctx->backend_cpu);
    }
    const int64_t sched_host = (primary_is_cpu ? sched_primary : 0) + sched_fallback;

    /* Fixed tokenizer allowance, not a measurement of live heap allocations. */
    const int64_t tokenizer_bytes = TS_VOCAB * 8 + 32768 * 16;
    usage->abi_version = TURNSENSE_MEM_ABI_VERSION;
    usage->weight_bytes = weight_bytes;
    usage->sched_bytes = sched_primary + sched_fallback;
    usage->host_bytes = (int64_t)sizeof(turnsense_ctx) +
                        (int64_t)ggml_get_mem_size(ctx->ctx_weights) + tokenizer_bytes + sched_host;
    usage->device_bytes = primary_is_cpu ? 0 : weight_bytes + sched_primary;
    snprintf(usage->device_backend, sizeof(usage->device_backend), "%s", ctx->backend_str);
    if (props.name) {
        snprintf(usage->device_name, sizeof(usage->device_name), "%s", props.name);
    }
    usage->device_free = (uint64_t)props.memory_free;
    usage->device_total = (uint64_t)props.memory_total;

    return 0;
}

TURNSENSE_API int turnsense_mem_estimate(const char *model_path, int64_t *out_bytes) {
    clear_error();
    if (!out_bytes) {
        set_error("out_bytes is NULL");
        return -1;
    }
    *out_bytes = 0;
    if (!model_path || model_path[0] == '\0') {
        set_error("model_path is NULL/empty");
        return -1;
    }

    struct gguf_init_params gp = {};
    gp.no_alloc = true;
    gp.ctx = NULL;

    struct gguf_context *gguf_ctx = gguf_init_from_file(model_path, gp);
    if (!gguf_ctx) {
        set_error("Failed to read GGUF metadata: %s", model_path);
        return -1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    int64_t total = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        const uint64_t tensor_bytes = gguf_get_tensor_size(gguf_ctx, i);
        if (tensor_bytes > (uint64_t)(INT64_MAX - total)) {
            gguf_free(gguf_ctx);
            set_error("GGUF tensor byte total exceeds INT64_MAX");
            return -1;
        }
        total += (int64_t)tensor_bytes;
    }
    gguf_free(gguf_ctx);
    *out_bytes = total;
    return 0;
}

} /* extern "C" */
