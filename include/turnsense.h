/* turnsense.h — Stable C ABI for TurnSense token-level turn-taking inference
 *
 * Copyright (c) 2026 TurnSense.cpp authors. MIT License.
 *
 * This library loads a TurnSense GGUF model (SmolLM2-based binary classifier)
 * and runs inference on token sequences to predict turn-taking probability.
 *
 * Architecture: SmolLM2 — 30 layers, GQA (9Q/3KV), SwiGLU, NeoX RoPE.
 * The model selects the last real token's hidden state, applies a linear
 * classifier [576,2], and returns softmax probabilities over {no-turn, turn}.
 *
 * Thread safety: Calls on a context are internally serialized and may be made
 * from multiple threads. Do not call turnsense_free while another call using
 * that context is in progress.
 */

#ifndef TURNSENSE_H
#define TURNSENSE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Symbol visibility ────────────────────────────────────────────── */

#if defined(_WIN32) || defined(__CYGWIN__)
#ifdef TURNSENSE_BUILD
#define TURNSENSE_API __declspec(dllexport)
#else
#define TURNSENSE_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#ifdef TURNSENSE_BUILD
#define TURNSENSE_API __attribute__((visibility("default")))
#else
#define TURNSENSE_API
#endif
#else
#define TURNSENSE_API
#endif

/* ── Version ──────────────────────────────────────────────────────── */

#define TURNSENSE_VERSION_MAJOR 1
#define TURNSENSE_VERSION_MINOR 1
#define TURNSENSE_VERSION_PATCH 0

/* ── Opaque context ───────────────────────────────────────────────── */

typedef struct turnsense_ctx turnsense_ctx;

/* ── Backend enumeration ──────────────────────────────────────────── */

typedef enum {
    TURNSENSE_BACKEND_AUTO = 0, /* Metal/CUDA/Vulkan if available, else CPU */
    TURNSENSE_BACKEND_CPU = 1,
    TURNSENSE_BACKEND_VULKAN = 2,
    TURNSENSE_BACKEND_METAL = 3,
    TURNSENSE_BACKEND_CUDA = 4,
} turnsense_backend_t;

/* ── Parameters ───────────────────────────────────────────────────── */

typedef struct {
    const char *model_path;      /* Path to .gguf model file (required) */
    turnsense_backend_t backend; /* Backend selection */
    int n_threads;               /* CPU threads (0 = auto/4, must be >= 0) */
} turnsense_params;

/* Return default parameters. model_path is NULL and must be set. */
TURNSENSE_API turnsense_params turnsense_default_params(void);

/* ── Lifecycle ────────────────────────────────────────────────────── */

/* Load model and allocate compute context. Returns NULL on failure.
 * Check turnsense_last_error() for details on NULL.
 * Performs strict validation of GGUF metadata, tensor names, types, and shapes. */
TURNSENSE_API turnsense_ctx *turnsense_load(const turnsense_params *params);

/* Free all resources. Safe to call with NULL. */
TURNSENSE_API void turnsense_free(turnsense_ctx *ctx);

/* ── Structured result ────────────────────────────────────────────── */

typedef struct {
    float prob_non_eou; /* Probability of class 0 (NON_EOU) */
    float prob_eou;     /* Probability of class 1 (EOU) */
    int label;          /* Predicted label: 0 or 1 (argmax) */
} turnsense_result;

/* ── Token inference ──────────────────────────────────────────────── */

/* Run inference on a token sequence.
 *
 * tokens:   array of token IDs (int32_t), each in [0, vocab_size=49152)
 * n_tokens: number of tokens (must be > 0 and <= 256)
 *
 * The model processes all tokens with causal attention, selects the hidden
 * state at position (n_tokens - 1), applies the classifier head, and returns
 * softmax probabilities over {no_turn, turn}.
 *
 * Returns turnsense_result with valid probabilities on success.
 * On error: prob_non_eou = prob_eou = NaN, label = -1.
 * Check turnsense_last_error() for details. */
TURNSENSE_API turnsense_result turnsense_predict_tokens(turnsense_ctx *ctx, const int32_t *tokens,
                                                        int n_tokens);

/* ── Text inference (tokenizer interface) ─────────────────────────── */

/* Tokenizer callback type. Tokenize `text` into `out_tokens` (max `max_tokens`).
 * Return the number of tokens written, or -1 on error.
 * The library does NOT own or free the text pointer. */
typedef int (*turnsense_tokenize_fn)(const char *text, int32_t *out_tokens, int max_tokens,
                                     void *user_data);

/* Set a tokenizer callback for text inference. Pass NULL to clear.
 * The callback and user_data must remain valid for the lifetime of ctx. */
TURNSENSE_API void turnsense_set_tokenizer(turnsense_ctx *ctx, turnsense_tokenize_fn tokenize_fn,
                                           void *user_data);

/* Tokenize a transcript with the model's embedded tokenizer and prepend the
 * required literal "<|user|> " prompt. Returns the number of token IDs written,
 * or -1 on error. If capacity is smaller than the encoded sequence, the result
 * is truncated to capacity. */
TURNSENSE_API int turnsense_tokenize(const turnsense_ctx *ctx, const char *text,
                                     int32_t *out_tokens, int capacity);

/* Run inference on text using the tokenizer embedded in the GGUF.
 *
 * text: null-terminated UTF-8 string
 *
 * A callback installed with turnsense_set_tokenizer overrides the embedded
 * tokenizer for applications that require custom preprocessing. */
TURNSENSE_API turnsense_result turnsense_predict_text(turnsense_ctx *ctx, const char *text);

/* ── Diagnostics ──────────────────────────────────────────────────── */

/* Return last error message (thread-local). Never NULL; empty if no error. */
TURNSENSE_API const char *turnsense_last_error(void);

/* Return the active backend name (e.g. "Vulkan", "CPU"). */
TURNSENSE_API const char *turnsense_backend_name(const turnsense_ctx *ctx);

/* Return model and backend information string. Owned by ctx. */
TURNSENSE_API const char *turnsense_model_info(const turnsense_ctx *ctx);

/* ── Version query ────────────────────────────────────────────────── */

/* Return version string, e.g. "1.0.0". Static storage. */
TURNSENSE_API const char *turnsense_version(void);

#ifdef __cplusplus
}
#endif

#endif /* TURNSENSE_H */
