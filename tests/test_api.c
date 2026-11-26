/* test_api.c — API validation tests for TurnSense
 *
 * API error handling and diagnostics do not require a model. Additional
 * integration checks run when a GGUF model is configured.
 */

#include "turnsense.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <threads.h>
#include <math.h>

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name)                                                                                 \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  [TEST] %s ... ", name);                                                          \
    } while (0)
#define PASS()                                                                                     \
    do {                                                                                           \
        tests_passed++;                                                                            \
        printf("PASS\n");                                                                          \
    } while (0)
#define FAIL(msg)                                                                                  \
    do {                                                                                           \
        printf("FAIL: %s\n", msg);                                                                 \
    } while (0)

/* ── Version and params ──────────────────────────────────────────── */

static void test_version(void) {
    TEST("version");
    const char *v = turnsense_version();
    if (v && strcmp(v, "1.1.0") == 0) {
        PASS();
    } else {
        FAIL("unexpected version string");
    }
}

static void test_default_params(void) {
    TEST("default_params");
    turnsense_params p = turnsense_default_params();
    if (p.model_path == NULL && p.backend == TURNSENSE_BACKEND_AUTO && p.n_threads == 0) {
        PASS();
    } else {
        FAIL("unexpected default values");
    }
}

/* ── Load error handling ─────────────────────────────────────────── */

static void test_load_null_params(void) {
    TEST("load_null_params");
    turnsense_ctx *ctx = turnsense_load(NULL);
    if (!ctx && strlen(turnsense_last_error()) > 0) {
        PASS();
    } else {
        FAIL("should return NULL with error");
        turnsense_free(ctx);
    }
}

static void test_load_null_path(void) {
    TEST("load_null_path");
    turnsense_params p = turnsense_default_params();
    turnsense_ctx *ctx = turnsense_load(&p);
    if (!ctx && strlen(turnsense_last_error()) > 0) {
        PASS();
    } else {
        FAIL("should return NULL for NULL model_path");
        turnsense_free(ctx);
    }
}

static void test_load_empty_path(void) {
    TEST("load_empty_path");
    turnsense_params p = turnsense_default_params();
    p.model_path = "";
    turnsense_ctx *ctx = turnsense_load(&p);
    if (!ctx && strlen(turnsense_last_error()) > 0) {
        PASS();
    } else {
        FAIL("should reject empty model_path");
        turnsense_free(ctx);
    }
}

static void test_load_nonexistent(void) {
    TEST("load_nonexistent");
    turnsense_params p = turnsense_default_params();
    p.model_path = "/nonexistent/turnsense.gguf";
    turnsense_ctx *ctx = turnsense_load(&p);
    if (!ctx && strlen(turnsense_last_error()) > 0) {
        PASS();
    } else {
        FAIL("should return NULL for missing file");
        turnsense_free(ctx);
    }
}

static void test_invalid_backend(void) {
    TEST("invalid_backend");
    turnsense_params p = turnsense_default_params();
    p.model_path = "/nonexistent/turnsense.gguf";
    p.backend = (turnsense_backend_t)99;
    turnsense_ctx *ctx = turnsense_load(&p);
    if (!ctx && strstr(turnsense_last_error(), "backend")) {
        PASS();
    } else {
        FAIL("invalid backend not rejected");
        turnsense_free(ctx);
    }
}

static void test_negative_threads(void) {
    TEST("negative_threads");
    turnsense_params p = turnsense_default_params();
    p.model_path = "/nonexistent/turnsense.gguf";
    p.n_threads = -1;
    turnsense_ctx *ctx = turnsense_load(&p);
    if (!ctx && strstr(turnsense_last_error(), "n_threads")) {
        PASS();
    } else {
        FAIL("negative n_threads not rejected");
        turnsense_free(ctx);
    }
}

/* ── Predict error handling ──────────────────────────────────────── */

static void test_predict_null_ctx(void) {
    TEST("predict_null_ctx");
    int32_t tokens[] = {1, 2, 3};
    turnsense_result r = turnsense_predict_tokens(NULL, tokens, 3);
    if (isnan(r.prob_eou) && r.label == -1) {
        PASS();
    } else {
        FAIL("should return error result for NULL ctx");
    }
}

static void test_predict_null_tokens(void) {
    TEST("predict_null_tokens");
    turnsense_result r = turnsense_predict_tokens(NULL, NULL, 5);
    if (isnan(r.prob_eou) && r.label == -1) {
        PASS();
    } else {
        FAIL("should return error for NULL tokens");
    }
}

static void test_predict_zero_tokens(void) {
    TEST("predict_zero_tokens");
    int32_t tokens[] = {0};
    turnsense_result r = turnsense_predict_tokens(NULL, tokens, 0);
    if (isnan(r.prob_eou) && r.label == -1) {
        PASS();
    } else {
        FAIL("should return error for 0 tokens");
    }
}

static void test_predict_too_many_tokens(void) {
    TEST("predict_too_many_tokens");
    /* n_tokens > 256 should fail (even with NULL ctx, checked after ctx) */
    turnsense_result r = turnsense_predict_tokens(NULL, NULL, 300);
    if (isnan(r.prob_eou) && r.label == -1) {
        PASS();
    } else {
        FAIL("should reject >256 tokens");
    }
}

/* ── Text inference error handling ───────────────────────────────── */

static void test_predict_text_null_ctx(void) {
    TEST("predict_text_null_ctx");
    turnsense_result r = turnsense_predict_text(NULL, "hello");
    if (isnan(r.prob_eou) && r.label == -1) {
        PASS();
    } else {
        FAIL("should return error with NULL ctx");
    }
}

static void test_predict_text_null_text(void) {
    TEST("predict_text_null_text");
    turnsense_result r = turnsense_predict_text(NULL, NULL);
    if (isnan(r.prob_eou) && r.label == -1) {
        PASS();
    } else {
        FAIL("should return error for NULL text");
    }
}

/* ── Lifecycle safety ────────────────────────────────────────────── */

static void test_free_null(void) {
    TEST("free_null");
    turnsense_free(NULL); /* must not crash */
    PASS();
}

/* ── Diagnostics ─────────────────────────────────────────────────── */

static void test_last_error(void) {
    TEST("last_error_populated");
    turnsense_predict_tokens(NULL, NULL, 0);
    const char *err = turnsense_last_error();
    if (err && strlen(err) > 0) {
        PASS();
    } else {
        FAIL("expected non-empty error");
    }
}

static void test_last_error_never_null(void) {
    TEST("last_error_never_null");
    const char *err = turnsense_last_error();
    if (err != NULL) {
        PASS();
    } else {
        FAIL("last_error returned NULL");
    }
}

static void test_backend_name_null(void) {
    TEST("backend_name_null_ctx");
    const char *name = turnsense_backend_name(NULL);
    if (name && strcmp(name, "none") == 0) {
        PASS();
    } else {
        FAIL("expected 'none' for NULL ctx");
    }
}

static void test_model_info_null(void) {
    TEST("model_info_null_ctx");
    const char *info = turnsense_model_info(NULL);
    if (info != NULL) {
        PASS();
    } else {
        FAIL("should return non-NULL even for NULL ctx");
    }
}

/* ── Tokenizer interface ─────────────────────────────────────────── */

static void test_set_tokenizer_null_ctx(void) {
    TEST("set_tokenizer_null_ctx");
    /* Must not crash */
    turnsense_set_tokenizer(NULL, NULL, NULL);
    PASS();
}

static void test_tokenize_null_ctx(void) {
    TEST("tokenize_null_ctx");
    int32_t tokens[16];
    if (turnsense_tokenize(NULL, "Hello", tokens, 16) == -1 && strlen(turnsense_last_error()) > 0) {
        PASS();
    } else {
        FAIL("expected tokenizer to reject NULL context");
    }
}

/* ── Memory accounting ───────────────────────────────────────────── */

static void test_mem_usage_errors(void) {
    TEST("mem_usage_errors");
    turnsense_mem_usage usage;
    const unsigned char zero[sizeof(usage)] = {0};
    memset(&usage, 0xff, sizeof(usage));
    if (turnsense_mem_usage_get(NULL, &usage) != -1 || memcmp(&usage, zero, sizeof(usage)) != 0 ||
        !turnsense_last_error()[0]) {
        FAIL("expected a zeroed usage struct and diagnostic for NULL context");
    } else if (turnsense_mem_usage_get(NULL, NULL) != -1 || !turnsense_last_error()[0]) {
        FAIL("expected an error for NULL usage output");
    } else {
        PASS();
    }
}

static void test_mem_estimate_errors(void) {
    TEST("mem_estimate_errors");
    const char *missing_path = "/nonexistent/turnsense.gguf";
    const char *paths[] = {NULL, "", missing_path};
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        int64_t bytes = -1;
        if (turnsense_mem_estimate(paths[i], &bytes) != -1 || bytes != 0 ||
            !turnsense_last_error()[0]) {
            FAIL("expected zero bytes and a diagnostic for invalid model path");
            return;
        }
    }
    if (turnsense_mem_estimate(missing_path, NULL) != -1 ||
        !strstr(turnsense_last_error(), "out_bytes")) {
        FAIL("expected an error for NULL estimate output");
    } else {
        PASS();
    }
}

#ifdef TURNSENSE_MODEL_PATH
static void test_model_memory_accounting(void) {
    TEST("model_memory_accounting_cpu");
    turnsense_params params = turnsense_default_params();
    params.model_path = TURNSENSE_MODEL_PATH;
    params.backend = TURNSENSE_BACKEND_CPU;
    int64_t estimate = -1;
    if (turnsense_mem_estimate(params.model_path, &estimate) != 0 || estimate <= 0) {
        FAIL("expected a positive weight estimate from GGUF metadata");
        return;
    }
    turnsense_ctx *ctx = turnsense_load(&params);
    if (!ctx) {
        FAIL(turnsense_last_error());
        return;
    }

    turnsense_mem_usage before, after;
    if (turnsense_mem_usage_get(ctx, NULL) != -1) {
        FAIL("expected an error for NULL usage output on a loaded context");
    } else if (turnsense_mem_usage_get(ctx, &before) != 0) {
        FAIL(turnsense_last_error());
    } else if (before.abi_version != TURNSENSE_MEM_ABI_VERSION ||
               strcmp(before.device_backend, "CPU") != 0 || before.device_bytes != 0 ||
               before.weight_bytes < estimate || before.host_bytes <= before.sched_bytes ||
               before.host_bytes - before.sched_bytes >= before.weight_bytes) {
        FAIL("CPU weights should be reported separately from host overhead and device bytes");
    } else if (turnsense_predict_text(ctx, "Hello").label == -1) {
        FAIL(turnsense_last_error());
    } else if (turnsense_mem_usage_get(ctx, &after) != 0) {
        FAIL(turnsense_last_error());
    } else if (after.sched_bytes <= 0 || after.device_bytes != 0 ||
               after.weight_bytes != before.weight_bytes ||
               after.host_bytes - before.host_bytes != after.sched_bytes - before.sched_bytes) {
        FAIL("CPU scratch should be counted in host bytes after inference");
    } else {
        PASS();
    }
    turnsense_free(ctx);
}

typedef struct {
    turnsense_ctx *ctx;
    int ok;
} concurrent_call;

static int predict_concurrently(void *opaque) {
    concurrent_call *call = (concurrent_call *)opaque;
    call->ok = 1;
    for (int i = 0; i < 3; ++i) {
        const turnsense_result result = turnsense_predict_text(call->ctx, "Hello");
        if (!isfinite(result.prob_eou) || fabsf(result.prob_eou - 0.753258824f) >= 2e-5f ||
            result.label != 1) {
            call->ok = 0;
            break;
        }
    }
    return 0;
}

static void test_concurrent_context(void) {
    TEST("concurrent_calls_on_one_context");
    turnsense_params params = turnsense_default_params();
    params.model_path = TURNSENSE_MODEL_PATH;
    params.backend = TURNSENSE_BACKEND_CPU;
    turnsense_ctx *ctx = turnsense_load(&params);
    if (!ctx) {
        FAIL(turnsense_last_error());
        return;
    }

    enum { THREAD_COUNT = 4 };
    thrd_t threads[THREAD_COUNT];
    concurrent_call calls[THREAD_COUNT];
    int created = 0;
    for (; created < THREAD_COUNT; ++created) {
        calls[created].ctx = ctx;
        calls[created].ok = 0;
        if (thrd_create(&threads[created], predict_concurrently, &calls[created]) != thrd_success) {
            break;
        }
    }
    int ok = created == THREAD_COUNT;
    for (int i = 0; i < created; ++i) {
        int thread_result = -1;
        thrd_join(threads[i], &thread_result);
        ok = ok && thread_result == 0 && calls[i].ok;
    }
    if (ok) {
        PASS();
    } else {
        FAIL("concurrent inference failed or was nondeterministic");
    }
    turnsense_free(ctx);
}

static void test_model_integration(void) {
    TEST("model_tokenizer_and_text_inference");
    turnsense_params params = turnsense_default_params();
    params.model_path = TURNSENSE_MODEL_PATH;
    params.backend = TURNSENSE_BACKEND_CPU;
    turnsense_ctx *ctx = turnsense_load(&params);
    if (!ctx) {
        FAIL(turnsense_last_error());
        return;
    }
    const int32_t expected[] = {44, 108, 4093, 108, 46, 38699};
    int32_t tokens[256];
    const int count = turnsense_tokenize(ctx, "Hello", tokens, 256);
    turnsense_result from_text = turnsense_predict_text(ctx, "Hello");
    turnsense_result from_tokens =
        turnsense_predict_tokens(ctx, expected, (int)(sizeof(expected) / sizeof(expected[0])));
    const int tokens_match = count == (int)(sizeof(expected) / sizeof(expected[0])) &&
                             memcmp(tokens, expected, sizeof(expected)) == 0;
    const int inference_matches = isfinite(from_text.prob_eou) && isfinite(from_tokens.prob_eou) &&
                                  fabsf(from_text.prob_eou - 0.753258824f) < 2e-5f &&
                                  fabsf(from_text.prob_eou - from_tokens.prob_eou) < 1e-7f &&
                                  from_text.label == 1;
    if (tokens_match && inference_matches) {
        PASS();
    } else {
        FAIL("embedded tokenizer or text inference did not match reference");
    }
    turnsense_free(ctx);
}
#endif

/* ── Main ────────────────────────────────────────────────────────── */

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;

    printf("TurnSense API validation tests\n");
    printf("Version: %s\n\n", turnsense_version());

    printf("=== API tests (no model required) ===\n");
    test_version();
    test_default_params();
    test_load_null_params();
    test_load_null_path();
    test_load_empty_path();
    test_load_nonexistent();
    test_invalid_backend();
    test_negative_threads();
    test_predict_null_ctx();
    test_predict_null_tokens();
    test_predict_zero_tokens();
    test_predict_too_many_tokens();
    test_predict_text_null_ctx();
    test_predict_text_null_text();
    test_free_null();
    test_last_error();
    test_last_error_never_null();
    test_backend_name_null();
    test_model_info_null();
    test_set_tokenizer_null_ctx();
    test_tokenize_null_ctx();
    test_mem_usage_errors();
    test_mem_estimate_errors();
#ifdef TURNSENSE_MODEL_PATH
    test_model_memory_accounting();
    test_model_integration();
    test_concurrent_context();
#endif

    printf("\n=== Results: %d/%d passed ===\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
