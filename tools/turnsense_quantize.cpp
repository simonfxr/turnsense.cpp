/* turnsense_quantize.cpp — Native GGUF-to-GGUF TurnSense quantizer
 *
 * Quantizes embedding and transformer projection matrices to upstream ggml
 * Q8_0. RMS norm vectors and the classifier remain F32.
 *
 * Copyright (c) 2026 TurnSense.cpp authors. MIT License.
 */

#include "turnsense.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <new>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kExpectedTensors = 273;
constexpr int64_t kExpectedLayers = 30;
constexpr int64_t kExpectedQuantizedTensors = 1 + 7 * kExpectedLayers;
constexpr const char *kPolicy = "q8_0-matrices-f32-norms-classifier";

bool has_suffix(const std::string &value, const char *suffix) {
    const size_t suffix_length = std::strlen(suffix);
    return value.size() >= suffix_length &&
           value.compare(value.size() - suffix_length, suffix_length, suffix) == 0;
}

bool should_quantize(const std::string &name) {
    if (name == "token_embd.weight") {
        return true;
    }
    if (name.rfind("blk.", 0) != 0) {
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

bool validate_with_runtime(const char *path, const char *description) {
    turnsense_params params = turnsense_default_params();
    params.model_path = path;
    params.backend = TURNSENSE_BACKEND_CPU;
    params.n_threads = 1;
    turnsense_ctx *runtime = turnsense_load(&params);
    if (!runtime) {
        std::fprintf(stderr, "error: %s failed runtime validation: %s\n", description,
                     turnsense_last_error());
        return false;
    }
    turnsense_free(runtime);
    return true;
}

struct Contexts {
    gguf_context *input_gguf = nullptr;
    gguf_context *output_gguf = nullptr;
    ggml_context *input_tensors = nullptr;
    ggml_context *output_meta = nullptr;

    ~Contexts() {
        if (output_gguf) {
            gguf_free(output_gguf);
        }
        if (output_meta) {
            ggml_free(output_meta);
        }
        if (input_gguf) {
            gguf_free(input_gguf);
        }
        if (input_tensors) {
            ggml_free(input_tensors);
        }
        ggml_quantize_free();
    }
};

void usage(const char *program) {
    std::fprintf(stderr, "Usage: %s <turnsense-f32.gguf> <turnsense-q8_0.gguf>\n", program);
}

struct TemporaryOutput {
    explicit TemporaryOutput(std::filesystem::path value) : path(std::move(value)) {}
    ~TemporaryOutput() {
        if (active) {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    }
    void release() {
        active = false;
    }
    std::filesystem::path path;
    bool active = true;
};

} // namespace

static int run(int argc, char **argv) {
    if (argc != 3) {
        usage(argv[0]);
        return 1;
    }

    const std::filesystem::path input_path = std::filesystem::absolute(argv[1]).lexically_normal();
    const std::filesystem::path output_path = std::filesystem::absolute(argv[2]).lexically_normal();
    if (input_path == output_path) {
        std::fprintf(stderr, "error: input and output paths must differ\n");
        return 1;
    }
    if (!std::filesystem::is_regular_file(input_path)) {
        std::fprintf(stderr, "error: input is not a regular file: %s\n", input_path.c_str());
        return 1;
    }
    if (std::filesystem::exists(output_path)) {
        std::fprintf(stderr, "error: refusing to overwrite existing output: %s\n",
                     output_path.c_str());
        return 1;
    }
    const std::filesystem::path output_parent = output_path.parent_path();
    if (!std::filesystem::is_directory(output_parent)) {
        std::fprintf(stderr, "error: output directory does not exist: %s\n", output_parent.c_str());
        return 1;
    }
    if (!validate_with_runtime(input_path.c_str(), "input model")) {
        return 1;
    }

    Contexts contexts;
    gguf_init_params input_params = {};
    input_params.no_alloc = false;
    input_params.ctx = &contexts.input_tensors;
    contexts.input_gguf = gguf_init_from_file(input_path.c_str(), input_params);
    if (!contexts.input_gguf || !contexts.input_tensors) {
        std::fprintf(stderr, "error: failed to load input GGUF\n");
        return 1;
    }

    const int64_t tensor_count = gguf_get_n_tensors(contexts.input_gguf);
    if (tensor_count != kExpectedTensors) {
        std::fprintf(stderr, "error: expected %lld tensors, found %lld\n",
                     static_cast<long long>(kExpectedTensors),
                     static_cast<long long>(tensor_count));
        return 1;
    }

    contexts.output_gguf = gguf_init_empty();
    if (!contexts.output_gguf) {
        std::fprintf(stderr, "error: failed to create output GGUF context\n");
        return 1;
    }
    gguf_set_kv(contexts.output_gguf, contexts.input_gguf);
    gguf_set_val_u32(contexts.output_gguf, "general.file_type", 7);
    gguf_set_val_str(contexts.output_gguf, "general.quantization", "q8_0");
    gguf_set_val_str(contexts.output_gguf, "general.quantization.source", "canonical-f32-gguf");
    gguf_set_val_str(contexts.output_gguf, "general.quantization.policy", kPolicy);

    ggml_init_params metadata_params = {};
    metadata_params.mem_size = static_cast<size_t>(tensor_count + 1) * ggml_tensor_overhead();
    metadata_params.mem_buffer = nullptr;
    metadata_params.no_alloc = true;
    contexts.output_meta = ggml_init(metadata_params);
    if (!contexts.output_meta) {
        std::fprintf(stderr, "error: failed to create output tensor metadata context\n");
        return 1;
    }

    std::vector<std::vector<unsigned char>> tensor_data(static_cast<size_t>(tensor_count));
    int64_t quantized_count = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    ggml_quantize_init(GGML_TYPE_Q8_0);

    for (int64_t index = 0; index < tensor_count; ++index) {
        const char *raw_name = gguf_get_tensor_name(contexts.input_gguf, index);
        if (!raw_name) {
            std::fprintf(stderr, "error: tensor %lld has no name\n", static_cast<long long>(index));
            return 1;
        }
        const std::string name(raw_name);
        ggml_tensor *source = ggml_get_tensor(contexts.input_tensors, raw_name);
        if (!source || !source->data) {
            std::fprintf(stderr, "error: tensor data is unavailable: %s\n", raw_name);
            return 1;
        }
        if (source->type != GGML_TYPE_F32) {
            std::fprintf(stderr, "error: canonical input tensor %s is %s, expected F32\n", raw_name,
                         ggml_type_name(source->type));
            return 1;
        }

        const bool quantize = should_quantize(name);
        const ggml_type output_type = quantize ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        const int dimensions = ggml_n_dims(source);
        ggml_tensor *output =
            ggml_new_tensor(contexts.output_meta, output_type, dimensions, source->ne);
        ggml_set_name(output, raw_name);
        gguf_add_tensor(contexts.output_gguf, output);

        const size_t source_size = ggml_nbytes(source);
        const size_t destination_size = ggml_nbytes(output);
        input_bytes += source_size;
        output_bytes += destination_size;
        tensor_data[static_cast<size_t>(index)].resize(destination_size);

        if (quantize) {
            if (source->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) != 0) {
                std::fprintf(stderr, "error: tensor row is not Q8_0 block aligned: %s\n", raw_name);
                return 1;
            }
            const int64_t rows = ggml_nelements(source) / source->ne[0];
            const size_t written = ggml_quantize_chunk(
                GGML_TYPE_Q8_0, static_cast<const float *>(source->data),
                tensor_data[static_cast<size_t>(index)].data(), 0, rows, source->ne[0], nullptr);
            if (written != destination_size) {
                std::fprintf(stderr, "error: Q8_0 size mismatch for %s: expected %zu, wrote %zu\n",
                             raw_name, destination_size, written);
                return 1;
            }
            ++quantized_count;
        } else {
            if (destination_size != source_size) {
                std::fprintf(stderr, "error: F32 size mismatch for %s\n", raw_name);
                return 1;
            }
            std::memcpy(tensor_data[static_cast<size_t>(index)].data(), source->data, source_size);
        }
        gguf_set_tensor_data(contexts.output_gguf, raw_name,
                             tensor_data[static_cast<size_t>(index)].data());
        std::printf("%-42s %s\n", raw_name, quantize ? "Q8_0" : "F32");
    }

    if (quantized_count != kExpectedQuantizedTensors) {
        std::fprintf(stderr, "error: policy selected %lld tensors; expected %lld\n",
                     static_cast<long long>(quantized_count),
                     static_cast<long long>(kExpectedQuantizedTensors));
        return 1;
    }

    std::filesystem::path temporary_path = output_path;
    temporary_path += ".tmp";
    if (std::filesystem::exists(temporary_path)) {
        std::fprintf(stderr, "error: temporary output already exists: %s\n",
                     temporary_path.c_str());
        return 1;
    }
    TemporaryOutput temporary(temporary_path);
    if (!gguf_write_to_file(contexts.output_gguf, temporary.path.c_str(), false)) {
        std::fprintf(stderr, "error: failed to write output GGUF: %s\n", temporary.path.c_str());
        return 1;
    }

    std::error_code error;
    std::filesystem::rename(temporary.path, output_path, error);
    if (error) {
        std::fprintf(stderr, "error: failed to install output GGUF: %s\n", error.message().c_str());
        return 1;
    }
    temporary.release();

    if (!validate_with_runtime(output_path.c_str(), "quantized model")) {
        std::filesystem::remove(output_path, error);
        return 1;
    }

    std::printf("Quantized %lld tensors with upstream ggml Q8_0; kept %lld tensors F32.\n",
                static_cast<long long>(quantized_count),
                static_cast<long long>(tensor_count - quantized_count));
    std::printf("Tensor data: %.2f MiB -> %.2f MiB (%.2fx smaller)\n",
                static_cast<double>(input_bytes) / (1024.0 * 1024.0),
                static_cast<double>(output_bytes) / (1024.0 * 1024.0),
                static_cast<double>(input_bytes) / static_cast<double>(output_bytes));
    std::printf("Output: %s\n", output_path.c_str());
    return 0;
}

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "error: insufficient memory while quantizing model\n");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: quantization failed: %s\n", error.what());
    }
    return 1;
}
