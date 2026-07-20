/* tokenizer.h — SmolLM2 GPT-2 byte-level BPE tokenizer for TurnSense
 *
 * Copyright (c) 2026 turnsense authors. MIT License.
 *
 * Thread-safe after construction: encode/decode are const and reentrant.
 *
 * Matches models/tokenizer.json:
 *   Pre-tokenizer: Digits(individual_digits=true) → ByteLevel(add_prefix_space=false,
 * use_regex=true) Model: BPE with ordered merges No normalizer, no post-processor Padding: right,
 * pad_id=2, max_length=256 User prompt prefix: "<|user|> " (literal text, not a special token)
 */

#ifndef TURNSENSE_TOKENIZER_H
#define TURNSENSE_TOKENIZER_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>

namespace turnsense {

enum class TokenizerError {
    Ok = 0,
    EmptyVocab,
    InvalidMerge,
    DuplicateMerge,
    VocabTooLarge,
    MergesTooLarge,
    InvalidInput,
};

const char *tokenizer_error_str(TokenizerError err);

struct VocabEntry {
    std::string token; // byte-level unicode representation
    bool special;
};

struct MergePair {
    std::string left;
    std::string right;
};

struct TokenizerConfig {
    std::vector<VocabEntry> vocab;
    std::vector<MergePair> merges;

    int32_t pad_id = 2;
    int32_t bos_id = 0;
    int32_t eos_id = 0;
    int32_t max_length = 256;

    static constexpr size_t MAX_VOCAB_SIZE = 200000;
    static constexpr size_t MAX_MERGES = 200000;
    static constexpr size_t MAX_INPUT_BYTES = 1 << 20;
};

class Tokenizer {
  public:
    Tokenizer() = default;

    /* Load vocabulary and merges. Thread-safe after return. */
    TokenizerError load(TokenizerConfig config);

    bool is_loaded() const {
        return loaded_;
    }

    /* Encode text to token IDs (no padding, no prefix). */
    std::vector<int32_t> encode(std::string_view text) const;

    /* Encode with right-padding to max_length. */
    std::vector<int32_t> encode_padded(std::string_view text) const;

    /* Encode with user prompt prefix prepended: "<|user|> " + text */
    std::vector<int32_t> encode_user_turn(std::string_view text) const;

    /* Decode token IDs back to text. Skips special tokens. */
    std::string decode(const int32_t *ids, size_t count) const;
    std::string decode(const std::vector<int32_t> &ids) const {
        return decode(ids.data(), ids.size());
    }

    size_t vocab_size() const {
        return vocab_.size();
    }
    int32_t pad_id() const {
        return pad_id_;
    }
    int32_t max_length() const {
        return max_length_;
    }

    /* The literal user prompt prefix string. */
    static constexpr const char *USER_PROMPT_PREFIX = "<|user|> ";

  private:
    static char32_t byte_to_unicode(uint8_t b);
    static uint8_t unicode_to_byte(char32_t c);
    std::string bytes_to_bl(std::string_view raw) const;
    void bpe_word(std::string_view word, std::vector<int32_t> &out) const;
    int32_t token_to_id(std::string_view tok) const;

    bool loaded_ = false;
    std::vector<VocabEntry> vocab_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<bool> is_special_;
    std::vector<std::string> special_strs_; // sorted longest-first
    int32_t pad_id_ = 2;
    int32_t max_length_ = 256;
};

} // namespace turnsense

#endif // TURNSENSE_TOKENIZER_H
