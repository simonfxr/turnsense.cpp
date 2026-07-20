/* unicode.h — UTF-8 decoding and GPT-2 regex splitting for byte-level BPE
 *
 * Copyright (c) 2026 turnsense authors. MIT License.
 *
 * Thread-safe: all functions are pure/reentrant (no global mutable state).
 */

#ifndef TURNSENSE_UNICODE_H
#define TURNSENSE_UNICODE_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace turnsense {
namespace unicode {

static constexpr uint32_t REPLACEMENT_CHAR = 0xFFFD;

/* Decode one UTF-8 codepoint. Returns bytes consumed (1–4).
 * On invalid input, writes REPLACEMENT_CHAR and returns 1. */
int utf8_decode(const char *data, size_t len, uint32_t &codepoint);

/* Decode full string into codepoints. */
std::vector<uint32_t> utf8_to_codepoints(std::string_view text);

/* Encode a single codepoint to UTF-8, appending to out. */
void utf8_encode(uint32_t codepoint, std::string &out);

/* Unicode classification */
bool is_letter(uint32_t cp);
bool is_number(uint32_t cp);
bool is_whitespace(uint32_t cp);

/* Byte-offset span into original text. */
struct Span {
    size_t start;
    size_t end;
};

/* GPT-2 regex pre-tokenization split. */
std::vector<Span> gpt2_regex_split(std::string_view text);

/* Further split spans so each ASCII digit is its own span. */
std::vector<Span> split_digits_individual(std::string_view text, const std::vector<Span> &spans);

} // namespace unicode
} // namespace turnsense

#endif // TURNSENSE_UNICODE_H
