/* tokenizer.cpp — SmolLM2 GPT-2 byte-level BPE tokenizer
 * Copyright (c) 2026 turnsense authors. MIT License.
 */
#include "tokenizer.h"
#include "unicode.h"
#include <algorithm>
#include <climits>
#include <cstring>

namespace turnsense {

const char *tokenizer_error_str(TokenizerError err) {
    switch (err) {
    case TokenizerError::Ok:
        return "ok";
    case TokenizerError::EmptyVocab:
        return "vocabulary is empty";
    case TokenizerError::InvalidMerge:
        return "invalid merge entry";
    case TokenizerError::DuplicateMerge:
        return "duplicate merge entry";
    case TokenizerError::VocabTooLarge:
        return "vocabulary exceeds limit";
    case TokenizerError::MergesTooLarge:
        return "merges exceed limit";
    case TokenizerError::InvalidInput:
        return "input exceeds limit";
    }
    return "unknown error";
}

/* ── GPT-2 byte ↔ unicode table ─────────────────────────────── */

static constexpr uint16_t B2U[256] = {
    0x0100, 0x0101, 0x0102, 0x0103, 0x0104, 0x0105, 0x0106, 0x0107, 0x0108, 0x0109, 0x010A, 0x010B,
    0x010C, 0x010D, 0x010E, 0x010F, 0x0110, 0x0111, 0x0112, 0x0113, 0x0114, 0x0115, 0x0116, 0x0117,
    0x0118, 0x0119, 0x011A, 0x011B, 0x011C, 0x011D, 0x011E, 0x011F,
    0x0120, // 0x20 space → Ġ
    0x0021, 0x0022, 0x0023, 0x0024, 0x0025, 0x0026, 0x0027, 0x0028, 0x0029, 0x002A, 0x002B, 0x002C,
    0x002D, 0x002E, 0x002F, 0x0030, 0x0031, 0x0032, 0x0033, 0x0034, 0x0035, 0x0036, 0x0037, 0x0038,
    0x0039, 0x003A, 0x003B, 0x003C, 0x003D, 0x003E, 0x003F, 0x0040, 0x0041, 0x0042, 0x0043, 0x0044,
    0x0045, 0x0046, 0x0047, 0x0048, 0x0049, 0x004A, 0x004B, 0x004C, 0x004D, 0x004E, 0x004F, 0x0050,
    0x0051, 0x0052, 0x0053, 0x0054, 0x0055, 0x0056, 0x0057, 0x0058, 0x0059, 0x005A, 0x005B, 0x005C,
    0x005D, 0x005E, 0x005F, 0x0060, 0x0061, 0x0062, 0x0063, 0x0064, 0x0065, 0x0066, 0x0067, 0x0068,
    0x0069, 0x006A, 0x006B, 0x006C, 0x006D, 0x006E, 0x006F, 0x0070, 0x0071, 0x0072, 0x0073, 0x0074,
    0x0075, 0x0076, 0x0077, 0x0078, 0x0079, 0x007A, 0x007B, 0x007C, 0x007D, 0x007E,
    0x0121, // 0x7F
    0x0122, 0x0123, 0x0124, 0x0125, 0x0126, 0x0127, 0x0128, 0x0129, 0x012A, 0x012B, 0x012C, 0x012D,
    0x012E, 0x012F, 0x0130, 0x0131, 0x0132, 0x0133, 0x0134, 0x0135, 0x0136, 0x0137, 0x0138, 0x0139,
    0x013A, 0x013B, 0x013C, 0x013D, 0x013E, 0x013F, 0x0140, 0x0141,
    0x0142, // 0xA0
    0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA, 0x00AB, 0x00AC,
    0x0143, // 0xAD
    0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5, 0x00B6, 0x00B7, 0x00B8, 0x00B9,
    0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF, 0x00C0, 0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5,
    0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB, 0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x00D0, 0x00D1,
    0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6, 0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD,
    0x00DE, 0x00DF, 0x00E0, 0x00E1, 0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9,
    0x00EA, 0x00EB, 0x00EC, 0x00ED, 0x00EE, 0x00EF, 0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5,
    0x00F6, 0x00F7, 0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
};

char32_t Tokenizer::byte_to_unicode(uint8_t b) {
    return (char32_t)B2U[b];
}

uint8_t Tokenizer::unicode_to_byte(char32_t c) {
    if (c >= 0x21 && c <= 0x7E)
        return (uint8_t)c;
    if (c >= 0xA1 && c <= 0xAC)
        return (uint8_t)c;
    if (c >= 0xAE && c <= 0xFF)
        return (uint8_t)c;
    if (c >= 0x0100 && c <= 0x0143) {
        uint32_t off = c - 0x0100;
        if (off <= 32)
            return (uint8_t)off;
        if (off == 33)
            return 127;
        if (off <= 66)
            return (uint8_t)(128 + (off - 34));
        if (off == 67)
            return 173;
    }
    return 0;
}

std::string Tokenizer::bytes_to_bl(std::string_view raw) const {
    std::string r;
    r.reserve(raw.size() * 2);
    for (size_t i = 0; i < raw.size(); ++i)
        unicode::utf8_encode((uint32_t)byte_to_unicode((uint8_t)raw[i]), r);
    return r;
}

/* ── Load ────────────────────────────────────────────────────── */

TokenizerError Tokenizer::load(TokenizerConfig config) {
    if (config.vocab.empty())
        return TokenizerError::EmptyVocab;
    if (config.vocab.size() > TokenizerConfig::MAX_VOCAB_SIZE)
        return TokenizerError::VocabTooLarge;
    if (config.merges.size() > TokenizerConfig::MAX_MERGES)
        return TokenizerError::MergesTooLarge;

    vocab_ = std::move(config.vocab);
    pad_id_ = config.pad_id;
    max_length_ = config.max_length;

    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size());
    for (size_t i = 0; i < vocab_.size(); ++i)
        token_to_id_[vocab_[i].token] = (int32_t)i;

    is_special_.assign(vocab_.size(), false);
    for (size_t i = 0; i < vocab_.size(); ++i)
        is_special_[i] = vocab_[i].special;

    merge_rank_.clear();
    merge_rank_.reserve(config.merges.size());
    for (size_t i = 0; i < config.merges.size(); ++i) {
        auto &m = config.merges[i];
        if (m.left.empty() || m.right.empty())
            return TokenizerError::InvalidMerge;
        std::string key = m.left + '\x1f' + m.right;
        auto [it, ok] = merge_rank_.emplace(std::move(key), (int32_t)i);
        if (!ok)
            return TokenizerError::DuplicateMerge;
    }

    special_strs_.clear();
    for (size_t i = 0; i < vocab_.size(); ++i)
        if (is_special_[i] && !vocab_[i].token.empty())
            special_strs_.push_back(vocab_[i].token);
    std::sort(special_strs_.begin(), special_strs_.end(),
              [](const std::string &a, const std::string &b) { return a.size() > b.size(); });

    loaded_ = true;
    return TokenizerError::Ok;
}

/* ── Token lookup ────────────────────────────────────────────── */

int32_t Tokenizer::token_to_id(std::string_view tok) const {
    auto it = token_to_id_.find(std::string(tok));
    return it != token_to_id_.end() ? it->second : -1;
}

/* ── BPE ─────────────────────────────────────────────────────── */

void Tokenizer::bpe_word(std::string_view word, std::vector<int32_t> &out) const {
    if (word.empty())
        return;
    std::vector<std::string> syms;
    {
        size_t p = 0;
        while (p < word.size()) {
            uint32_t cp;
            int n = unicode::utf8_decode(word.data() + p, word.size() - p, cp);
            if (n <= 0) {
                n = 1;
            }
            syms.emplace_back(word.data() + p, (size_t)n);
            p += (size_t)n;
        }
    }

    // Bound word length for pathological inputs
    if (syms.size() > 1024) {
        for (size_t i = 0; i < syms.size(); i += 1024) {
            std::string chunk;
            for (size_t j = i; j < std::min(i + 1024, syms.size()); ++j)
                chunk += syms[j];
            bpe_word(chunk, out);
        }
        return;
    }

    if (syms.size() <= 1) {
        int32_t id = token_to_id(word);
        out.push_back(id >= 0 ? id : 0);
        return;
    }

    while (syms.size() > 1) {
        int32_t best = INT32_MAX;
        std::string bl, br;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string key = syms[i] + '\x1f' + syms[i + 1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && it->second < best) {
                best = it->second;
                bl = syms[i];
                br = syms[i + 1];
            }
        }
        if (best == INT32_MAX)
            break;
        std::vector<std::string> ns;
        ns.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == bl && syms[i + 1] == br) {
                ns.push_back(syms[i] + syms[i + 1]);
                i += 2;
            } else {
                ns.push_back(std::move(syms[i]));
                i++;
            }
        }
        syms = std::move(ns);
    }

    for (auto &s : syms) {
        int32_t id = token_to_id(s);
        if (id >= 0) {
            out.push_back(id);
        } else {
            for (uint8_t b : s) {
                std::string t;
                unicode::utf8_encode((uint32_t)byte_to_unicode(b), t);
                id = token_to_id(t);
                if (id >= 0)
                    out.push_back(id);
            }
        }
    }
}

/* ── Encode ──────────────────────────────────────────────────── */

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> ids;
    if (!loaded_ || text.empty())
        return ids;
    if (text.size() > TokenizerConfig::MAX_INPUT_BYTES)
        text = text.substr(0, TokenizerConfig::MAX_INPUT_BYTES);

    ids.reserve(text.size() / 2);

    // Split on special token boundaries first
    struct Seg {
        std::string_view t;
        int32_t sid;
    };
    std::vector<Seg> segs;
    size_t sp = 0;
    while (sp < text.size()) {
        int32_t mid = -1;
        size_t mlen = 0;
        for (auto &st : special_strs_) {
            if (sp + st.size() <= text.size() && text.substr(sp, st.size()) == st) {
                mid = token_to_id(st);
                mlen = st.size();
                break;
            }
        }
        if (mid >= 0) {
            segs.push_back({text.substr(sp, mlen), mid});
            sp += mlen;
        } else {
            size_t ss = sp;
            sp++;
            while (sp < text.size()) {
                bool f = false;
                for (auto &st : special_strs_)
                    if (sp + st.size() <= text.size() && text.substr(sp, st.size()) == st) {
                        f = true;
                        break;
                    }
                if (f) {
                    break;
                }
                sp++;
            }
            segs.push_back({text.substr(ss, sp - ss), -1});
        }
    }

    for (auto &seg : segs) {
        if (seg.sid >= 0) {
            ids.push_back(seg.sid);
            continue;
        }
        // The tokenizer.json pre-tokenizer is a Sequence: Digits first,
        // ByteLevel second. Preserve those split boundaries; applying Digits
        // after the GPT-2 regex changes how adjacent whitespace is grouped.
        auto encode_bytelevel_segment = [&](std::string_view part) {
            const auto spans = unicode::gpt2_regex_split(part);
            for (const auto &span : spans) {
                const std::string_view chunk = part.substr(span.start, span.end - span.start);
                const std::string bl = bytes_to_bl(chunk);
                bpe_word(bl, ids);
            }
        };
        size_t run_start = 0;
        size_t pos = 0;
        while (pos < seg.t.size()) {
            uint32_t cp;
            int length = unicode::utf8_decode(seg.t.data() + pos, seg.t.size() - pos, cp);
            if (length <= 0) {
                length = 1;
            }
            if (unicode::is_number(cp)) {
                if (run_start < pos) {
                    encode_bytelevel_segment(seg.t.substr(run_start, pos - run_start));
                }
                encode_bytelevel_segment(seg.t.substr(pos, (size_t)length));
                pos += (size_t)length;
                run_start = pos;
            } else {
                pos += (size_t)length;
            }
        }
        if (run_start < seg.t.size()) {
            encode_bytelevel_segment(seg.t.substr(run_start));
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode_padded(std::string_view text) const {
    auto ids = encode(text);
    if ((int32_t)ids.size() > max_length_)
        ids.resize((size_t)max_length_);
    while ((int32_t)ids.size() < max_length_)
        ids.push_back(pad_id_);
    return ids;
}

std::vector<int32_t> Tokenizer::encode_user_turn(std::string_view text) const {
    // Prepend the literal prefix "<|user|> " then encode the combined string.
    std::string combined = std::string(USER_PROMPT_PREFIX) + std::string(text);
    return encode(combined);
}

/* ── Decode ──────────────────────────────────────────────────── */

std::string Tokenizer::decode(const int32_t *ids, size_t count) const {
    if (!loaded_)
        return {};
    std::string bl;
    bl.reserve(count * 4);
    for (size_t i = 0; i < count; ++i) {
        int32_t id = ids[i];
        if (id < 0 || (size_t)id >= vocab_.size())
            continue;
        if (is_special_[(size_t)id])
            continue;
        bl += vocab_[(size_t)id].token;
    }
    std::string result;
    result.reserve(bl.size());
    size_t p = 0;
    while (p < bl.size()) {
        uint32_t cp;
        int n = unicode::utf8_decode(bl.data() + p, bl.size() - p, cp);
        if (n <= 0) {
            ++p;
            continue;
        }
        result.push_back((char)unicode_to_byte((char32_t)cp));
        p += (size_t)n;
    }
    return result;
}

} // namespace turnsense
