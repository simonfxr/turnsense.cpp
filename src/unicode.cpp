/* unicode.cpp — UTF-8 and GPT-2 regex splitting
 * Copyright (c) 2026 turnsense authors. MIT License.
 */
#include "unicode.h"
#include <cassert>

namespace turnsense {
namespace unicode {

int utf8_decode(const char *data, size_t len, uint32_t &codepoint) {
    if (len == 0) {
        codepoint = REPLACEMENT_CHAR;
        return 0;
    }
    uint8_t b0 = static_cast<uint8_t>(data[0]);
    if (b0 < 0x80) {
        codepoint = b0;
        return 1;
    }
    if (b0 < 0xC2) {
        codepoint = REPLACEMENT_CHAR;
        return 1;
    }
    if (b0 < 0xE0) {
        if (len < 2 || (static_cast<uint8_t>(data[1]) & 0xC0) != 0x80) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        codepoint = (uint32_t(b0 & 0x1F) << 6) | uint32_t(static_cast<uint8_t>(data[1]) & 0x3F);
        return 2;
    }
    if (b0 < 0xF0) {
        if (len < 3) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        uint8_t b1 = static_cast<uint8_t>(data[1]), b2 = static_cast<uint8_t>(data[2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        codepoint = (uint32_t(b0 & 0x0F) << 12) | (uint32_t(b1 & 0x3F) << 6) | uint32_t(b2 & 0x3F);
        if (codepoint < 0x0800 || (codepoint >= 0xD800 && codepoint <= 0xDFFF)) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        return 3;
    }
    if (b0 < 0xF5) {
        if (len < 4) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        uint8_t b1 = static_cast<uint8_t>(data[1]), b2 = static_cast<uint8_t>(data[2]),
                b3 = static_cast<uint8_t>(data[3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        codepoint = (uint32_t(b0 & 0x07) << 18) | (uint32_t(b1 & 0x3F) << 12) |
                    (uint32_t(b2 & 0x3F) << 6) | uint32_t(b3 & 0x3F);
        if (codepoint < 0x10000 || codepoint > 0x10FFFF) {
            codepoint = REPLACEMENT_CHAR;
            return 1;
        }
        return 4;
    }
    codepoint = REPLACEMENT_CHAR;
    return 1;
}

std::vector<uint32_t> utf8_to_codepoints(std::string_view text) {
    std::vector<uint32_t> r;
    r.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        uint32_t cp;
        int n = utf8_decode(text.data() + i, text.size() - i, cp);
        if (n == 0) {
            break;
        }
        r.push_back(cp);
        i += (size_t)n;
    }
    return r;
}

void utf8_encode(uint32_t cp, std::string &out) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

/* ── Unicode classification ──────────────────────────────────── */

bool is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'))
        return true;
    if (cp >= 0x00C0 && cp <= 0x00D6)
        return true;
    if (cp >= 0x00D8 && cp <= 0x00F6)
        return true;
    if (cp >= 0x00F8 && cp <= 0x024F)
        return true;
    if (cp >= 0x0250 && cp <= 0x02AF)
        return true;
    if (cp >= 0x0370 && cp <= 0x03FF)
        return true;
    if (cp >= 0x0400 && cp <= 0x052F)
        return true;
    if (cp >= 0x0531 && cp <= 0x058F)
        return true;
    if (cp >= 0x0590 && cp <= 0x05FF)
        return true;
    if (cp >= 0x0600 && cp <= 0x06FF)
        return true;
    if (cp >= 0x0700 && cp <= 0x077F)
        return true;
    if (cp >= 0x08A0 && cp <= 0x08FF)
        return true;
    if (cp >= 0x0900 && cp <= 0x0DFF)
        return true;
    if (cp >= 0x0E00 && cp <= 0x0EFF)
        return true;
    if (cp >= 0x0F00 && cp <= 0x11FF)
        return true;
    if (cp >= 0x1200 && cp <= 0x1CFF)
        return true;
    if (cp >= 0x1E00 && cp <= 0x1FFF)
        return true;
    if (cp >= 0x2100 && cp <= 0x214F)
        return true;
    if (cp >= 0x2E80 && cp <= 0x2FFF)
        return true;
    if (cp >= 0x3000 && cp <= 0x303F)
        return true;
    if (cp >= 0x3040 && cp <= 0x31FF)
        return true;
    if (cp >= 0x3400 && cp <= 0x9FFF)
        return true;
    if (cp >= 0xA000 && cp <= 0xA4CF)
        return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF)
        return true;
    if (cp >= 0xF900 && cp <= 0xFAFF)
        return true;
    if (cp >= 0xFB50 && cp <= 0xFDFF)
        return true;
    if (cp >= 0xFE70 && cp <= 0xFEFF)
        return true;
    if (cp >= 0xFF21 && cp <= 0xFF3A)
        return true;
    if (cp >= 0xFF41 && cp <= 0xFF5A)
        return true;
    if (cp >= 0xFF66 && cp <= 0xFFDC)
        return true;
    if (cp >= 0x10000 && cp <= 0x100FF)
        return true;
    if (cp >= 0x10300 && cp <= 0x1044F)
        return true;
    if (cp >= 0x1D400 && cp <= 0x1D7FF)
        return true;
    if (cp >= 0x20000 && cp <= 0x3134F)
        return true;
    return false;
}

bool is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9')
        return true;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9)
        return true;
    if (cp >= 0xBC && cp <= 0xBE)
        return true;
    if (cp >= 0x0660 && cp <= 0x0669)
        return true;
    if (cp >= 0x06F0 && cp <= 0x06F9)
        return true;
    if (cp >= 0x0966 && cp <= 0x096F)
        return true;
    if (cp >= 0x09E6 && cp <= 0x09EF)
        return true;
    if (cp >= 0x0A66 && cp <= 0x0A6F)
        return true;
    if (cp >= 0x0AE6 && cp <= 0x0AEF)
        return true;
    if (cp >= 0x0B66 && cp <= 0x0BEF)
        return true;
    if (cp >= 0x0C66 && cp <= 0x0CEF)
        return true;
    if (cp >= 0x0D66 && cp <= 0x0D6F)
        return true;
    if (cp >= 0x0E50 && cp <= 0x0E59)
        return true;
    if (cp >= 0x0ED0 && cp <= 0x0ED9)
        return true;
    if (cp >= 0x0F20 && cp <= 0x0F29)
        return true;
    if (cp >= 0xFF10 && cp <= 0xFF19)
        return true;
    if (cp >= 0x1D7CE && cp <= 0x1D7FF)
        return true;
    return false;
}

bool is_whitespace(uint32_t cp) {
    switch (cp) {
    case 9:
    case 10:
    case 11:
    case 12:
    case 13:
    case 0x20:
    case 0x85:
    case 0xA0:
    case 0x1680:
    case 0x2000:
    case 0x2001:
    case 0x2002:
    case 0x2003:
    case 0x2004:
    case 0x2005:
    case 0x2006:
    case 0x2007:
    case 0x2008:
    case 0x2009:
    case 0x200A:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
        return true;
    default:
        return false;
    }
}

/* ── GPT-2 regex helpers ─────────────────────────────────────── */

static uint32_t cp_at(std::string_view t, size_t p) {
    uint32_t c;
    utf8_decode(t.data() + p, t.size() - p, c);
    return c;
}
static size_t cp_len(std::string_view t, size_t p) {
    uint32_t c;
    int n = utf8_decode(t.data() + p, t.size() - p, c);
    return n > 0 ? (size_t)n : 1;
}

static size_t match_contraction(std::string_view t, size_t p) {
    size_t rem = t.size() - p;
    if (rem < 2)
        return 0;
    char c0 = t[p];
    if (c0 == '\'') {
        char c1 = t[p + 1] | 0x20;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
            return 2;
        if (rem >= 3) {
            char c2 = t[p + 2] | 0x20;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                return 3;
        }
    }
    if (c0 == '\xe2' && rem >= 4 && (uint8_t)t[p + 1] == 0x80 && (uint8_t)t[p + 2] == 0x99) {
        char c3 = t[p + 3] | 0x20;
        if (c3 == 's' || c3 == 't' || c3 == 'm' || c3 == 'd')
            return 4;
        if (rem >= 5) {
            char c4 = t[p + 4] | 0x20;
            if ((c3 == 'r' && c4 == 'e') || (c3 == 'v' && c4 == 'e') || (c3 == 'l' && c4 == 'l'))
                return 5;
        }
    }
    return 0;
}

std::vector<Span> gpt2_regex_split(std::string_view text) {
    std::vector<Span> spans;
    if (text.empty())
        return spans;
    spans.reserve(text.size() / 3);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t clen = match_contraction(text, pos);
        if (clen) {
            spans.push_back({pos, pos + clen});
            pos += clen;
            continue;
        }

        uint32_t cp = cp_at(text, pos);
        size_t cpb = cp_len(text, pos);

        // ?\p{L}+ or space + something
        if (cp == ' ' || is_letter(cp)) {
            size_t start = pos;
            if (cp == ' ') {
                pos += 1;
                if (pos < text.size()) {
                    cp = cp_at(text, pos);
                    cpb = cp_len(text, pos);
                }
            }
            if (pos < text.size() && is_letter(cp)) {
                pos += cpb;
                while (pos < text.size()) {
                    cp = cp_at(text, pos);
                    if (!is_letter(cp))
                        break;
                    pos += cp_len(text, pos);
                }
                spans.push_back({start, pos});
                continue;
            }
            if (pos < text.size() && is_number(cp)) {
                pos += cpb;
                while (pos < text.size()) {
                    cp = cp_at(text, pos);
                    if (!is_number(cp))
                        break;
                    pos += cp_len(text, pos);
                }
                spans.push_back({start, pos});
                continue;
            }
            if (pos < text.size() && !is_whitespace(cp) && !is_letter(cp) && !is_number(cp)) {
                pos += cpb;
                while (pos < text.size()) {
                    cp = cp_at(text, pos);
                    if (is_whitespace(cp) || is_letter(cp) || is_number(cp)) {
                        break;
                    }
                    pos += cp_len(text, pos);
                }
                spans.push_back({start, pos});
                continue;
            }
            if (start != pos) {
                // Reset both the byte position and the cached code point before
                // falling through. The following character can be multi-byte
                // whitespace (for example U+00A0).
                pos = start;
                cp = cp_at(text, pos);
                cpb = cp_len(text, pos);
            }
        }

        if (is_number(cp)) {
            size_t start = pos;
            pos += cpb;
            while (pos < text.size()) {
                cp = cp_at(text, pos);
                if (!is_number(cp))
                    break;
                pos += cp_len(text, pos);
            }
            spans.push_back({start, pos});
            continue;
        }

        if (!is_whitespace(cp) && !is_letter(cp) && !is_number(cp)) {
            size_t start = pos;
            pos += cpb;
            while (pos < text.size()) {
                cp = cp_at(text, pos);
                if (is_whitespace(cp) || is_letter(cp) || is_number(cp))
                    break;
                if (match_contraction(text, pos))
                    break;
                pos += cp_len(text, pos);
            }
            spans.push_back({start, pos});
            continue;
        }

        // Whitespace: \s+(?!\S) | \s+
        if (is_whitespace(cp)) {
            size_t start = pos;
            pos += cpb;
            while (pos < text.size()) {
                cp = cp_at(text, pos);
                if (!is_whitespace(cp))
                    break;
                pos += cp_len(text, pos);
            }
            // If followed by non-ws and >1 ws char, back up one to let next span absorb it
            if (pos < text.size() && (pos - start) > 1) {
                size_t prev = start, last = start;
                while (prev < pos) {
                    last = prev;
                    prev += cp_len(text, prev);
                }
                if (last > start)
                    pos = last;
            }
            spans.push_back({start, pos});
            continue;
        }

        pos += cpb; // fallback
    }
    return spans;
}

std::vector<Span> split_digits_individual(std::string_view text, const std::vector<Span> &spans) {
    std::vector<Span> result;
    result.reserve(spans.size());
    for (auto &span : spans) {
        bool has_digit = false;
        for (size_t p = span.start; p < span.end;) {
            uint32_t c = cp_at(text, p);
            if (c >= '0' && c <= '9') {
                has_digit = true;
                break;
            }
            p += cp_len(text, p);
        }
        if (!has_digit) {
            result.push_back(span);
            continue;
        }
        size_t pos = span.start, run_start = pos;
        bool in_run = false;
        while (pos < span.end) {
            uint32_t c = cp_at(text, pos);
            size_t cl = cp_len(text, pos);
            if (c >= '0' && c <= '9') {
                if (in_run && run_start < pos) {
                    result.push_back({run_start, pos});
                    in_run = false;
                }
                result.push_back({pos, pos + cl});
                pos += cl;
                run_start = pos;
            } else {
                if (!in_run) {
                    run_start = pos;
                    in_run = true;
                }
                pos += cl;
            }
        }
        if (in_run && run_start < span.end)
            result.push_back({run_start, span.end});
    }
    return result;
}

} // namespace unicode
} // namespace turnsense
