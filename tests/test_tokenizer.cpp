/* test_tokenizer.cpp — Tests for TurnSense GPT-2 byte-level BPE tokenizer
 *
 * Validates against tests/fixtures/onnx_reference.json.
 * Copyright (c) 2026 turnsense authors. MIT License.
 */
#include "../src/tokenizer.h"
#include "../src/unicode.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

/* ── Minimal streaming JSON helpers ──────────────────────────── */

static void jws(const char *&p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
        ++p;
}

static std::string jstr(const char *&p) {
    assert(*p == '"');
    ++p;
    std::string s;
    while (*p && *p != '"') {
        if (*p == '\\') {
            ++p;
            switch (*p) {
            case '"':
                s += '"';
                break;
            case '\\':
                s += '\\';
                break;
            case '/':
                s += '/';
                break;
            case 'n':
                s += '\n';
                break;
            case 't':
                s += '\t';
                break;
            case 'r':
                s += '\r';
                break;
            case 'b':
                s += '\b';
                break;
            case 'f':
                s += '\f';
                break;
            case 'u': {
                ++p;
                uint32_t c = 0;
                for (int i = 0; i < 4 && *p; i++, p++) {
                    c <<= 4;
                    char ch = *p;
                    if (ch >= '0' && ch <= '9')
                        c |= ch - '0';
                    else if (ch >= 'a' && ch <= 'f')
                        c |= ch - 'a' + 10;
                    else if (ch >= 'A' && ch <= 'F')
                        c |= ch - 'A' + 10;
                }
                if (c >= 0xD800 && c <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                    p += 2;
                    uint32_t lo = 0;
                    for (int i = 0; i < 4 && *p; i++, p++) {
                        lo <<= 4;
                        char ch = *p;
                        if (ch >= '0' && ch <= '9')
                            lo |= ch - '0';
                        else if (ch >= 'a' && ch <= 'f')
                            lo |= ch - 'a' + 10;
                        else if (ch >= 'A' && ch <= 'F')
                            lo |= ch - 'A' + 10;
                    }
                    c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                }
                turnsense::unicode::utf8_encode(c, s);
                continue;
            }
            default:
                s += *p;
                break;
            }
            ++p;
        } else {
            s += *p++;
        }
    }
    if (*p == '"') {
        ++p;
    }
    return s;
}

static void jskip(const char *&p) {
    jws(p);
    if (*p == '"') {
        ++p;
        while (*p && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (*p)
                    ++p;
            } else
                ++p;
        }
        if (*p == '"')
            ++p;
    } else if (*p == '[') {
        ++p;
        jws(p);
        while (*p && *p != ']') {
            jskip(p);
            jws(p);
            if (*p == ',')
                ++p;
        }
        if (*p == ']')
            ++p;
    } else if (*p == '{') {
        ++p;
        jws(p);
        while (*p && *p != '}') {
            jws(p);
            jstr(p);
            jws(p);
            if (*p == ':')
                ++p;
            jskip(p);
            jws(p);
            if (*p == ',')
                ++p;
        }
        if (*p == '}')
            ++p;
    } else {
        while (*p && *p != ',' && *p != ']' && *p != '}')
            ++p;
    }
}

static int32_t jint(const char *&p) {
    jws(p);
    char *e;
    long v = strtol(p, &e, 10);
    p = e;
    return (int32_t)v;
}
static bool jbool(const char *&p) {
    jws(p);
    if (*p == 't') {
        p += 4;
        return true;
    }
    p += 5;
    return false;
}

/* ── Load tokenizer from models/tokenizer.json ───────────────── */

static bool load_tokenizer(const char *path, turnsense::Tokenizer &tok) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "Cannot open %s\n", path);
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    turnsense::TokenizerConfig cfg;
    std::vector<std::pair<int32_t, bool>> added;

    const char *p = content.c_str();
    jws(p);
    if (*p != '{')
        return false;
    ++p;
    while (*p && *p != '}') {
        jws(p);
        if (*p != '"')
            break;
        std::string key = jstr(p);
        jws(p);
        if (*p == ':')
            ++p;
        jws(p);

        if (key == "model") {
            if (*p != '{') {
                jskip(p);
                jws(p);
                if (*p == ',')
                    ++p;
                continue;
            }
            ++p;
            while (*p && *p != '}') {
                jws(p);
                if (*p != '"')
                    break;
                std::string mk = jstr(p);
                jws(p);
                if (*p == ':')
                    ++p;
                jws(p);
                if (mk == "vocab") {
                    if (*p != '{') {
                        jskip(p);
                        jws(p);
                        if (*p == ',')
                            ++p;
                        continue;
                    }
                    ++p;
                    // Count
                    const char *vs = p;
                    size_t n = 0;
                    while (*p && *p != '}') {
                        jws(p);
                        ++p;
                        while (*p && *p != '"') {
                            if (*p == '\\') {
                                ++p;
                                if (*p)
                                    ++p;
                            } else
                                ++p;
                        }
                        if (*p == '"')
                            ++p;
                        jws(p);
                        if (*p == ':')
                            ++p;
                        jws(p);
                        while (*p && *p != ',' && *p != '}')
                            ++p;
                        n++;
                        if (*p == ',')
                            ++p;
                    }
                    if (*p == '}')
                        ++p;
                    cfg.vocab.resize(n);
                    p = vs;
                    while (*p && *p != '}') {
                        jws(p);
                        std::string t = jstr(p);
                        jws(p);
                        if (*p == ':')
                            ++p;
                        int32_t id = jint(p);
                        jws(p);
                        if (*p == ',')
                            ++p;
                        if (id >= 0 && (size_t)id < n)
                            cfg.vocab[(size_t)id] = {std::move(t), false};
                    }
                    if (*p == '}')
                        ++p;
                } else if (mk == "merges") {
                    if (*p != '[') {
                        jskip(p);
                        jws(p);
                        if (*p == ',')
                            ++p;
                        continue;
                    }
                    ++p;
                    jws(p);
                    while (*p && *p != ']') {
                        jws(p);
                        if (*p == '[') {
                            ++p;
                            jws(p);
                            std::string l = jstr(p);
                            jws(p);
                            if (*p == ',')
                                ++p;
                            jws(p);
                            std::string r = jstr(p);
                            jws(p);
                            if (*p == ']')
                                ++p;
                            cfg.merges.push_back({std::move(l), std::move(r)});
                        } else {
                            jskip(p);
                        }
                        jws(p);
                        if (*p == ',')
                            ++p;
                    }
                    if (*p == ']')
                        ++p;
                } else
                    jskip(p);
                jws(p);
                if (*p == ',')
                    ++p;
            }
            if (*p == '}')
                ++p;
        } else if (key == "added_tokens") {
            if (*p != '[') {
                jskip(p);
                jws(p);
                if (*p == ',')
                    ++p;
                continue;
            }
            ++p;
            jws(p);
            while (*p && *p != ']') {
                jws(p);
                if (*p == '{') {
                    ++p;
                    int32_t aid = -1;
                    bool asp = false;
                    while (*p && *p != '}') {
                        jws(p);
                        std::string ak = jstr(p);
                        jws(p);
                        if (*p == ':')
                            ++p;
                        jws(p);
                        if (ak == "id")
                            aid = jint(p);
                        else if (ak == "special")
                            asp = jbool(p);
                        else
                            jskip(p);
                        jws(p);
                        if (*p == ',')
                            ++p;
                    }
                    if (*p == '}') {
                        ++p;
                    }
                    added.push_back({aid, asp});
                } else {
                    jskip(p);
                }
                jws(p);
                if (*p == ',')
                    ++p;
            }
            if (*p == ']')
                ++p;
        } else
            jskip(p);
        jws(p);
        if (*p == ',')
            ++p;
    }

    for (auto &[id, sp] : added)
        if (id >= 0 && (size_t)id < cfg.vocab.size())
            cfg.vocab[(size_t)id].special = sp;

    if (cfg.vocab.empty()) {
        fprintf(stderr, "No vocab\n");
        return false;
    }
    auto err = tok.load(std::move(cfg));
    if (err != turnsense::TokenizerError::Ok) {
        fprintf(stderr, "Load: %s\n", turnsense::tokenizer_error_str(err));
        return false;
    }
    return true;
}

/* ── Test runner ─────────────────────────────────────────────── */

static int g_pass = 0, g_fail = 0;

static void check_vec(const char *name, const std::vector<int32_t> &got,
                      const std::vector<int32_t> &exp) {
    if (got == exp) {
        g_pass++;
        return;
    }
    g_fail++;
    fprintf(stderr, "FAIL %s: got[%zu]=[", name, got.size());
    for (size_t i = 0; i < std::min(got.size(), (size_t)12); i++)
        fprintf(stderr, "%d%s", got[i], i + 1 < got.size() ? "," : "");
    if (got.size() > 12)
        fprintf(stderr, "...");
    fprintf(stderr, "] expected[%zu]=[", exp.size());
    for (size_t i = 0; i < std::min(exp.size(), (size_t)12); i++)
        fprintf(stderr, "%d%s", exp[i], i + 1 < exp.size() ? "," : "");
    if (exp.size() > 12)
        fprintf(stderr, "...");
    fprintf(stderr, "]\n");
}

/* ── Main ────────────────────────────────────────────────────── */

int main(int argc, char *argv[]) {
    std::string tok_path = "models/tokenizer.json";
    std::string fix_path = "tests/fixtures/onnx_reference.json";
    const char *encode_text = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--tokenizer") && i + 1 < argc)
            tok_path = argv[++i];
        else if (!strcmp(argv[i], "--fixture") && i + 1 < argc)
            fix_path = argv[++i];
        else if (!strcmp(argv[i], "--encode") && i + 1 < argc)
            encode_text = argv[++i];
    }
    // Try source-dir-relative
    {
        std::ifstream f(tok_path);
        if (!f.is_open()) {
#ifdef SOURCE_DIR
            tok_path = std::string(SOURCE_DIR) + "/models/tokenizer.json";
            fix_path = std::string(SOURCE_DIR) + "/tests/fixtures/onnx_reference.json";
#endif
        }
    }

    printf("Loading tokenizer: %s\n", tok_path.c_str());
    turnsense::Tokenizer tok;
    if (!load_tokenizer(tok_path.c_str(), tok)) {
        fprintf(stderr, "FATAL: load failed\n");
        return 1;
    }
    if (encode_text) {
        const std::vector<int32_t> ids = tok.encode(encode_text);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) {
                putchar(',');
            }
            printf("%d", ids[i]);
        }
        putchar('\n');
        return 0;
    }
    printf("Loaded: vocab=%zu\n\n", tok.vocab_size());

    /* ── Fixture tests ─────────────────────────────────────────── */
    {
        std::ifstream f(fix_path);
        if (!f.is_open()) {
            fprintf(stderr, "Cannot open fixture %s\n", fix_path.c_str());
            return 1;
        }
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const char *p = content.c_str();
        jws(p);
        if (*p != '{') {
            fprintf(stderr, "Bad fixture\n");
            return 1;
        }
        ++p;

        std::string prompt_prefix;
        int32_t max_len = 256, pad_id = 2;
        struct Sample {
            std::string name, text;
            std::vector<int32_t> ids;
        };
        std::vector<Sample> samples;

        while (*p && *p != '}') {
            jws(p);
            std::string key = jstr(p);
            jws(p);
            if (*p == ':')
                ++p;
            jws(p);
            if (key == "prompt_prefix") {
                prompt_prefix = jstr(p);
            } else if (key == "max_length") {
                max_len = jint(p);
            } else if (key == "pad_token_id") {
                pad_id = jint(p);
            } else if (key == "samples") {
                if (*p != '[') {
                    jskip(p);
                    jws(p);
                    if (*p == ',')
                        ++p;
                    continue;
                }
                ++p;
                jws(p);
                while (*p && *p != ']') {
                    jws(p);
                    if (*p == '{') {
                        ++p;
                        Sample s;
                        while (*p && *p != '}') {
                            jws(p);
                            std::string sk = jstr(p);
                            jws(p);
                            if (*p == ':')
                                ++p;
                            jws(p);
                            if (sk == "name")
                                s.name = jstr(p);
                            else if (sk == "text")
                                s.text = jstr(p);
                            else if (sk == "token_ids") {
                                if (*p == '[') {
                                    ++p;
                                    jws(p);
                                    while (*p && *p != ']') {
                                        s.ids.push_back(jint(p));
                                        jws(p);
                                        if (*p == ',')
                                            ++p;
                                    }
                                    if (*p == ']')
                                        ++p;
                                } else
                                    jskip(p);
                            } else
                                jskip(p);
                            jws(p);
                            if (*p == ',')
                                ++p;
                        }
                        if (*p == '}') {
                            ++p;
                        }
                        samples.push_back(std::move(s));
                    } else {
                        jskip(p);
                    }
                    jws(p);
                    if (*p == ',')
                        ++p;
                }
                if (*p == ']')
                    ++p;
            } else
                jskip(p);
            jws(p);
            if (*p == ',')
                ++p;
        }

        printf("Fixture: prefix=%s max=%d pad=%d samples=%zu\n\n", prompt_prefix.c_str(), max_len,
               pad_id, samples.size());

        // Verify prompt_prefix matches tokenizer constant
        if (prompt_prefix != turnsense::Tokenizer::USER_PROMPT_PREFIX) {
            fprintf(stderr, "FAIL: prefix mismatch: fixture='%s' code='%s'\n",
                    prompt_prefix.c_str(), turnsense::Tokenizer::USER_PROMPT_PREFIX);
            g_fail++;
        } else {
            g_pass++;
            printf("  prefix_match... OK\n");
        }

        // Test each sample: encode_user_turn(text) must produce token_ids
        for (auto &s : samples) {
            auto got = tok.encode_user_turn(s.text);
            printf("  %s...", s.name.c_str());
            check_vec(s.name.c_str(), got, s.ids);
            if (got == s.ids)
                printf(" OK\n");
            else
                printf(" FAILED\n");
        }

        // Verify padding
        if (!samples.empty()) {
            auto padded = tok.encode_padded(std::string(turnsense::Tokenizer::USER_PROMPT_PREFIX) +
                                            samples[0].text);
            printf("  padding...");
            if ((int32_t)padded.size() == max_len && padded.back() == pad_id &&
                std::vector<int32_t>(padded.begin(),
                                     padded.begin() + (int32_t)samples[0].ids.size()) ==
                    samples[0].ids) {
                g_pass++;
                printf(" OK\n");
            } else {
                g_fail++;
                printf(" FAILED (size=%zu)\n", padded.size());
            }
        }
    }

    /* ── Unit tests ────────────────────────────────────────────── */
    printf("\n  --- Unit tests ---\n");

    // Empty
    {
        auto ids = tok.encode("");
        printf("  empty...");
        if (ids.empty()) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    // Digits split individually
    {
        auto ids = tok.encode("123");
        printf("  digits_individual...");
        // '1'=id33, '2'=id34, '3'=id35
        std::vector<int32_t> exp = {33, 34, 35};
        check_vec("digits", ids, exp);
        if (ids == exp)
            printf(" OK\n");
        else
            printf(" FAILED\n");
    }

    // Roundtrip decode
    {
        std::string input = "Hello, world!";
        auto ids = tok.encode(input);
        auto dec = tok.decode(ids);
        printf("  roundtrip...");
        if (dec == input) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED: '%s'\n", dec.c_str());
        }
    }

    // Unicode roundtrip
    {
        std::string input = "café 世界";
        auto ids = tok.encode(input);
        auto dec = tok.decode(ids);
        printf("  unicode_roundtrip...");
        if (dec == input) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    // Malformed UTF-8 doesn't crash
    {
        std::string bad = "ab";
        bad += (char)0x80;
        bad += "cd";
        auto ids = tok.encode(bad);
        printf("  malformed_utf8...");
        if (!ids.empty()) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    // Null byte
    {
        std::string nb = "ab";
        nb += '\0';
        nb += "cd";
        auto ids = tok.encode(std::string_view(nb.data(), nb.size()));
        auto dec = tok.decode(ids);
        printf("  null_byte...");
        if (dec == nb) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    // Special tokens detected in text
    {
        auto ids = tok.encode("<|im_start|>test");
        printf("  special_token_detect...");
        if (!ids.empty() && ids[0] == 1) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED first=%d\n", ids.empty() ? -1 : ids[0]);
        }
    }

    // Max input bounded
    {
        std::string huge(2 * 1024 * 1024, 'x');
        auto ids = tok.encode(huge);
        printf("  max_bounded...");
        if (!ids.empty()) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    // Truncation
    {
        std::string longtext;
        for (int i = 0; i < 500; i++)
            longtext += "word ";
        auto ids = tok.encode_padded(longtext);
        printf("  truncation...");
        if ((int32_t)ids.size() == tok.max_length()) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    // UTF-8 decode unit test
    {
        using namespace turnsense::unicode;
        uint32_t cp;
        printf("  utf8_basic...");
        bool ok = true;
        ok &= (utf8_decode("A", 1, cp) == 1 && cp == 'A');
        ok &= (utf8_decode("\xc3\xa9", 2, cp) == 2 && cp == 0xE9);
        ok &= (utf8_decode("\xe4\xb8\x96", 3, cp) == 3 && cp == 0x4E16);
        ok &= (utf8_decode("\xf0\x9f\x8c\x8d", 4, cp) == 4 && cp == 0x1F30D);
        ok &= (utf8_decode("\x80", 1, cp) == 1 && cp == 0xFFFD);
        if (ok) {
            g_pass++;
            printf(" OK\n");
        } else {
            g_fail++;
            printf(" FAILED\n");
        }
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
