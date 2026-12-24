// src/program/grammar/schema_convert_charset.cpp - code-point sets for pattern character classes and their
// JSON-escape-aware GBNF rendering: a pattern atom matches the JSON encoding of one decoded character, so a
// pattern string rule can never cross the closing quote or admit a raw control byte (invalid JSON).
#include "schema_convert_internal.hpp"

namespace basalt::program::grammar {
namespace schema_convert_detail {

namespace {

// One code point as GBNF character-class text.
std::string class_cp(uint32_t cp) {
    if (cp >= 0xD800u && cp <= 0xDFFFu) {
        // A GBNF \u escape represents surrogate endpoints without emitting invalid raw UTF-8.
        static const char* hexd = "0123456789abcdef";
        std::string out = "\\u";
        out += hexd[(cp >> 12) & 0xF];
        out += hexd[(cp >> 8) & 0xF];
        out += hexd[(cp >> 4) & 0xF];
        out += hexd[cp & 0xF];
        return out;
    }
    switch (cp) {
        case '"': return "\\\"";
        case '\\': return "\\\\";
        case '[': return "\\[";
        case ']': return "\\]";
        case '-': return "\\-";
        case '^': return "\\x5e";
        default: return gbnf_escape_ctl(cpt_to_utf8(cp));
    }
}

std::string class_text(const std::vector<std::pair<uint32_t, uint32_t>>& ranges, bool negated) {
    std::string out = negated ? "[^" : "[";
    for (const auto& r : ranges) {
        out += class_cp(r.first);
        if (r.second != r.first) {
            out += "-";
            out += class_cp(r.second);
        }
    }
    return out + "]";
}

// The complement of a range list over [0, 0x10FFFF].
std::vector<std::pair<uint32_t, uint32_t>> complement_ranges(const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    uint32_t next = 0;
    for (const auto& r : ranges) {
        if (r.first > next) out.emplace_back(next, r.first - 1);
        next = r.second + 1;
    }
    if (next <= 0x10FFFF) out.emplace_back(next, 0x10FFFF);
    return out;
}

// A contiguous set of hexadecimal digit values, with both cases for A-F.
std::string hex_class_range(uint32_t lo, uint32_t hi) {
    CharSet digits;
    for (uint32_t v = lo;; ++v) {
        if (v < 10) digits.add('0' + v, '0' + v);
        else {
            digits.add('a' + v - 10, 'a' + v - 10);
            digits.add('A' + v - 10, 'A' + v - 10);
        }
        if (v == hi) break;
    }
    return class_text(digits.ranges, false);
}

std::string hex_wildcard(int digits) {
    std::vector<std::string> parts;
    for (int i = 0; i < digits; ++i) parts.push_back("[0-9a-fA-F]");
    return join(parts, " ");
}

// Fixed-width hexadecimal interval as a small set of GBNF alternatives. Each returned string contains
// exactly `digits` digit classes/literals. Both hexadecimal cases are accepted by hex_class_range().
std::vector<std::string> hex_interval(uint32_t lo, uint32_t hi, int digits) {
    if (digits == 0) return {""};
    const uint32_t max = (1u << (digits * 4)) - 1;
    if (lo == 0 && hi == max) return {hex_wildcard(digits)};

    const uint32_t block = 1u << ((digits - 1) * 4);
    const uint32_t lo_digit = lo / block, hi_digit = hi / block;
    auto prepend = [](const std::string& prefix, const std::vector<std::string>& suffixes) {
        std::vector<std::string> out;
        for (const auto& suffix : suffixes) out.push_back(prefix + (suffix.empty() ? "" : " " + suffix));
        return out;
    };

    if (lo_digit == hi_digit) {
        return prepend(hex_class_range(lo_digit, lo_digit), hex_interval(lo % block, hi % block, digits - 1));
    }

    // If both ends cover complete suffixes, all high digits form one class and the suffix is unrestricted.
    if (lo % block == 0 && hi % block == block - 1) {
        std::string out = hex_class_range(lo_digit, hi_digit);
        if (digits > 1) out += " " + hex_wildcard(digits - 1);
        return {out};
    }

    std::vector<std::string> out;
    // The low partial block, any complete middle blocks, and the high partial block.
    auto lower = hex_interval(lo % block, block - 1, digits - 1);
    auto lower_out = prepend(hex_class_range(lo_digit, lo_digit), lower);
    out.insert(out.end(), lower_out.begin(), lower_out.end());
    if (lo_digit + 1 < hi_digit) {
        std::string middle = hex_class_range(lo_digit + 1, hi_digit - 1);
        if (digits > 1) middle += " " + hex_wildcard(digits - 1);
        out.push_back(middle);
    }
    auto upper = hex_interval(0, hi % block, digits - 1);
    auto upper_out = prepend(hex_class_range(hi_digit, hi_digit), upper);
    out.insert(out.end(), upper_out.begin(), upper_out.end());
    return out;
}

// The JSON \uXXXX encoding of a BMP code-point range, excluding surrogate code points.
std::vector<std::string> unicode_alternatives(uint32_t lo, uint32_t hi) {
    std::vector<std::string> out;
    for (const auto& pattern : hex_interval(lo, hi, 4)) out.push_back("\"\\\\u\" " + pattern);
    return out;
}

void append_unicode_alternatives(const CharSet& s, std::vector<std::string>& parts) {
    for (const auto& r : s.ranges) {
        const uint32_t hi = (std::min)(r.second, 0xFFFFu);
        if (r.first > hi) continue;
        if (r.first < 0xD800u) {
            const uint32_t end = (std::min)(hi, 0xD7FFu);
            if (r.first <= end) {
                auto alts = unicode_alternatives(r.first, end);
                parts.insert(parts.end(), alts.begin(), alts.end());
            }
        }
        if (hi >= 0xE000u) {
            const uint32_t begin = (std::max)(r.first, 0xE000u);
            if (begin <= hi) {
                auto alts = unicode_alternatives(begin, hi);
                parts.insert(parts.end(), alts.begin(), alts.end());
            }
        }
    }
}

}  // namespace

void CharSet::add(uint32_t lo, uint32_t hi) {
    if (lo > hi || hi > 0x10FFFF) return;
    ranges.emplace_back(lo, hi);
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (const auto& r : ranges) {
        if (!merged.empty() && r.first <= merged.back().second + 1) {
            merged.back().second = (std::max)(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    ranges = std::move(merged);
}

void CharSet::unite(const CharSet& o) {
    for (const auto& r : o.ranges) add(r.first, r.second);
}

void CharSet::negate() { ranges = complement_ranges(ranges); }

bool CharSet::contains(uint32_t cp) const {
    for (const auto& r : ranges) if (cp >= r.first && cp <= r.second) return true;
    return false;
}

bool CharSet::empty() const { return ranges.empty(); }

bool CharSet::has_json_specials() const {
    for (const auto& r : ranges) {
        if (r.first < 0x20 || (r.first <= '"' && r.second >= '"') || (r.first <= '\\' && r.second >= '\\')) return true;
    }
    return false;
}

CharSet shorthand_set(char c, bool negated) {
    CharSet s;
    switch (c) {
        case 'd': s.add('0', '9'); break;
        case 'w':
            s.add('A', 'Z');
            s.add('a', 'z');
            s.add('0', '9');
            s.add('_', '_');
            break;
        case 's':
            // ECMAScript WhiteSpace and LineTerminator code points.
            s.add(' ', ' ');
            s.add(0x09, 0x0D);
            s.add(0x00A0, 0x00A0);
            s.add(0x1680, 0x1680);
            s.add(0x2000, 0x200A);
            s.add(0x2028, 0x2029);
            s.add(0x202F, 0x202F);
            s.add(0x205F, 0x205F);
            s.add(0x3000, 0x3000);
            s.add(0xFEFF, 0xFEFF);
            break;
        default: break;
    }
    if (negated) s.negate();
    return s;
}

// One atom matching the JSON encoding of one character of the set. Raw printable characters stay in a
// class; JSON short escapes and \uXXXX alternatives are joined with it when needed.
std::string charset_to_gbnf(const CharSet& s) {
    CharSet raw;
    auto add_raw = [&](uint32_t lo, uint32_t hi) {
        if (lo > hi) return;
        // cpt_to_utf8() is for Unicode scalar values, not surrogate code points.
        if (lo < 0xD800u) raw.add(lo, (std::min)(hi, 0xD7FFu));
        if (hi >= 0xE000u) raw.add((std::max)(lo, 0xE000u), hi);
    };
    for (const auto& r : s.ranges) {
        // The printable pieces of the range: without control bytes, the quote, or the backslash.
        for (const auto& piece : std::vector<std::pair<uint32_t, uint32_t>>{
                 {(std::max)(r.first, 0x20u), (std::min)(r.second, 0x21u)},
                 {(std::max)(r.first, 0x23u), (std::min)(r.second, 0x5Bu)},
                 {(std::max)(r.first, 0x5Du), r.second}}) {
            add_raw(piece.first, piece.second);
        }
    }
    std::vector<std::string> parts;
    if (!raw.empty()) {
        auto excl = complement_ranges(raw.ranges);
        parts.push_back(excl.size() <= raw.ranges.size() ? class_text(excl, true) : class_text(raw.ranges, false));
    }
    static const std::pair<uint32_t, char> shorts[] = {
        {0x08, 'b'}, {0x09, 't'}, {0x0A, 'n'}, {0x0C, 'f'}, {0x0D, 'r'}, {'"', '"'}, {'\\', '\\'}};
    std::string letters;
    for (const auto& sc : shorts) if (s.contains(sc.first)) letters += class_cp(sc.second);
    if (!letters.empty()) parts.push_back("\"\\\\\" [" + letters + "]");
    append_unicode_alternatives(s, parts);
    if (parts.empty()) return "[^\\U00000000-\\U0010FFFF]";
    // Only a bare class is one atom; a lone escape alternative is a sequence and keeps its grouping
    // so a following quantifier binds to the whole encoded character.
    if (parts.size() == 1 && !raw.empty()) return parts[0];
    return "(" + join(parts, " | ") + ")";
}

}  // namespace schema_convert_detail
}  // namespace basalt::program::grammar
