// SPDX-License-Identifier: AGPL-3.0-only
//
// Exhaustive derivation of the A64 decode facts Sosetta's Rust core needs.
//
// Sosetta's code proof was first written against two disassemblers: Capstone
// decides what the control-flow walk sees, and LLVM decides what a target CPU
// implements. The Rust core links neither. Instead this program asks both
// about every one of the 2^32 instruction words and records the answers, so
// the core reads facts instead of re-deriving a decoder by hand.
//
//   walk     how the CFG walk treats a word: its flow class, the few exact
//            operand forms the jump-table and address-materialization checks
//            look for, whether it starts or ends an exclusive sequence, and the
//            name the decoder gives a pointer-authentication instruction;
//   target   whether a non-system word decodes with only the target's
//            features, is privileged, belongs to a named foreign family, is
//            foreign with LLVM's mnemonic, or is unknown;
//   writes   which general registers and flags a word writes, from Capstone's
//            detail mode; the jump-table guard check relies on that answer.
//
// Where the core later reads an operand value out of an encoding (a branch
// target, an immediate, a register number), this program renders the text it
// expects from that encoding and compares it with what the decoder printed.
// Any difference is counted; a table is only usable when every count is zero.
//
// Each 2^20-word chunk is reduced to a decision diagram and written out; a
// second step joins the chunks. Nothing here is linked into Sosetta.
#include <capstone/capstone.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *LLVMDisasmContextRef;
void LLVMInitializeAArch64TargetInfo(void);
void LLVMInitializeAArch64TargetMC(void);
void LLVMInitializeAArch64Disassembler(void);
void LLVMGetVersion(unsigned *, unsigned *, unsigned *);
LLVMDisasmContextRef LLVMCreateDisasmCPUFeatures(const char *, const char *, const char *, void *, int,
                                                 void *, void *);
size_t LLVMDisasmInstruction(LLVMDisasmContextRef, uint8_t *, uint64_t, uint64_t, char *, size_t);

enum { F_UNDECODABLE, F_STRAIGHT, F_ADD_SP, F_UDF, F_B, F_BL, F_BCOND, F_CBZ, F_STOP, F_INDIRECT, F_CALL_INDIRECT,
       F_COUNT };
enum { M_NONE, M_ADR, M_ADRP, M_ADD_X_IMM, M_LDRSW_DISPATCH, M_ADD_DISPATCH, M_BR_X16, M_CLAMP_SELECT,
       M_CMP_X16_IMM, M_CMP_X16_REG, M_MOV_CONST, M_ADR_OTHER, M_COUNT };
enum { X_NONE, X_LOAD, X_END };
enum { V_NATIVE, V_PRIVILEGED, V_UNKNOWN, V_SYSTEM, V_FIXED, V_MNEMONIC, V_COUNT };
enum { FIXED_S1POE2 = 1, FIXED_AMX = 2, FIXED_PAUTH_LR = 3 };
#define PC 0x40000000ULL
#define CHUNK_BITS 20
#define CHUNK_WORDS (1u << CHUNK_BITS)
#define TERMINAL 0x80000000u

static csh capstone;
static cs_insn *instruction;
static LLVMDisasmContextRef llvm_target, llvm_walk, llvm_wide;
static uint64_t counts_flow[F_COUNT], counts_form[M_COUNT], counts_verdict[V_COUNT];
static uint64_t target_mismatches, form_mismatches;
static FILE *vectors;

static bool starts(const char *text, const char *prefix) { return !strncmp(text, prefix, strlen(prefix)); }
static bool any(const char *text, const char *const *list) {
    for (; *list; list++) if (!strcmp(text, *list)) return true;
    return false;
}

// LLVM_CONTROL in the walk: a full match on the mnemonic.
static bool llvm_control(const char *m) {
    static const char *const exact[] = {"b", "bl", "br", "blr", "brk", "hlt", "udf", "svc", "hvc", "smc",
                                        "tbz", "tbnz", "tstart", "tcommit", "tcancel", "ttest", 0};
    return any(m, exact) || starts(m, "b.") || starts(m, "bc.") || starts(m, "cb") || starts(m, "ret") ||
           starts(m, "eret") || starts(m, "bra") || starts(m, "blra");
}

static bool word_char(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
static bool boundary(const char *text, size_t at) {     // \b between text[at-1] and text[at]
    bool before = at > 0 && word_char(text[at - 1]);
    bool after = text[at] && word_char(text[at]);
    return before != after;
}
// A scalable-register operand: \b(z[0-9]+|p[0-9]+|za[0-9a-z.]*|zt0)\b anywhere in the operands.
static bool scalable(const char *text) {
    size_t length = strlen(text);
    for (size_t at = 0; at < length; at++) {
        if (!boundary(text, at)) continue;
        if (text[at] == 'z' || text[at] == 'p') {
            size_t end = at + 1;
            while (text[end] >= '0' && text[end] <= '9') end++;
            // [0-9]+ may give digits back, but a boundary inside a digit run never exists.
            if (end > at + 1 && boundary(text, end)) return true;
        }
        if (text[at] == 'z' && text[at + 1] == 'a') {
            size_t end = at + 2;
            while ((text[end] >= '0' && text[end] <= '9') || (text[end] >= 'a' && text[end] <= 'z') || text[end] == '.') end++;
            for (; end >= at + 2; end--) if (boundary(text, end)) return true;
        }
        if (!strncmp(text + at, "zt0", 3) && boundary(text, at + 3)) return true;
    }
    return false;
}

static char names[65536][24];
static uint32_t name_count;
static uint32_t name_id(const char *mnemonic) {
    for (uint32_t i = 0; i < name_count; i++) if (!strcmp(names[i], mnemonic)) return i;
    if (name_count == 65536 || strlen(mnemonic) >= sizeof names[0]) { fprintf(stderr, "mnemonic table\n"); exit(3); }
    strcpy(names[name_count], mnemonic);
    return name_count++;
}

// Returns true and splits "\tmnemonic\toperands" when the word decodes.
static bool llvm_decode(LLVMDisasmContextRef context, uint32_t word, char *mnemonic, char **operands) {
    static char text[512];
    uint8_t bytes[4] = {word, word >> 8, word >> 16, word >> 24};
    if (LLVMDisasmInstruction(context, bytes, 4, 0, text, sizeof text) != 4) return false;
    const char *start = text;
    while (*start == '\t' || *start == ' ') start++;
    size_t length = strcspn(start, "\t ");
    if (!length || length >= 24) { fprintf(stderr, "unexpected llvm text for %08x: %s\n", word, text); exit(4); }
    memcpy(mnemonic, start, length);
    mnemonic[length] = 0;
    static char rest[512];
    strcpy(rest, start + length + strspn(start + length, "\t "));
    *operands = rest;
    return true;
}

// The eight FEAT_S1POE2 TCHANGE forms the walk decodes explicitly (bit 18 backward, bit 17 NB).
static const char *poe2(uint32_t w) {
    if ((w & 0xFFFDFC00) == 0xD5800000 || (w & 0xFFFDF000) == 0xD5900000) return "tchangef";
    if ((w & 0xFFFDFC00) == 0xD5840000 || (w & 0xFFFDF000) == 0xD5940000) return "tchangeb";
    return 0;
}
static bool amx(uint32_t w) { return (w & 0xFFFFF000) == 0x00201000; }
static bool pauth_lr_fixed(uint32_t w) { return w == 0xDAC1BBFE || w == 0xDAC1BFFE; }

// What the walk's decoder yields for one word at PC. Capstone decides first.
// A word it cannot decode may be one of the explicit TCHANGE forms. Every word
// still undecoded, and every transaction instruction Capstone names, then goes
// to the walk's LLVM fallback: Apple AMX, the two fixed PAuth-LR words with the
// wider feature set, and whatever LLVM decodes that cannot change control flow.
// Transaction instructions are never modeled. Returns false for a word the walk
// cannot step over.
static bool walk_decode(uint32_t w, char *mnemonic, const char **operands) {
    static const char *const unmodeled[] = {"tstart", "tcommit", "tcancel", "ttest", 0};
    uint8_t bytes[4] = {w, w >> 8, w >> 16, w >> 24};
    const uint8_t *code = bytes;
    size_t size = 4;
    uint64_t address = PC;
    char *text;
    if (cs_disasm_iter(capstone, &code, &size, &address, instruction)) {
        if (strlen(instruction->mnemonic) >= 24) { fprintf(stderr, "mnemonic length\n"); exit(4); }
        if (!any(instruction->mnemonic, unmodeled)) {
            strcpy(mnemonic, instruction->mnemonic);
            *operands = instruction->op_str;
            return true;
        }
    } else if (poe2(w)) {
        strcpy(mnemonic, poe2(w));
        *operands = "";             // the walk never reads these operands
        return true;
    }
    if (amx(w)) {
        strcpy(mnemonic, "amx");
        *operands = "";
        return true;
    }
    if (pauth_lr_fixed(w)) {
        if (!llvm_decode(llvm_wide, w, mnemonic, &text)) return false;
        *operands = text;
        return true;
    }
    if (!llvm_decode(llvm_walk, w, mnemonic, &text) || llvm_control(mnemonic)) return false;
    *operands = text;
    return !any(mnemonic, unmodeled);
}

static int64_t sign(uint64_t value, int bits) { return (int64_t)(value << (64 - bits)) >> (64 - bits); }
static uint64_t direct_target(uint32_t w, int flow) {
    if (flow == F_B || flow == F_BL) return PC + 4 * sign(w & 0x3FFFFFF, 26);
    if (flow == F_CBZ && (w & 0x7E000000) == 0x36000000) return PC + 4 * sign(w >> 5 & 0x3FFF, 14);
    return PC + 4 * sign(w >> 5 & 0x7FFFF, 19);
}

static int flow_of(uint32_t w, bool decoded, const char *m, const char *o) {
    static const char *const conditional[] = {"cbz", "cbnz", "tbz", "tbnz", 0};
    static const char *const stops[] = {"ret", "retab", "retaa", "eret", "brk", "hlt", 0};
    static const char *const indirect[] = {"br", "braa", "braaz", "brab", "brabz", 0};
    static const char *const calls[] = {"blr", "blraa", "blraaz", "blrab", "blrabz", 0};
    if (!decoded) return F_UNDECODABLE;
    int flow;
    if (!strcmp(m, "b")) flow = F_B;
    else if (!strcmp(m, "bl")) flow = F_BL;
    else if (starts(m, "b.") || starts(m, "bc.")) flow = F_BCOND;
    else if (any(m, conditional)) flow = F_CBZ;
    else if (!strcmp(m, "udf")) flow = F_UDF;
    else if (any(m, stops)) flow = F_STOP;
    else if (any(m, indirect)) flow = F_INDIRECT;
    else if (any(m, calls)) flow = F_CALL_INDIRECT;
    else if (!strcmp(m, "add") && starts(o, "sp, sp, #")) flow = F_ADD_SP;
    else flow = F_STRAIGHT;
    if (flow == F_B || flow == F_BL || flow == F_BCOND || flow == F_CBZ) {
        const char *hash = strrchr(o, '#');             // the walk reads "#(-?0x[0-9a-f]+|-?[0-9]+)$"
        char *end = 0;
        int64_t value = hash ? strtoll(hash + 1, &end, 0) : 0;
        if (!hash || !end || *end || (uint64_t)value != direct_target(w, flow)) target_mismatches++;
    }
    return flow;
}

static uint32_t classify_target(uint32_t w) {
    char mnemonic[24], *operands;
    const char *walk_operands = "";
    bool decoded = walk_decode(w, mnemonic, &walk_operands);
    int flow = flow_of(w, decoded, mnemonic, walk_operands);
    uint32_t verdict, payload = 0;
    if ((w & 0xFFC00000) == 0xD5000000) verdict = V_SYSTEM;
    else if (llvm_decode(llvm_target, w, mnemonic, &operands)) {
        bool privileged = (w & 0xFFE0001F) == 0xD4000002 || (w & 0xFFE0001F) == 0xD4000003 ||
                          (w & 0xFFE0001F) == 0xD4400000 || (w & 0xFFE0001F) == 0xD4A00001 ||
                          (w & 0xFFE0001F) == 0xD4A00002 || (w & 0xFFE0001F) == 0xD4A00003 ||
                          w == 0xD69F03E0 || w == 0xD6BF03E0;
        verdict = privileged ? V_PRIVILEGED : V_NATIVE;
    } else if (poe2(w)) verdict = V_FIXED, payload = FIXED_S1POE2;
    else if (amx(w)) verdict = V_FIXED, payload = FIXED_AMX;
    else if (pauth_lr_fixed(w)) verdict = V_FIXED, payload = FIXED_PAUTH_LR;
    else if (llvm_decode(llvm_wide, w, mnemonic, &operands)) {
        verdict = V_MNEMONIC;
        payload = name_id(mnemonic) << 1 | scalable(operands);
    } else verdict = V_UNKNOWN;
    counts_flow[flow]++;
    counts_verdict[verdict]++;
    return (uint32_t)flow | verdict << 4 | payload << 8;
}

// ---- exact operand forms -------------------------------------------------

static const char *xname(unsigned number) {
    static char text[4][8];
    static int slot;
    if (number == 31) return "xzr";
    slot = (slot + 1) & 3;
    snprintf(text[slot], sizeof text[slot], "x%u", number);
    return text[slot];
}
// Capstone prints an unsigned immediate above nine in hexadecimal.
static const char *number_text(uint64_t value) {
    static char text[4][24];
    static int slot;
    slot = (slot + 1) & 3;
    snprintf(text[slot], sizeof text[slot], value > 9 ? "0x%" PRIx64 : "%" PRIu64, value);
    return text[slot];
}
// (0x[0-9a-f]+|[0-9]+) at the start of text; the length matched, or 0.
static size_t number_length(const char *text) {
    size_t at = 0;
    if (text[0] == '0' && text[1] == 'x') {
        for (at = 2; (text[at] >= '0' && text[at] <= '9') || (text[at] >= 'a' && text[at] <= 'f'); at++) {}
        if (at > 2) return at;
    }
    for (at = 0; text[at] >= '0' && text[at] <= '9'; at++) {}
    return at;
}
// x0-x30, or w0-w30 when wide is false; the register number or -1.
static int general(const char *text, size_t length, char letter) {
    if (length < 2 || length > 3 || text[0] != letter) return -1;
    if (text[1] < '0' || text[1] > '9' || (length == 3 && (text[1] == '0' || text[2] < '0' || text[2] > '9'))) return -1;
    int number = length == 2 ? text[1] - '0' : 10 * (text[1] - '0') + text[2] - '0';
    return number <= 30 ? number : -1;
}
static void expect(bool condition) { if (!condition) form_mismatches++; }
static uint64_t ones(unsigned count) { return count == 64 ? ~0ULL : (1ULL << count) - 1; }
// DecodeBitMasks for a logical immediate (Arm DDI 0487, shared pseudocode); false when reserved.
static bool logical_immediate(unsigned n, unsigned imms, unsigned immr, unsigned width, uint64_t *value) {
    unsigned combined = n << 6 | (~imms & 0x3F), length = 0;
    for (unsigned bit = 0; bit < 7; bit++) if (combined >> bit & 1) length = bit;
    if (!combined || length < 1) return false;
    unsigned size = 1u << length;
    if (size > width) return false;
    unsigned levels = size - 1, s = imms & levels, r = immr & levels;
    if (s == levels) return false;
    uint64_t pattern = ones(s + 1);
    if (r) pattern = (pattern >> r | pattern << (size - r)) & ones(size);
    uint64_t result = 0;
    for (unsigned at = 0; at < width; at += size) result |= pattern << at;
    *value = result;
    return true;
}

static void vector(int form, uint32_t w, uint64_t a, uint64_t b, uint64_t stride) {
    if (counts_form[form] % stride == 0)
        fprintf(vectors, "#vector\t%d\t%#x\t%#" PRIx64 "\t%#" PRIx64 "\n", form, w, a, b);
}

// The operand forms the walk matches as text. Every form is recognized from the
// decoder's text exactly as the walk does it, then checked against the fields
// the core reads from the encoding.
static int form_of(uint32_t w, const char *m, const char *o) {
    char text[96];
    unsigned rd = w & 31, rn = w >> 5 & 31, rm = w >> 16 & 31;
    if (!strcmp(m, "adr") || !strcmp(m, "adrp")) {
        bool page = m[3] == 'p';
        uint64_t offset = (uint64_t)sign((uint64_t)(w >> 5 & 0x7FFFF) << 2 | (w >> 29 & 3), 21);
        uint64_t value = page ? (PC & ~0xFFFULL) + (offset << 12) : PC + offset;
        snprintf(text, sizeof text, "%s, #%s", xname(rd), number_text(value));
        if (strcmp(text, o)) {
            // An SVE address-generation form shares the mnemonic "adr" and has no label.
            expect(!page);
            return M_ADR_OTHER;
        }
        expect((w & 0x9F000000) == (page ? 0x90000000 : 0x10000000));
        vector(page ? M_ADRP : M_ADR, w, value, rd, 2097143);
        return page ? M_ADRP : M_ADR;
    }
    if (!strcmp(m, "add")) {
        if (!strcmp(o, "x16, x17, x16")) { expect(w == 0x8B100230); return M_ADD_DISPATCH; }
        // "<reg>, <same reg>, #<number>" with an optional ", lsl #12", where <reg> is how ADRP prints one.
        const char *comma = strstr(o, ", ");
        size_t length = comma ? (size_t)(comma - o) : 0;
        int number = comma ? general(o, length, 'x') : -1;
        if (number < 0 || strncmp(comma + 2, o, length) || strncmp(comma + 2 + length, ", #", 3)) return M_NONE;
        const char *digits = comma + 2 + length + 3;
        size_t used = number_length(digits);
        bool shifted = !strcmp(digits + used, ", lsl #12");
        if (!used || (digits[used] && !shifted)) return M_NONE;
        uint64_t printed = strtoull(digits, 0, 0);
        expect((w & 0xFF800000) == 0x91000000 && rd == (unsigned)number && rn == rd &&
               printed == (w >> 10 & 0xFFF) && shifted == (w >> 22 & 1));
        vector(M_ADD_X_IMM, w, (uint64_t)(w >> 10 & 0xFFF) << (shifted ? 12 : 0), rd, 997);
        return M_ADD_X_IMM;
    }
    if (!strcmp(m, "ldrsw")) {
        if (strcmp(o, "x16, [x17, x16, lsl #2]")) return M_NONE;
        expect(w == 0xB8B07A30);
        return M_LDRSW_DISPATCH;
    }
    if (!strcmp(m, "br")) {
        if (strcmp(o, "x16")) return M_NONE;
        expect(w == 0xD61F0200);
        return M_BR_X16;
    }
    if (!strcmp(m, "csel") || !strcmp(m, "csneg")) {
        if (strcmp(o, "x16, x16, xzr, ls")) return M_NONE;
        expect(w == (m[2] == 'e' ? 0x9A9F9210 : 0xDA9F9610));
        return M_CLAMP_SELECT;
    }
    if (!strcmp(m, "cmp")) {
        if (!starts(o, "x16, ")) return M_NONE;
        const char *rest = o + 5;
        if (rest[0] == '#') {
            size_t used = number_length(rest + 1);
            bool shifted = !strcmp(rest + 1 + used, ", lsl #12");
            if (!used || (rest[1 + used] && !shifted)) return M_NONE;
            expect((w & 0xFF8003FF) == 0xF100021F && strtoull(rest + 1, 0, 0) == (w >> 10 & 0xFFF) &&
                   shifted == (w >> 22 & 1));
            vector(M_CMP_X16_IMM, w, (uint64_t)(w >> 10 & 0xFFF) << (shifted ? 12 : 0), 0, 31);
            return M_CMP_X16_IMM;
        }
        // x0-x30, fp, lr or xzr and nothing after it.
        int number = general(rest, strlen(rest), 'x');
        if (number < 0 && strcmp(rest, "fp") && strcmp(rest, "lr") && strcmp(rest, "xzr")) return M_NONE;
        expect(w == (0xEB00021F | rm << 16) && !strcmp(rest, xname(rm)));
        vector(M_CMP_X16_REG, w, rm, 0, 1);
        return M_CMP_X16_REG;
    }
    if (!strcmp(m, "mov")) {
        // "<w or x register, fp or lr>, #<number>" and nothing else.
        const char *comma = strstr(o, ", #");
        if (!comma) return M_NONE;
        size_t length = comma - o;
        int wide = general(o, length, 'x'), narrow = general(o, length, 'w');
        bool alias = (length == 2 && (!strncmp(o, "fp", 2) || !strncmp(o, "lr", 2)));
        size_t used = number_length(comma + 3);
        if ((wide < 0 && narrow < 0 && !alias) || !used || comma[3 + used]) return M_NONE;
        unsigned width = w >> 31 ? 64 : 32, shift = 16 * (w >> 21 & 3);
        uint64_t value = 0, immediate = (uint64_t)(w >> 5 & 0xFFFF) << shift;
        bool known = true;
        if ((w & 0x7F800000) == 0x52800000) value = immediate;                         // MOVZ
        else if ((w & 0x7F800000) == 0x12800000) value = ~immediate & ones(width);     // MOVN
        else if ((w & 0x7F8003E0) == 0x320003E0)                                       // ORR with the zero register
            known = logical_immediate(w >> 22 & 1, w >> 10 & 0x3F, w >> 16 & 0x3F, width, &value);
        else known = false;
        expect(known && !alias && (width == 64 ? wide : narrow) == (int)rd && shift < width &&
               strtoull(comma + 3, 0, 0) == value && !strcmp(comma + 3, number_text(value)));
        vector(M_MOV_CONST, w, value, (uint64_t)width << 8 | rd, 65521);
        return M_MOV_CONST;
    }
    return M_NONE;
}

static uint32_t classify_walk(uint32_t w) {
    static const char *const loads[] = {"ldxr", "ldxrb", "ldxrh", "ldaxr", "ldaxrb", "ldaxrh", "ldxp", "ldaxp", 0};
    static const char *const ends[] = {"stxr", "stxrb", "stxrh", "stlxr", "stlxrb", "stlxrh", "stxp", "stlxp",
                                       "clrex", "svc", "hvc", "smc", "brk", "udf", "hlt", 0};
    static const char *const pac[] = {"pac", "aut", "xpac", "bra", "blra", "reta", "ldra", 0};
    char mnemonic[24];
    const char *operands = "";
    bool decoded = walk_decode(w, mnemonic, &operands);
    int flow = flow_of(w, decoded, mnemonic, operands), form = M_NONE, exclusive = X_NONE;
    uint32_t name = 0;
    if (decoded) {
        form = form_of(w, mnemonic, operands);
        exclusive = any(mnemonic, loads) ? X_LOAD : any(mnemonic, ends) ? X_END : X_NONE;
        for (const char *const *prefix = pac; *prefix; prefix++)
            if (starts(mnemonic, *prefix)) { name = name_id(mnemonic) + 1; break; }
    }
    counts_flow[flow]++;
    counts_form[form]++;
    return (uint32_t)flow | form << 4 | exclusive << 8 | name << 10;
}

// ---- register writes -----------------------------------------------------

// Bit 0-30 = x0-x30 written, bit 31 = NZCV written, bit 32 = known.
#define WRITES_KNOWN (1ULL << 32)
static uint64_t values[1 << 16];
static uint32_t value_count;
static uint32_t value_id(uint64_t value) {
    for (uint32_t i = 0; i < value_count; i++) if (values[i] == value) return i;
    if (value_count == 1 << 16) { fprintf(stderr, "value table\n"); exit(3); }
    values[value_count] = value;
    return value_count++;
}

static uint32_t classify_writes(uint32_t w) {
    static const char *const opaque[] = {"msr", "sys", "sysl", "dcps1", "dcps2", "dcps3", "drps", 0};
    static const char *const flags_only[] = {"cfinv", "axflag", "xaflag", 0};
    uint8_t bytes[4] = {w, w >> 8, w >> 16, w >> 24};
    const uint8_t *code = bytes;
    size_t size = 4;
    uint64_t address = 0;
    if (!cs_disasm_iter(capstone, &code, &size, &address, instruction) || instruction->size != 4 || !instruction->id)
        return value_id(0);
    const cs_detail *detail = instruction->detail;
    for (int i = 0; i < detail->groups_count; i++) {
        uint8_t group = detail->groups[i];
        if (group == CS_GRP_JUMP || group == CS_GRP_CALL || group == CS_GRP_RET || group == CS_GRP_INT ||
            group == CS_GRP_IRET || group == CS_GRP_PRIVILEGE || group == CS_GRP_BRANCH_RELATIVE)
            return value_id(0);
    }
    const char *m = instruction->mnemonic;
    if (llvm_control(m) || any(m, opaque)) return value_id(0);
    for (int i = 0; i < detail->arm64.op_count; i++) {
        const cs_arm64_op *operand = &detail->arm64.operands[i];
        if (operand->type == ARM64_OP_REG && (operand->access < 1 || operand->access > 3)) return value_id(0);
    }
    cs_regs read, written;
    uint8_t read_count, written_count;
    if (cs_regs_access(capstone, instruction, read, &read_count, written, &written_count) != CS_ERR_OK)
        return value_id(0);
    uint64_t mask = WRITES_KNOWN;
    for (int i = 0; i < written_count; i++) {
        const char *name = cs_reg_name(capstone, written[i]);
        if (!name || !*name) return value_id(0);
        char *end;
        long number = (name[0] == 'x' || name[0] == 'w') ? strtol(name + 1, &end, 10) : -1;
        if (number >= 0 && number <= 30 && end != name + 1 && !*end && (name[1] != '0' || !name[2])) mask |= 1ULL << number;
        else if (!strcmp(name, "fp")) mask |= 1ULL << 29;
        else if (!strcmp(name, "lr")) mask |= 1ULL << 30;
        else if (!strcmp(name, "nzcv")) mask |= 1ULL << 31;
    }
    if (detail->arm64.update_flags || any(m, flags_only)) mask |= 1ULL << 31;
    return value_id(mask);
}

// ---- decision diagram ----------------------------------------------------

struct node { uint32_t level, low, high; };
static struct node *nodes;
static uint32_t node_count, node_capacity;
static uint32_t *table, table_size = 1u << 16;

static uint32_t make(uint32_t level, uint32_t low, uint32_t high) {
    if (low == high) return low;
    uint32_t hash = (level * 0x9E3779B1u) ^ (low * 0x85EBCA6Bu) ^ (high * 0xC2B2AE35u);
    for (uint32_t slot = hash & (table_size - 1);; slot = (slot + 1) & (table_size - 1)) {
        uint32_t found = table[slot];
        if (!found) {
            if (node_count == node_capacity) nodes = realloc(nodes, (node_capacity *= 2) * sizeof *nodes);
            nodes[node_count] = (struct node){level, low, high};
            table[slot] = ++node_count;
            if (node_count * 2 > table_size) {              // grow and rehash
                uint32_t old_size = table_size, *old = table;
                table_size *= 2;
                table = calloc(table_size, sizeof *table);
                for (uint32_t i = 0; i < old_size; i++) if (old[i]) {
                    struct node *n = &nodes[old[i] - 1];
                    uint32_t h = (n->level * 0x9E3779B1u) ^ (n->low * 0x85EBCA6Bu) ^ (n->high * 0xC2B2AE35u);
                    uint32_t s = h & (table_size - 1);
                    while (table[s]) s = (s + 1) & (table_size - 1);
                    table[s] = old[i];
                }
                free(old);
            }
            return node_count - 1;
        }
        struct node *n = &nodes[found - 1];
        if (n->level == level && n->low == low && n->high == high) return found - 1;
    }
}

int main(int argc, char **argv) {
    static const char *const modes[] = {"walk", "target", "writes", 0};
    if (argc == 2 && !strcmp(argv[1], "versions")) {        // the decoder libraries this binary actually runs
        int major, minor;
        unsigned llvm[3];
        cs_version(&major, &minor);
        LLVMGetVersion(&llvm[0], &llvm[1], &llvm[2]);
        printf("capstone %d.%d (built against %d.%d.%d)\nllvm %u.%u.%u\n", major, minor, CS_VERSION_MAJOR,
               CS_VERSION_MINOR, CS_VERSION_EXTRA, llvm[0], llvm[1], llvm[2]);
        return 0;
    }
    if (argc != 9 || !any(argv[1], modes)) {
        fprintf(stderr, "usage: scan versions\n"
                        "       scan walk|target|writes TARGET_MATTR WALK_MATTR WIDE_MATTR FIRST STRIDE LIMIT OUTPUT_PREFIX\n"
                        "  one worker scans the 2^20-word chunks FIRST, FIRST+STRIDE, ... below LIMIT (4096 for all)\n");
        return 2;
    }
    bool walk = !strcmp(argv[1], "walk"), writes = !strcmp(argv[1], "writes");
    argv++;
    uint32_t first = strtoul(argv[4], 0, 0), stride = strtoul(argv[5], 0, 0), limit = strtoul(argv[6], 0, 0);
    LLVMInitializeAArch64TargetInfo();
    LLVMInitializeAArch64TargetMC();
    LLVMInitializeAArch64Disassembler();
    llvm_target = LLVMCreateDisasmCPUFeatures("aarch64", "", argv[1], 0, 0, 0, 0);
    llvm_walk = LLVMCreateDisasmCPUFeatures("aarch64", "", argv[2], 0, 0, 0, 0);
    llvm_wide = LLVMCreateDisasmCPUFeatures("aarch64", "", argv[3], 0, 0, 0, 0);
    if (!llvm_target || !llvm_walk || !llvm_wide || cs_open(CS_ARCH_ARM64, CS_MODE_LITTLE_ENDIAN, &capstone) != CS_ERR_OK) {
        fprintf(stderr, "cannot create a disassembler\n");
        return 3;
    }
    if (writes && cs_option(capstone, CS_OPT_DETAIL, CS_OPT_ON) != CS_ERR_OK) return 3;
    instruction = cs_malloc(capstone);
    char path[4096];
    snprintf(path, sizeof path, "%s.names", argv[7]);
    vectors = fopen(path, "w");
    snprintf(path, sizeof path, "%s.chunks", argv[7]);
    FILE *out = fopen(path, "wb");
    uint32_t *level = malloc(CHUNK_WORDS * sizeof *level);
    node_capacity = 1024;
    nodes = malloc(node_capacity * sizeof *nodes);
    table = calloc(table_size, sizeof *table);
    if (!out || !vectors || !level) return 3;
    for (uint32_t chunk = first; chunk < limit; chunk += stride) {
        for (uint32_t low = 0; low < CHUNK_WORDS; low++) {
            uint32_t word = chunk << CHUNK_BITS | low;
            level[low] = TERMINAL | (walk ? classify_walk(word) : writes ? classify_writes(word) : classify_target(word));
        }
        node_count = 0;
        memset(table, 0, table_size * sizeof *table);
        for (uint32_t bit = 0, width = CHUNK_WORDS; bit < CHUNK_BITS; bit++, width /= 2)
            for (uint32_t i = 0; i < width / 2; i++) level[i] = make(bit, level[2 * i], level[2 * i + 1]);
        uint32_t header[4] = {0x4B4E4843, chunk, node_count, level[0]};
        fwrite(header, sizeof header, 1, out);
        fwrite(nodes, sizeof *nodes, node_count, out);
    }
    if (fclose(out)) return 3;
    out = vectors;
    for (uint32_t i = 0; i < name_count; i++) fprintf(out, "%u\t%s\n", i, names[i]);
    for (uint32_t i = 0; i < value_count; i++) fprintf(out, "%u\t%#llx\n", i, (unsigned long long)values[i]);
    fprintf(out, "#target_mismatches\t%llu\n", (unsigned long long)target_mismatches);
    fprintf(out, "#form_mismatches\t%llu\n", (unsigned long long)form_mismatches);
    for (int i = 0; i < F_COUNT; i++) fprintf(out, "#flow\t%d\t%llu\n", i, (unsigned long long)counts_flow[i]);
    for (int i = 0; i < M_COUNT; i++) fprintf(out, "#form\t%d\t%llu\n", i, (unsigned long long)counts_form[i]);
    for (int i = 0; i < V_COUNT; i++) fprintf(out, "#verdict\t%d\t%llu\n", i, (unsigned long long)counts_verdict[i]);
    return fclose(out) ? 3 : 0;
}
