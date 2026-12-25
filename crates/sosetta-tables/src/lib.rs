// SPDX-License-Identifier: AGPL-3.0-only
//! Derive the decision tables `sosetta-core` reads from the pinned A64 decoders.
//!
//! Pure-Rust replacement for `scripts/sosetta_tables/build.py`. Orchestrates
//! the C scanner (`scanner/scan.c`), maps LLVM mnemonics to target CPU features,
//! joins per-chunk decision diagrams into one canonical reduced BDD over all
//! instruction bits, applies Coudert-Madre `restrict` for the foreign-mnemonic
//! table, verifies cross-scan consistency, and emits the four `sosetta-table 1`
//! text files.

use sosetta_core::json::Json;
use sosetta_core::sha256::sha256_hex;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const LEAF: u32 = 0x8000_0000;
pub const CHUNK_BITS: u32 = 20;

pub const WALK_FEATURES: &str = concat!(
    "+v9.5a,+sve2,+sve2-aes,+sve2-sha3,+sve2-sm4,+sve2-bitperm,+sve2p1,+sme2p1,+sme-f64f64,",
    "+sme-i16i64,+sme-f16f16,+sme-lutv2,+bf16,+i8mm,+mops,+cssc,+sha3,+sm4,+fp16fml,+rcpc3,+lse128,",
    "+the,+d128,+gcs,+ite,+lut,+faminmax,+fp8,+jsconv,+complxnum,+rand,+mte,+ls64,+wfxt,+hbc,+flagm,",
    "+altnzcv,+pauth,+predres,+sb,+specrestrict,+ssbs,+tme"
);
pub const WIDE_FEATURES: &str = concat!(
    "+v9.5a,+sve2,+sve2-aes,+sve2-sha3,+sve2-sm4,+sve2-bitperm,+sve2p1,+sme2p1,+sme-f64f64,",
    "+sme-i16i64,+sme-f16f16,+sme-lutv2,+bf16,+i8mm,+mops,+cssc,+sha3,+sm4,+fp16fml,+rcpc3,+lse128,",
    "+the,+d128,+gcs,+ite,+lut,+faminmax,+fp8,+jsconv,+complxnum,+rand,+mte,+ls64,+wfxt,+hbc,+flagm,",
    "+altnzcv,+pauth,+predres,+sb,+specrestrict,+ssbs,+tme,+pauth-lr"
);

pub const FLOW: &[&str] = &[
    "undecodable",
    "straight",
    "add_sp",
    "udf",
    "b",
    "bl",
    "bcond",
    "cbz",
    "stop",
    "indirect",
    "call_indirect",
];

pub const FORM: &[&str] = &[
    "none",
    "adr",
    "adrp",
    "add_x_imm",
    "ldrsw_dispatch",
    "add_dispatch",
    "br_x16",
    "clamp_select",
    "cmp_x16_imm",
    "cmp_x16_reg",
    "mov_const",
    "adr_other",
];

pub const EXCLUSIVE: &[&str] = &["none", "load", "end"];
pub const STATUS: &[&str] = &["native", "foreign", "privileged", "unknown", "system"];

pub fn fixed_feature(code: u32) -> Result<&'static str, String> {
    match code {
        1 => Ok("FEAT_S1POE2"),
        2 => Ok("APPLE_AMX"),
        3 => Ok("FEAT_PAuth_LR"),
        _ => Err(format!("unknown fixed feature code {code}")),
    }
}

fn is_lower_alpha(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase())
}

fn is_ab(b: u8) -> bool {
    b == b'a' || b == b'b'
}

fn is_id(b: u8) -> bool {
    b == b'i' || b == b'd'
}

fn match_pauth_lr(m: &str) -> bool {
    // auti[ab]171615|paci[ab]171615|(pac|aut)i[ab]sppcr?|pacnbi[ab]sppc|reta[ab]sppcr?
    let b = m.as_bytes();
    if let Some(rest) = m.strip_prefix("auti").or_else(|| m.strip_prefix("paci")) {
        let rb = rest.as_bytes();
        if rb.len() >= 2 && is_ab(rb[0]) {
            let tail = &rest[1..];
            if tail == "171615" || tail == "sppc" || tail == "sppcr" {
                return true;
            }
        }
    }
    if let Some(rest) = m.strip_prefix("pacnbi") {
        let rb = rest.as_bytes();
        if rb.len() == 5 && is_ab(rb[0]) && &rest[1..] == "sppc" {
            return true;
        }
    }
    if let Some(rest) = m.strip_prefix("reta") {
        let rb = rest.as_bytes();
        if rb.len() >= 2 && is_ab(rb[0]) && (&rest[1..] == "sppc" || &rest[1..] == "sppcr") {
            return true;
        }
    }
    let _ = b;
    false
}

fn match_pauth(m: &str) -> bool {
    // pac[id]z?[ab]|aut[id]z?[ab]|xpac[id]|pacga|bl?ra[ab]z?|e?reta[ab]|ldra[ab]
    if m == "pacga" || m == "xpaci" || m == "xpacd" {
        return true;
    }
    if let Some(rest) = m.strip_prefix("pac").or_else(|| m.strip_prefix("aut")) {
        let rb = rest.as_bytes();
        if rb.len() == 2 && is_id(rb[0]) && is_ab(rb[1]) {
            return true;
        }
        if rb.len() == 3 && is_id(rb[0]) && rb[1] == b'z' && is_ab(rb[2]) {
            return true;
        }
    }
    if let Some(rest) = m.strip_prefix("blra").or_else(|| m.strip_prefix("bra")) {
        let rb = rest.as_bytes();
        if (rb.len() == 1 && is_ab(rb[0])) || (rb.len() == 2 && is_ab(rb[0]) && rb[1] == b'z') {
            return true;
        }
    }
    if let Some(rest) = m.strip_prefix("ereta").or_else(|| m.strip_prefix("reta")) {
        let rb = rest.as_bytes();
        if rb.len() == 1 && is_ab(rb[0]) {
            return true;
        }
    }
    if let Some(rest) = m.strip_prefix("ldra") {
        let rb = rest.as_bytes();
        if rb.len() == 1 && is_ab(rb[0]) {
            return true;
        }
    }
    false
}

fn match_lrcpc2(m: &str) -> bool {
    // ldapur(b|h|sb|sh|sw)?|stlur[bh]?
    matches!(
        m,
        "ldapur" | "ldapurb" | "ldapurh" | "ldapursb" | "ldapursh" | "ldapursw" | "stlur" | "stlurb" | "stlurh"
    )
}

fn match_mte(m: &str) -> bool {
    // irg|gmi|addg|subg|subps?|cmpp|stz?2?g|stgp|ldgm?|stz?gm
    matches!(
        m,
        "irg"
            | "gmi"
            | "addg"
            | "subg"
            | "subp"
            | "subps"
            | "cmpp"
            | "stg"
            | "stzg"
            | "st2g"
            | "stz2g"
            | "stgp"
            | "ldg"
            | "ldgm"
            | "stgm"
            | "stzgm"
    )
}

fn match_bf16(m: &str) -> bool {
    // bf(dot|mmla|mlal[bt]|cvtn2?|cvt)
    matches!(
        m,
        "bfdot" | "bfmmla" | "bfmlalb" | "bfmlalt" | "bfcvtn" | "bfcvtn2" | "bfcvt"
    )
}

/// Map an LLVM mnemonic to the Arm feature name a target lacks, matching
/// `FEATURE_BY_MNEMONIC` and `attribute()` in the retired `build.py`.
pub fn attribute(mnemonic: &str, scalable: bool) -> &'static str {
    if match_pauth_lr(mnemonic) {
        return "FEAT_PAuth_LR";
    }
    if match_pauth(mnemonic) {
        return "FEAT_PAuth";
    }
    if mnemonic == "fjcvtzs" {
        return "FEAT_JSCVT";
    }
    if matches!(mnemonic, "fcmla" | "fcadd") {
        return "FEAT_FCMA";
    }
    if match_lrcpc2(mnemonic) {
        return "FEAT_LRCPC2";
    }
    if matches!(mnemonic, "rmif" | "setf8" | "setf16") {
        return "FEAT_FlagM";
    }
    if matches!(mnemonic, "frint32x" | "frint32z" | "frint64x" | "frint64z") {
        return "FEAT_FRINTTS";
    }
    if matches!(mnemonic, "eor3" | "bcax" | "rax1" | "xar") {
        return "FEAT_SHA3";
    }
    if matches!(mnemonic, "sha512h" | "sha512h2" | "sha512su0" | "sha512su1") {
        return "FEAT_SHA512";
    }
    if matches!(
        mnemonic,
        "sm3ss1" | "sm3tt1a" | "sm3tt1b" | "sm3tt2a" | "sm3tt2b" | "sm3partw1" | "sm3partw2"
    ) {
        return "FEAT_SM3";
    }
    if matches!(mnemonic, "sm4e" | "sm4ekey") {
        return "FEAT_SM4";
    }
    if matches!(mnemonic, "fmlal" | "fmlal2" | "fmlsl" | "fmlsl2") {
        return "FEAT_FHM";
    }
    if match_mte(mnemonic) {
        return "FEAT_MTE";
    }
    if matches!(mnemonic, "usdot" | "sudot" | "ummla" | "smmla" | "usmmla") {
        return "FEAT_I8MM";
    }
    if match_bf16(mnemonic) {
        return "FEAT_BF16";
    }
    if matches!(mnemonic, "abs" | "cnt" | "ctz" | "smax" | "umax" | "smin" | "umin") {
        return "FEAT_CSSC";
    }
    if let Some(rest) = mnemonic.strip_prefix("cpy").or_else(|| mnemonic.strip_prefix("set")) {
        if is_lower_alpha(rest) {
            return "FEAT_MOPS";
        }
    }
    if matches!(mnemonic, "ld64b" | "st64b" | "st64bv" | "st64b0" | "st64bv0") {
        return "FEAT_LS64";
    }
    if mnemonic == "tcancel" {
        return "FEAT_TME";
    }
    if let Some(rest) = mnemonic.strip_prefix("bc.") {
        if is_lower_alpha(rest) {
            return "FEAT_HBC";
        }
    }
    if scalable {
        "FEAT_SVE_OR_SME"
    } else {
        "UNATTRIBUTED"
    }
}

/// Hash-consed reduced decision diagram; leaf references carry `LEAF | value`.
#[derive(Default)]
pub struct Diagram {
    pub nodes: Vec<(u32, u32, u32)>,
    index: HashMap<(u32, u32, u32), u32>,
}

impl Diagram {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn make(&mut self, level: u32, low: u32, high: u32) -> u32 {
        if low == high {
            return low;
        }
        let key = (level, low, high);
        if let Some(&found) = self.index.get(&key) {
            return found;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(key);
        self.index.insert(key, id);
        id
    }

    fn level(&self, reference: u32) -> i32 {
        if reference & LEAF != 0 {
            -1
        } else {
            self.nodes[reference as usize].0 as i32
        }
    }

    fn split(&self, reference: u32, at: u32) -> (u32, u32) {
        if reference & LEAF != 0 || self.nodes[reference as usize].0 != at {
            (reference, reference)
        } else {
            let (_, low, high) = self.nodes[reference as usize];
            (low, high)
        }
    }
}

/// Coudert and Madre's `restrict`: a smaller diagram equal to `function`
/// wherever `care` is `LEAF | 1`. Outside the care set the result is arbitrary.
pub fn restrict(diagram: &mut Diagram, function: u32, care: u32) -> u32 {
    fn visit(
        diagram: &mut Diagram,
        function: u32,
        care: u32,
        memo: &mut HashMap<(u32, u32), Option<u32>>,
    ) -> Option<u32> {
        if care == LEAF {
            return None;
        }
        if care == (LEAF | 1) || function & LEAF != 0 {
            return Some(function);
        }
        let key = (function, care);
        if let Some(&cached) = memo.get(&key) {
            return cached;
        }
        let at = diagram.level(function).max(diagram.level(care)) as u32;
        let (f0, f1) = diagram.split(function, at);
        let (c0, c1) = diagram.split(care, at);
        let low = visit(diagram, f0, c0, memo);
        let high = visit(diagram, f1, c1, memo);
        let out = match (low, high) {
            (None, h) => h,
            (l, None) => l,
            (Some(l), Some(h)) => Some(diagram.make(at, l, h)),
        };
        memo.insert(key, out);
        out
    }
    let mut memo = HashMap::new();
    visit(diagram, function, care, &mut memo).unwrap_or(LEAF)
}

/// Verify whether two diagrams have equal leaves on every word where `care` is `LEAF | 1`.
pub fn agree(diagram: &Diagram, first: u32, second: u32, care: u32) -> bool {
    fn visit(
        diagram: &Diagram,
        a: u32,
        b: u32,
        c: u32,
        memo: &mut HashSet<(u32, u32, u32)>,
    ) -> bool {
        if c == LEAF || memo.contains(&(a, b, c)) {
            return true;
        }
        if a & LEAF != 0 && b & LEAF != 0 && c & LEAF != 0 {
            return a == b;
        }
        let at = diagram.level(a).max(diagram.level(b)).max(diagram.level(c)) as u32;
        memo.insert((a, b, c));
        let (a0, a1) = diagram.split(a, at);
        let (b0, b1) = diagram.split(b, at);
        let (c0, c1) = diagram.split(c, at);
        visit(diagram, a0, b0, c0, memo) && visit(diagram, a1, b1, c1, memo)
    }
    let mut memo = HashSet::new();
    visit(diagram, first, second, care, &mut memo)
}

/// Collect nodes reachable from `root`, renumbered so children precede parents.
pub fn reachable(diagram: &Diagram, root: u32) -> (Vec<(u32, u32, u32)>, u32) {
    let mut order = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![(root, false)];
    while let Some((reference, leaving)) = stack.pop() {
        if reference & LEAF != 0 {
            continue;
        }
        if leaving {
            order.push(reference);
            continue;
        }
        if !seen.insert(reference) {
            continue;
        }
        let (_, low, high) = diagram.nodes[reference as usize];
        stack.push((reference, true));
        stack.push((high, false));
        stack.push((low, false));
    }
    let mut number: HashMap<u32, u32> = HashMap::with_capacity(order.len());
    for (idx, &reference) in order.iter().enumerate() {
        number.insert(reference, idx as u32);
    }
    let rename = |r: u32| if r & LEAF != 0 { r } else { number[&r] };
    let nodes = order
        .iter()
        .map(|&r| {
            let (level, low, high) = diagram.nodes[r as usize];
            (level, rename(low), rename(high))
        })
        .collect();
    (nodes, rename(root))
}

/// Evaluate a renumbered diagram at a 32-bit word.
pub fn lookup(nodes: &[(u32, u32, u32)], root: u32, word: u32) -> u32 {
    let mut reference = root;
    while reference & LEAF == 0 {
        let (level, low, high) = nodes[reference as usize];
        reference = if (word >> level) & 1 != 0 { high } else { low };
    }
    reference & !LEAF
}

fn fmt_ref(reference: u32) -> String {
    if reference & LEAF != 0 {
        format!(".{:x}", reference & !LEAF)
    } else {
        format!("{reference:x}")
    }
}

/// Emit one `sosetta-table 1` text file and return `(nodes, renumbered_root)`.
pub fn emit(
    path: &Path,
    name: &str,
    diagram: &Diagram,
    root: u32,
    header: &[String],
) -> Result<(Vec<(u32, u32, u32)>, u32), String> {
    let (nodes, root) = reachable(diagram, root);
    let mut body = String::new();
    for &(level, low, high) in &nodes {
        let _ = writeln!(body, "{level:x} {} {}", fmt_ref(low), fmt_ref(high));
    }
    let mut lines: Vec<String> = vec![
        "sosetta-table 1".to_owned(),
        format!("name {name}"),
        "note generated by sosetta-tables; do not edit".to_owned(),
    ];
    lines.extend(header.iter().cloned());
    lines.push(format!("root {}", fmt_ref(root)));
    lines.push(format!("nodes {}", nodes.len()));
    lines.push(format!("body-sha256 {}", sha256_hex(body.as_bytes())));
    lines.push("---".to_owned());

    let mut out = lines.join("\n");
    out.push('\n');
    out.push_str(&body);
    fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok((nodes, root))
}

pub struct ChunkData {
    pub nodes: Vec<(u32, u32, u32)>,
    pub root: u32,
    pub worker: usize,
}

/// Chunk diagrams and bookkeeping facts loaded from one scan mode.
pub struct Scan {
    pub total_bits: u32,
    pub chunk_bits: u32,
    pub chunks: BTreeMap<u32, ChunkData>,
    pub worker_names: Vec<HashMap<u32, String>>,
    pub facts: BTreeMap<Vec<String>, u64>,
    pub vectors: Vec<(usize, u32, u64, u64)>,
}

fn parse_int_auto(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("bad hex int {s:?}: {e}"))
    } else {
        s.parse::<u64>().map_err(|e| format!("bad int {s:?}: {e}"))
    }
}

fn le_u32(raw: &[u8], at: usize) -> Result<u32, String> {
    let b: [u8; 4] = raw
        .get(at..at + 4)
        .ok_or_else(|| format!("truncated chunk data at {at:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

impl Scan {
    pub fn load(prefix: &Path, workers: usize) -> Result<Self, String> {
        Self::load_with_bits(prefix, workers, 32, CHUNK_BITS)
    }

    pub fn load_with_bits(
        prefix: &Path,
        workers: usize,
        total_bits: u32,
        chunk_bits: u32,
    ) -> Result<Self, String> {
        let mut chunks: BTreeMap<u32, ChunkData> = BTreeMap::new();
        let mut worker_names: Vec<HashMap<u32, String>> = Vec::with_capacity(workers);
        let mut facts: BTreeMap<Vec<String>, u64> = BTreeMap::new();
        let mut vectors: Vec<(usize, u32, u64, u64)> = Vec::new();

        for worker in 0..workers {
            let names_path = PathBuf::from(format!("{}-{worker}.names", prefix.display()));
            let names_text = fs::read_to_string(&names_path)
                .map_err(|e| format!("read {}: {e}", names_path.display()))?;
            let mut names = HashMap::new();
            for line in names_text.lines() {
                let fields: Vec<&str> = line.split('\t').collect();
                if fields.is_empty() {
                    continue;
                }
                if fields[0] == "#vector" {
                    if fields.len() != 5 {
                        return Err(format!("malformed #vector line: {line}"));
                    }
                    let form = parse_int_auto(fields[1])? as usize;
                    let word = parse_int_auto(fields[2])? as u32;
                    let first = parse_int_auto(fields[3])?;
                    let second = parse_int_auto(fields[4])?;
                    vectors.push((form, word, first, second));
                } else if let Some(tag) = fields[0].strip_prefix('#') {
                    if fields.len() < 2 {
                        return Err(format!("malformed fact line: {line}"));
                    }
                    let mut key = vec![tag.to_owned()];
                    for f in &fields[1..fields.len() - 1] {
                        key.push((*f).to_owned());
                    }
                    let val = fields[fields.len() - 1]
                        .parse::<u64>()
                        .map_err(|e| format!("bad fact count in {line:?}: {e}"))?;
                    *facts.entry(key).or_insert(0) += val;
                } else {
                    if fields.len() < 2 {
                        return Err(format!("malformed name line: {line}"));
                    }
                    let id = fields[0]
                        .parse::<u32>()
                        .map_err(|e| format!("bad name id in {line:?}: {e}"))?;
                    names.insert(id, fields[1].to_owned());
                }
            }
            worker_names.push(names);

            let chunks_path = PathBuf::from(format!("{}-{worker}.chunks", prefix.display()));
            let raw = fs::read(&chunks_path)
                .map_err(|e| format!("read {}: {e}", chunks_path.display()))?;
            let mut at = 0usize;
            while at < raw.len() {
                let magic = le_u32(&raw, at)?;
                let chunk = le_u32(&raw, at + 4)?;
                let count = le_u32(&raw, at + 8)? as usize;
                let root = le_u32(&raw, at + 12)?;
                if magic != 0x4B4E_4843 || chunks.contains_key(&chunk) {
                    return Err("malformed scan output".to_owned());
                }
                let mut nodes = Vec::with_capacity(count);
                for idx in 0..count {
                    let base = at + 16 + 12 * idx;
                    nodes.push((le_u32(&raw, base)?, le_u32(&raw, base + 4)?, le_u32(&raw, base + 8)?));
                }
                at += 16 + 12 * count;
                chunks.insert(chunk, ChunkData { nodes, root, worker });
            }
        }

        let expected_chunks = 1usize << (total_bits - chunk_bits);
        if chunks.len() != expected_chunks
            || chunks.keys().enumerate().any(|(idx, &k)| k as usize != idx)
        {
            return Err("a scan does not cover every word".to_owned());
        }
        let target_mismatches = facts
            .get(&vec!["target_mismatches".to_owned()])
            .copied()
            .ok_or_else(|| "scan output missing #target_mismatches".to_owned())?;
        if target_mismatches != 0 {
            return Err("a decoder printed a branch target that differs from its encoding".to_owned());
        }
        let form_mismatches = facts
            .get(&vec!["form_mismatches".to_owned()])
            .copied()
            .unwrap_or(0);
        if form_mismatches != 0 {
            return Err("a decoder printed an operand that differs from the field the core reads".to_owned());
        }
        Ok(Scan {
            total_bits,
            chunk_bits,
            chunks,
            worker_names,
            facts,
            vectors,
        })
    }

    pub fn fact(&self, key: &[&str]) -> u64 {
        let owned: Vec<String> = key.iter().map(|s| (*s).to_owned()).collect();
        self.facts.get(&owned).copied().unwrap_or(0)
    }

    /// Join all chunks into one diagram over bits `(total_bits - 1)..0`.
    pub fn join<F>(&self, diagram: &mut Diagram, mut leaf: F) -> Result<u32, String>
    where
        F: FnMut(u32, &HashMap<u32, String>) -> Result<u32, String>,
    {
        let mut layer: Vec<u32> = Vec::with_capacity(self.chunks.len());
        for chunk_idx in 0..self.chunks.len() as u32 {
            let chunk = &self.chunks[&chunk_idx];
            let names = &self.worker_names[chunk.worker];
            let mut local: Vec<u32> = Vec::with_capacity(chunk.nodes.len());
            let mut cache: HashMap<u32, u32> = HashMap::new();

            let mut resolve_ref = |reference: u32, local: &[u32]| -> Result<u32, String> {
                if reference & LEAF != 0 {
                    let val = reference & !LEAF;
                    if let Some(&mapped) = cache.get(&val) {
                        return Ok(mapped);
                    }
                    let out = LEAF | leaf(val, names)?;
                    cache.insert(val, out);
                    Ok(out)
                } else {
                    local
                        .get(reference as usize)
                        .copied()
                        .ok_or_else(|| format!("chunk {chunk_idx} references out-of-range node {reference}"))
                }
            };

            for &(level, low, high) in &chunk.nodes {
                let l = resolve_ref(low, &local)?;
                let h = resolve_ref(high, &local)?;
                local.push(diagram.make(level, l, h));
            }
            layer.push(resolve_ref(chunk.root, &local)?);
        }

        for level in self.chunk_bits..self.total_bits {
            let mut next = Vec::with_capacity(layer.len() / 2);
            for pair in layer.chunks_exact(2) {
                next.push(diagram.make(level, pair[0], pair[1]));
            }
            layer = next;
        }
        Ok(layer[0])
    }
}

pub fn decoder_identity(scanner: &Path) -> Result<Vec<String>, String> {
    let out = Command::new(scanner)
        .arg("versions")
        .output()
        .map_err(|e| format!("run {} versions: {e}", scanner.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} versions exited with {}",
            scanner.display(),
            out.status
        ));
    }
    let stdout = String::from_utf8(out.stdout)
        .map_err(|_| "scanner versions output is not UTF-8".to_owned())?;
    Ok(stdout
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect())
}

pub fn scan_inputs_json(
    scanner: &Path,
    scanner_source: &Path,
    target_mattr: &str,
    workers: usize,
) -> Result<(Json, Vec<String>, String, String), String> {
    let scanner_bytes = fs::read(scanner)
        .map_err(|e| format!("read {}: {e}", scanner.display()))?;
    let source_bytes = fs::read(scanner_source)
        .map_err(|e| format!("read {}: {e}", scanner_source.display()))?;
    let scanner_sha256 = sha256_hex(&scanner_bytes);
    let source_sha256 = sha256_hex(&source_bytes);
    let decoders = decoder_identity(scanner)?;

    let obj = Json::object()
        .with("chunk_bits", CHUNK_BITS)
        .with("decoders", Json::List(decoders.iter().cloned().map(Json::from).collect()))
        .with("scanner_sha256", scanner_sha256.as_str())
        .with("scanner_source_sha256", source_sha256.as_str())
        .with("target_features", target_mattr)
        .with("walk_features", WALK_FEATURES)
        .with("wide_features", WIDE_FEATURES)
        .with("workers", workers);
    Ok((obj, decoders, source_sha256, scanner_sha256))
}

pub fn run_scans(
    scanner: &Path,
    scanner_source: &Path,
    work: &Path,
    target_mattr: &str,
    workers: usize,
) -> Result<(Vec<String>, String, String), String> {
    fs::create_dir_all(work).map_err(|e| format!("mkdir {}: {e}", work.display()))?;
    let (inputs, decoders, source_sha, bin_sha) =
        scan_inputs_json(scanner, scanner_source, target_mattr, workers)?;
    let num_chunks = (1u64 << (32 - CHUNK_BITS)).to_string();

    let mut launched: Vec<(&str, std::process::Child)> = Vec::new();
    let mut ran_modes: BTreeSet<&str> = BTreeSet::new();

    for mode in ["walk", "target", "writes"] {
        let record_path = work.join(format!("{mode}.inputs.json"));
        let mut outputs = Vec::with_capacity(workers * 2);
        for w in 0..workers {
            outputs.push(work.join(format!("{mode}-{w}.chunks")));
            outputs.push(work.join(format!("{mode}-{w}.names")));
        }
        if record_path.exists() || outputs.iter().any(|p| p.exists()) {
            let valid = record_path.exists()
                && outputs.iter().all(|p| p.exists())
                && fs::read_to_string(&record_path)
                    .ok()
                    .and_then(|t| Json::parse(&t).ok())
                    .as_ref()
                    == Some(&inputs);
            if !valid {
                return Err(format!(
                    "{} holds {mode} scan outputs made from other inputs or left incomplete; use a new --work",
                    work.display()
                ));
            }
            continue;
        }
        ran_modes.insert(mode);
        for w in 0..workers {
            let prefix = work.join(format!("{mode}-{w}"));
            let child = Command::new(scanner)
                .args([
                    mode,
                    target_mattr,
                    WALK_FEATURES,
                    WIDE_FEATURES,
                    &w.to_string(),
                    &workers.to_string(),
                    &num_chunks,
                    &prefix.to_string_lossy(),
                ])
                .spawn()
                .map_err(|e| format!("spawn {mode} worker {w}: {e}"))?;
            launched.push((mode, child));
        }
    }

    for (mode, mut child) in launched {
        let status = child
            .wait()
            .map_err(|e| format!("wait {mode} worker: {e}"))?;
        if !status.success() {
            return Err(format!("the {mode} scan failed ({status})"));
        }
    }
    for mode in ran_modes {
        let record_path = work.join(format!("{mode}.inputs.json"));
        fs::write(&record_path, inputs.pretty() + "\n")
            .map_err(|e| format!("write {}: {e}", record_path.display()))?;
    }
    Ok((decoders, source_sha, bin_sha))
}

pub struct TargetRecord {
    pub name: String,
    pub sha256: String,
    pub llvm_mattr: String,
    pub architecture: String,
    pub features: Vec<String>,
    pub observed_grade: String,
    pub described_grade: String,
}

fn get_str<'a>(obj: &'a Json, key: &str) -> Result<&'a str, String> {
    match obj.get(key) {
        Some(Json::Str(s)) => Ok(s.as_str()),
        _ => Err(format!("target catalog missing string field {key:?}")),
    }
}

pub fn load_target_record(catalog_text: &str, target_name: &str) -> Result<TargetRecord, String> {
    let root = Json::parse(catalog_text)?;
    let targets = root
        .get("targets")
        .ok_or_else(|| "catalog missing 'targets'".to_owned())?;
    let record = targets
        .get(target_name)
        .ok_or_else(|| format!("unknown target {target_name:?} in catalog"))?;
    let record_sha256 = sha256_hex(record.canonical().as_bytes());
    let llvm_mattr = get_str(record, "llvm_mattr")?.to_owned();
    let architecture = get_str(record, "architecture")?.to_owned();
    let features = match record.get("features") {
        Some(Json::List(items)) => items
            .iter()
            .map(|v| match v {
                Json::Str(s) => Ok(s.clone()),
                _ => Err("target features must be strings".to_owned()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("target record missing 'features' list".to_owned()),
    };
    let observed_grade = get_str(
        record.get("observed").ok_or("target record missing 'observed'")?,
        "grade",
    )?
    .to_owned();
    let described_grade = get_str(
        record.get("described").ok_or("target record missing 'described'")?,
        "grade",
    )?
    .to_owned();
    Ok(TargetRecord {
        name: target_name.to_owned(),
        sha256: record_sha256,
        llvm_mattr,
        architecture,
        features,
        observed_grade,
        described_grade,
    })
}

pub struct BuildSummary {
    pub walk: usize,
    pub writes: usize,
    pub target: usize,
    pub names: usize,
    pub mnemonics: usize,
    pub pac_names: usize,
    pub features: usize,
    pub write_values: usize,
}

impl BuildSummary {
    pub fn to_json(&self) -> Json {
        Json::object()
            .with("features", self.features)
            .with("mnemonics", self.mnemonics)
            .with("names", self.names)
            .with("pac_names", self.pac_names)
            .with("target", self.target)
            .with("walk", self.walk)
            .with("write_values", self.write_values)
            .with("writes", self.writes)
    }
}

/// Reduce and emit all four tables (`walk.table`, `writes.table`, `<target>.table`,
/// `<target>.names.table`) from already-loaded scans.
pub fn reduce_and_emit(
    walk: &Scan,
    target: &Scan,
    writes: &Scan,
    record: &TargetRecord,
    source_header: &[String],
    output_dir: &Path,
) -> Result<BuildSummary, String> {
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("mkdir {}: {e}", output_dir.display()))?;
    let mut diagram = Diagram::new();

    // 1. walk.table
    let mut pac_names: HashMap<String, u32> = HashMap::new();
    let walk_root = walk.join(&mut diagram, |value, names| {
        let name_idx = value >> 10;
        let identifier = if name_idx != 0 {
            let text = names
                .get(&(name_idx - 1))
                .ok_or_else(|| format!("missing walk pac-name id {}", name_idx - 1))?;
            let next = (pac_names.len() as u32) + 1;
            *pac_names.entry(text.clone()).or_insert(next)
        } else {
            0
        };
        Ok((value & 0x3FF) | (identifier << 10))
    })?;

    let walk_flow = walk.join(&mut diagram, |v, _| Ok(v & 15))?;
    let target_flow = target.join(&mut diagram, |v, _| Ok(v & 15))?;
    if walk_flow != target_flow {
        return Err("the walk and target scans disagree on flow".to_owned());
    }
    if pac_names.len() >= 256 {
        return Err("more pointer-authentication mnemonics than the layout holds".to_owned());
    }

    let mut walk_header = source_header.to_vec();
    walk_header.push("layout flow:4 form:4 exclusive:2 pac-name:8".to_owned());
    for (idx, name) in FLOW.iter().enumerate() {
        walk_header.push(format!("legend flow {idx} {name}"));
    }
    for (idx, name) in FORM.iter().enumerate() {
        walk_header.push(format!("legend form {idx} {name}"));
    }
    for (idx, name) in EXCLUSIVE.iter().enumerate() {
        walk_header.push(format!("legend exclusive {idx} {name}"));
    }
    let mut pac_sorted: Vec<(&String, &u32)> = pac_names.iter().collect();
    pac_sorted.sort_by_key(|&(_, id)| *id);
    for (name, id) in pac_sorted {
        walk_header.push(format!("legend pac-name {id} {name}"));
    }
    for idx in 0..FLOW.len() {
        let key_idx = idx.to_string();
        walk_header.push(format!("count flow {idx} {}", walk.fact(&["flow", &key_idx])));
    }
    for idx in 0..FORM.len() {
        let key_idx = idx.to_string();
        walk_header.push(format!("count form {idx} {}", walk.fact(&["form", &key_idx])));
    }
    let mut by_form: BTreeMap<usize, Vec<(u32, u64, u64)>> = BTreeMap::new();
    let unique_vecs: BTreeSet<(usize, u32, u64, u64)> = walk.vectors.iter().copied().collect();
    for (form, word, first, second) in unique_vecs {
        by_form.entry(form).or_default().push((word, first, second));
    }
    for (form, rows) in by_form {
        let form_name = FORM
            .get(form)
            .ok_or_else(|| format!("vector references unknown form index {form}"))?;
        let step = (rows.len() / 48).max(1);
        for &(word, first, second) in rows.iter().step_by(step) {
            walk_header.push(format!("vector {form_name} {word:#x} {first:#x} {second:#x}"));
        }
    }
    let (walk_nodes, _) = emit(&output_dir.join("walk.table"), "walk", &diagram, walk_root, &walk_header)?;

    // 2. writes.table
    let mut write_values: HashMap<u64, u32> = HashMap::new();
    let writes_root = writes.join(&mut diagram, |value, names| {
        let hex_mask = names
            .get(&value)
            .ok_or_else(|| format!("missing writes mask id {value}"))?;
        let mask = u64::from_str_radix(hex_mask, 16)
            .map_err(|e| format!("bad hex write mask {hex_mask:?}: {e}"))?;
        let next = write_values.len() as u32;
        Ok(*write_values.entry(mask).or_insert(next))
    })?;
    let mut writes_header = source_header.to_vec();
    writes_header.push("layout value:16".to_owned());
    writes_header.push(
        "note a value is a mask: bit 32 known, bit 31 NZCV, bits 30..0 x30..x0 written".to_owned(),
    );
    let mut wv_sorted: Vec<(&u64, &u32)> = write_values.iter().collect();
    wv_sorted.sort_by_key(|&(_, id)| *id);
    for (val, id) in wv_sorted {
        writes_header.push(format!("legend value {id} {val:x}"));
    }
    let (writes_nodes, _) = emit(
        &output_dir.join("writes.table"),
        "writes",
        &diagram,
        writes_root,
        &writes_header,
    )?;

    // 3. <target>.table
    let status_idx = |name: &str| STATUS.iter().position(|&s| s == name).unwrap() as u32;
    let mut features: HashMap<&'static str, u32> = HashMap::new();
    let target_root = target.join(&mut diagram, |value, names| {
        let kind = (value >> 4) & 7;
        let payload = value >> 8;
        match kind {
            0 => Ok(status_idx("native")),
            1 => Ok(status_idx("privileged")),
            2 => Ok(status_idx("unknown")),
            3 => Ok(status_idx("system")),
            4 | 5 => {
                let feature = if kind == 4 {
                    fixed_feature(payload)?
                } else {
                    let mnem = names
                        .get(&(payload >> 1))
                        .ok_or_else(|| format!("missing target mnemonic id {}", payload >> 1))?;
                    attribute(mnem, (payload & 1) != 0)
                };
                let next = (features.len() as u32) + 1;
                let fid = *features.entry(feature).or_insert(next);
                Ok(status_idx("foreign") | (fid << 3))
            }
            _ => Err(format!("unexpected target scan leaf kind {kind}")),
        }
    })?;

    let mut target_header = source_header.to_vec();
    target_header.push(format!("target {}", record.name));
    target_header.push(format!("target-sha256 {}", record.sha256));
    target_header.push(format!("target-features {}", record.llvm_mattr));
    target_header.push(format!("target-architecture {}", record.architecture));
    for f in &record.features {
        target_header.push(format!("target-feature {f}"));
    }
    target_header.push(format!("target-observed-grade {}", record.observed_grade));
    target_header.push(format!("target-described-grade {}", record.described_grade));
    target_header.push("layout status:3 feature:8".to_owned());
    target_header.push(
        "note system-class words (bits 31:22 = 1101010100) are classified by the core's EL0 allow-list, not by this table".to_owned(),
    );
    for (idx, name) in STATUS.iter().enumerate() {
        target_header.push(format!("legend status {idx} {name}"));
    }
    let mut feat_sorted: Vec<(&&'static str, &u32)> = features.iter().collect();
    feat_sorted.sort_by_key(|&(_, id)| *id);
    for (name, id) in feat_sorted {
        target_header.push(format!("legend feature {id} {name}"));
    }
    let (target_nodes, _) = emit(
        &output_dir.join(format!("{}.table", record.name)),
        &format!("target {}", record.name),
        &diagram,
        target_root,
        &target_header,
    )?;

    // 4. <target>.names.table (restricted by care set)
    let mut mnemonics: HashMap<String, u32> = HashMap::new();
    let named = target.join(&mut diagram, |value, names| {
        if (value >> 4) & 7 != 5 {
            return Ok(0);
        }
        let mnem = names
            .get(&(value >> 9))
            .ok_or_else(|| format!("missing named mnemonic id {}", value >> 9))?;
        let next = (mnemonics.len() as u32) + 1;
        Ok(*mnemonics.entry(mnem.clone()).or_insert(next))
    })?;
    let care = target.join(&mut diagram, |value, _| Ok(u32::from(((value >> 4) & 7) == 5)))?;
    let names_root = restrict(&mut diagram, named, care);
    if !agree(&diagram, names_root, named, care) {
        return Err("the restricted mnemonic table differs on a foreign word".to_owned());
    }

    let mut names_header = source_header.to_vec();
    names_header.push(format!("target {}", record.name));
    names_header.push(format!("target-sha256 {}", record.sha256));
    names_header.push("layout name:16".to_owned());
    names_header.push(format!(
        "note defined only for words {}.table marks foreign by LLVM's mnemonic",
        record.name
    ));
    let mut mnem_sorted: Vec<(&String, &u32)> = mnemonics.iter().collect();
    mnem_sorted.sort_by_key(|&(_, id)| *id);
    for (name, id) in mnem_sorted {
        names_header.push(format!("legend name {id} {name}"));
    }
    let (names_nodes, _) = emit(
        &output_dir.join(format!("{}.names.table", record.name)),
        &format!("names {}", record.name),
        &diagram,
        names_root,
        &names_header,
    )?;

    Ok(BuildSummary {
        walk: walk_nodes.len(),
        writes: writes_nodes.len(),
        target: target_nodes.len(),
        names: names_nodes.len(),
        mnemonics: mnemonics.len(),
        pac_names: pac_names.len(),
        features: features.len(),
        write_values: write_values.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sosetta_core::tables::Table;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sosetta-tables-{tag}-{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Build one chunk BDD over bits `(chunk_bits - 1)..0` from explicit per-word leaves.
    fn encode_chunk(chunk_id: u32, leaves: &[u32], chunk_bits: u32) -> Vec<u8> {
        assert_eq!(leaves.len(), 1usize << chunk_bits);
        let mut diag = Diagram::new();
        let mut layer: Vec<u32> = leaves.iter().map(|&v| LEAF | v).collect();
        for level in 0..chunk_bits {
            let mut next = Vec::with_capacity(layer.len() / 2);
            for pair in layer.chunks_exact(2) {
                next.push(diag.make(level, pair[0], pair[1]));
            }
            layer = next;
        }
        let (nodes, root) = reachable(&diag, layer[0]);
        let mut out = Vec::with_capacity(16 + 12 * nodes.len());
        out.extend_from_slice(&0x4B4E_4843u32.to_le_bytes());
        out.extend_from_slice(&chunk_id.to_le_bytes());
        out.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
        out.extend_from_slice(&root.to_le_bytes());
        for (level, low, high) in nodes {
            out.extend_from_slice(&level.to_le_bytes());
            out.extend_from_slice(&low.to_le_bytes());
            out.extend_from_slice(&high.to_le_bytes());
        }
        out
    }

    #[test]
    fn attribute_maps_all_feature_families_and_fallbacks() {
        let cases = [
            ("pacia171615", false, "FEAT_PAuth_LR"),
            ("autibsppc", false, "FEAT_PAuth_LR"),
            ("autiasppcr", false, "FEAT_PAuth_LR"),
            ("pacnbibsppc", false, "FEAT_PAuth_LR"),
            ("retabsppcr", false, "FEAT_PAuth_LR"),
            ("pacia", false, "FEAT_PAuth"),
            ("pacdzb", false, "FEAT_PAuth"),
            ("autiza", false, "FEAT_PAuth"),
            ("xpaci", false, "FEAT_PAuth"),
            ("pacga", false, "FEAT_PAuth"),
            ("blraa", false, "FEAT_PAuth"),
            ("brabz", false, "FEAT_PAuth"),
            ("eretaa", false, "FEAT_PAuth"),
            ("retab", false, "FEAT_PAuth"),
            ("ldraa", false, "FEAT_PAuth"),
            ("fjcvtzs", false, "FEAT_JSCVT"),
            ("fcmla", false, "FEAT_FCMA"),
            ("fcadd", false, "FEAT_FCMA"),
            ("ldapur", false, "FEAT_LRCPC2"),
            ("ldapursb", false, "FEAT_LRCPC2"),
            ("stlurh", false, "FEAT_LRCPC2"),
            ("rmif", false, "FEAT_FlagM"),
            ("setf8", false, "FEAT_FlagM"),
            ("setf16", false, "FEAT_FlagM"),
            ("frint32z", false, "FEAT_FRINTTS"),
            ("frint64x", false, "FEAT_FRINTTS"),
            ("eor3", false, "FEAT_SHA3"),
            ("bcax", false, "FEAT_SHA3"),
            ("rax1", false, "FEAT_SHA3"),
            ("xar", false, "FEAT_SHA3"),
            ("sha512h2", false, "FEAT_SHA512"),
            ("sha512su0", false, "FEAT_SHA512"),
            ("sm3ss1", false, "FEAT_SM3"),
            ("sm3tt2b", false, "FEAT_SM3"),
            ("sm3partw1", false, "FEAT_SM3"),
            ("sm4e", false, "FEAT_SM4"),
            ("sm4ekey", false, "FEAT_SM4"),
            ("fmlal2", false, "FEAT_FHM"),
            ("fmlsl", false, "FEAT_FHM"),
            ("irg", false, "FEAT_MTE"),
            ("subps", false, "FEAT_MTE"),
            ("stz2g", false, "FEAT_MTE"),
            ("stzgm", false, "FEAT_MTE"),
            ("usdot", false, "FEAT_I8MM"),
            ("usmmla", false, "FEAT_I8MM"),
            ("bfdot", false, "FEAT_BF16"),
            ("bfmlalt", false, "FEAT_BF16"),
            ("bfcvtn2", false, "FEAT_BF16"),
            ("abs", false, "FEAT_CSSC"),
            ("ctz", false, "FEAT_CSSC"),
            ("smax", false, "FEAT_CSSC"),
            ("cpyfp", false, "FEAT_MOPS"),
            ("setge", false, "FEAT_MOPS"),
            ("ld64b", false, "FEAT_LS64"),
            ("st64bv0", false, "FEAT_LS64"),
            ("tcancel", false, "FEAT_TME"),
            ("bc.eq", false, "FEAT_HBC"),
            ("addvl", true, "FEAT_SVE_OR_SME"),
            ("mystery", false, "UNATTRIBUTED"),
        ];
        for (mnem, scalable, expected) in cases {
            assert_eq!(attribute(mnem, scalable), expected, "mnemonic={mnem}");
        }
    }

    #[test]
    fn synthetic_chunk_join_restrict_and_core_table_parse_roundtrip() {
        // 8-bit synthetic space split into 4 chunks of 6 bits (64 words/chunk) across 2 workers.
        let dir = temp_dir("roundtrip");
        let work = dir.join("work");
        let out = dir.join("out");
        fs::create_dir_all(&work).unwrap();

        let total_bits = 8u32;
        let chunk_bits = 6u32;
        let workers = 2usize;

        // Build per-word expected values across 0..256:
        // flow = 1 (straight) for most, 4 (b) for multiples of 16, 0 (undecodable) for w % 64 == 63
        // walk leaf: flow(4) | form(4)<<4 | excl(2)<<8 | pac_name(8)<<10
        // target leaf: flow(4) | kind(3)<<4 | payload<<8
        // writes leaf: index into mask names
        let mut walk_chunks = [Vec::new(), Vec::new()];
        let mut target_chunks = [Vec::new(), Vec::new()];
        let mut writes_chunks = [Vec::new(), Vec::new()];

        let mut flow_counts = [0u64; 11];
        let mut form_counts = [0u64; 12];

        for chunk in 0u32..4 {
            let w_idx = (chunk as usize) % workers;
            let mut w_leaves = Vec::with_capacity(64);
            let mut t_leaves = Vec::with_capacity(64);
            let mut r_leaves = Vec::with_capacity(64);
            for local in 0u32..64 {
                let word = (chunk << chunk_bits) | local;
                let flow = if local == 63 {
                    0
                } else if word % 16 == 0 {
                    4
                } else {
                    1
                };
                let form = if word == 5 { 1 } else { 0 };
                let pac_id = if word == 10 { 1 } else { 0 }; // name 0 = "pacia"
                flow_counts[flow as usize] += 1;
                form_counts[form as usize] += 1;
                w_leaves.push(flow | (form << 4) | (pac_id << 10));

                // target: word 10 -> foreign by name 0 ("pacia"), word 20 -> foreign fixed 2 (APPLE_AMX),
                // word 30 -> foreign by name 1 ("eor3"), word 40 -> scalable name 2 ("addvl"), else native (kind 0)
                let t_leaf = match word {
                    10 => flow | (5 << 4) | ((0 << 1) << 8),
                    20 => flow | (4 << 4) | (2 << 8),
                    30 => flow | (5 << 4) | ((1 << 1) << 8),
                    40 => flow | (5 << 4) | (((2 << 1) | 1) << 8),
                    _ => flow,
                };
                t_leaves.push(t_leaf);

                // writes: even -> mask id 0 ("100000001"), odd -> mask id 1 ("180000000")
                r_leaves.push(word & 1);
            }
            walk_chunks[w_idx].extend_from_slice(&encode_chunk(chunk, &w_leaves, chunk_bits));
            target_chunks[w_idx].extend_from_slice(&encode_chunk(chunk, &t_leaves, chunk_bits));
            writes_chunks[w_idx].extend_from_slice(&encode_chunk(chunk, &r_leaves, chunk_bits));
        }

        for w in 0..workers {
            fs::write(work.join(format!("walk-{w}.chunks")), &walk_chunks[w]).unwrap();
            fs::write(work.join(format!("target-{w}.chunks")), &target_chunks[w]).unwrap();
            fs::write(work.join(format!("writes-{w}.chunks")), &writes_chunks[w]).unwrap();

            let mut walk_names = String::from("0\tpacia\n#target_mismatches\t0\n#form_mismatches\t0\n");
            if w == 0 {
                for (i, c) in flow_counts.iter().enumerate() {
                    let _ = writeln!(walk_names, "#flow\t{i}\t{c}");
                }
                for (i, c) in form_counts.iter().enumerate() {
                    let _ = writeln!(walk_names, "#form\t{i}\t{c}");
                }
                walk_names.push_str("#vector\t1\t0x5\t0x0\t0x1000\n");
            }
            fs::write(work.join(format!("walk-{w}.names")), walk_names).unwrap();
            fs::write(
                work.join(format!("target-{w}.names")),
                "0\tpacia\n1\teor3\n2\taddvl\n#target_mismatches\t0\n#form_mismatches\t0\n",
            )
            .unwrap();
            fs::write(
                work.join(format!("writes-{w}.names")),
                "0\t100000001\n1\t180000000\n#target_mismatches\t0\n",
            )
            .unwrap();
        }

        let walk = Scan::load_with_bits(&work.join("walk"), workers, total_bits, chunk_bits).unwrap();
        let target = Scan::load_with_bits(&work.join("target"), workers, total_bits, chunk_bits).unwrap();
        let writes = Scan::load_with_bits(&work.join("writes"), workers, total_bits, chunk_bits).unwrap();

        let record = load_target_record(sosetta_core::target::CATALOG, "sm8250-kryo585").unwrap();
        let source_header = vec![
            "decoder synthetic 1.0".to_owned(),
            "check target-mismatches 0".to_owned(),
            "check form-mismatches 0".to_owned(),
        ];

        let summary = reduce_and_emit(&walk, &target, &writes, &record, &source_header, &out).unwrap();
        assert_eq!(summary.pac_names, 1);
        assert_eq!(summary.mnemonics, 3);
        assert_eq!(summary.features, 4); // PAuth, APPLE_AMX, SHA3, SVE_OR_SME
        assert_eq!(summary.write_values, 2);

        // Parse EVERY emitted table through sosetta-core's real Table::parse verifier!
        let walk_tbl = Table::parse(&fs::read_to_string(out.join("walk.table")).unwrap()).unwrap();
        let writes_tbl = Table::parse(&fs::read_to_string(out.join("writes.table")).unwrap()).unwrap();
        let target_tbl = Table::parse(&fs::read_to_string(out.join("sm8250-kryo585.table")).unwrap()).unwrap();
        let names_tbl = Table::parse(&fs::read_to_string(out.join("sm8250-kryo585.names.table")).unwrap()).unwrap();

        // Check exact lookups on every word in 0..256
        assert_eq!(walk_tbl.lookup(0) & 0xF, 4);
        assert_eq!(walk_tbl.lookup(5) >> 4 & 0xF, 1);
        assert_eq!(walk_tbl.lookup(10) >> 10, 1);
        assert_eq!(walk_tbl.lookup(63) & 0xF, 0);

        let w0 = writes_tbl.lookup(0);
        let w1 = writes_tbl.lookup(1);
        assert_ne!(w0, w1);
        for word in 0u32..256 {
            assert_eq!(writes_tbl.lookup(word), if word & 1 == 0 { w0 } else { w1 });
        }

        // Foreign words in target.table have status == 1 ("foreign") and distinct feature ids
        for word in [10u32, 20, 30, 40] {
            assert_eq!(target_tbl.lookup(word) & 7, 1, "word {word} should be foreign");
        }
        assert_eq!(target_tbl.lookup(11) & 7, 0);

        // Restricted names.table must return exact mnemonic IDs on care words (10, 30, 40)
        let n10 = names_tbl.lookup(10);
        let n30 = names_tbl.lookup(30);
        let n40 = names_tbl.lookup(40);
        assert!(n10 != 0 && n30 != 0 && n40 != 0);
        assert_ne!(n10, n30);
        assert_ne!(n30, n40);
        assert_ne!(n10, n40);
        assert!(summary.names <= 8, "restricted diagram should stay tiny, got {}", summary.names);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_zero_mismatches_are_refused() {
        let dir = temp_dir("mismatch");
        fs::write(dir.join("walk-0.chunks"), encode_chunk(0, &[0; 4], 2)).unwrap();
        fs::write(dir.join("walk-0.names"), "#target_mismatches\t1\n").unwrap();
        let err = Scan::load_with_bits(&dir.join("walk"), 1, 2, 2).err().unwrap();
        assert!(err.contains("branch target"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
