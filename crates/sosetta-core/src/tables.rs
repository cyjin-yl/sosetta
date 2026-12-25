// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Decision tables derived from the pinned decoders.
//!
//! Sosetta's code proof was written against two disassemblers: Capstone
//! decides what the control-flow walk sees and LLVM decides what a target CPU
//! implements. This crate links neither. `scripts/sosetta_tables` asks both
//! about every one of the 2^32 instruction words and stores the answers as
//! reduced decision diagrams; this module reads them.
//!
//! A node tests one bit of the word and names two successors. A leaf is a
//! small integer whose bit fields the table header lays out and names. The
//! header also records which decoders and feature sets produced the table and
//! the consistency counts of the scan, all of which must be zero.

use std::fmt;
use std::sync::OnceLock;

use crate::sha256::sha256_hex;

const LEAF: u32 = 1 << 31;
const TOP_BITS: u32 = 12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableError(pub String);

impl fmt::Display for TableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TableError {}

fn fail<T>(message: impl Into<String>) -> Result<T, TableError> {
    Err(TableError(message.into()))
}

#[derive(Clone, Copy)]
struct Node {
    level: u32,
    low: u32,
    high: u32,
}

/// One decision diagram over the 32 bits of an instruction word.
pub struct Table {
    nodes: Vec<Node>,
    root: u32,
    /// Where each value of the top twelve bits leads, so a lookup starts there.
    top: Vec<u32>,
    header: Vec<(String, String)>,
}

fn reference(text: &str, limit: usize) -> Result<u32, TableError> {
    let (leaf, digits) = match text.strip_prefix('.') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let value = u32::from_str_radix(digits, 16).map_err(|_| TableError(format!("bad table reference {text:?}")))?;
    if leaf {
        if value & LEAF != 0 {
            return fail("table leaf value is too large");
        }
        Ok(value | LEAF)
    } else if (value as usize) < limit {
        Ok(value)
    } else {
        fail("table node refers to a later node")
    }
}

impl Table {
    /// Parse and check a table: every node refers only to earlier nodes that
    /// test lower bits, so every lookup ends, and the body matches its digest.
    pub fn parse(text: &str) -> Result<Table, TableError> {
        let Some((head, body)) = text.split_once("\n---\n") else { return fail("table has no body") };
        let mut header = Vec::new();
        for line in head.lines() {
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            header.push((key.to_owned(), value.to_owned()));
        }
        let field = |key: &str| header.iter().find(|(name, _)| name == key).map(|(_, value)| value.as_str());
        if field("sosetta-table") != Some("1") {
            return fail("not a Sosetta decision table");
        }
        if field("body-sha256") != Some(sha256_hex(body.as_bytes()).as_str()) {
            return fail("table body differs from its recorded digest");
        }
        for (key, value) in &header {
            if key == "check" && !value.ends_with(" 0") {
                return fail(format!("table records a failed consistency check: {value}"));
            }
        }
        let mut nodes: Vec<Node> = Vec::new();
        for line in body.lines() {
            let mut parts = line.split(' ');
            let (Some(level), Some(low), Some(high), None) = (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return fail("malformed table node");
            };
            let level = u32::from_str_radix(level, 16).ok().filter(|&level| level < 32)
                .ok_or_else(|| TableError("bad table level".into()))?;
            let (low, high) = (reference(low, nodes.len())?, reference(high, nodes.len())?);
            for child in [low, high] {
                if child & LEAF == 0 && nodes[child as usize].level >= level {
                    return fail("table node order is not strictly descending");
                }
            }
            if low == high {
                return fail("table is not reduced");
            }
            nodes.push(Node { level, low, high });
        }
        if field("nodes").and_then(|count| count.parse::<usize>().ok()) != Some(nodes.len()) {
            return fail("table node count differs from its header");
        }
        let root = reference(field("root").unwrap_or(""), nodes.len())?;
        let mut table = Table { nodes, root, top: Vec::new(), header };
        table.top = (0..1u32 << TOP_BITS).map(|prefix| table.descend(prefix << (32 - TOP_BITS), 32 - TOP_BITS)).collect();
        Ok(table)
    }

    /// Follow `word` from the root while the tested bit is at or above `floor`.
    fn descend(&self, word: u32, floor: u32) -> u32 {
        let mut at = self.root;
        while at & LEAF == 0 {
            let node = &self.nodes[at as usize];
            if node.level < floor {
                break;
            }
            at = if word >> node.level & 1 != 0 { node.high } else { node.low };
        }
        at
    }

    /// The leaf value for one instruction word.
    #[inline]
    pub fn lookup(&self, word: u32) -> u32 {
        let mut at = self.top[(word >> (32 - TOP_BITS)) as usize];
        while at & LEAF == 0 {
            let node = &self.nodes[at as usize];
            at = if word >> node.level & 1 != 0 { node.high } else { node.low };
        }
        at & !LEAF
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Header values recorded under `key`, in file order.
    pub fn header<'a>(&'a self, key: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.header.iter().filter(move |(name, _)| name == key).map(|(_, value)| value.as_str())
    }

    /// Names of one leaf field's values, indexed by value; gaps are empty.
    pub fn legend(&self, field: &str) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for entry in self.header("legend") {
            let mut parts = entry.splitn(3, ' ');
            if parts.next() != Some(field) {
                continue;
            }
            if let (Some(index), Some(name)) = (parts.next().and_then(|index| index.parse::<usize>().ok()), parts.next()) {
                if names.len() <= index {
                    names.resize(index + 1, "");
                }
                names[index] = name;
            }
        }
        names
    }

    /// How many of the words with `word & mask == value` have a leaf accepted by `wanted`.
    ///
    /// The count follows the diagram, not the words, so a statement about all
    /// 2^32 encodings is checked in the time it takes to visit the nodes.
    pub fn count(&self, mask: u32, value: u32, wanted: impl Fn(u32) -> bool) -> u64 {
        let mut memo: Vec<Option<u64>> = vec![None; self.nodes.len()];
        // The number of bits in [to, from) that the mask leaves open: bits a path skipped.
        fn free(mask: u32, from: u32, to: u32) -> u32 {
            let below = |bit: u32| if bit >= 32 { u64::from(u32::MAX) } else { (1u64 << bit) - 1 };
            ((below(from) & !below(to)) as u32 & !mask).count_ones()
        }
        fn visit(table: &Table, at: u32, mask: u32, value: u32, wanted: &dyn Fn(u32) -> bool,
                 memo: &mut Vec<Option<u64>>) -> u64 {
            // Words below this reference's own level that reach an accepted leaf, given the mask.
            if at & LEAF != 0 {
                return u64::from(wanted(at & !LEAF));
            }
            if let Some(known) = memo[at as usize] {
                return known;
            }
            let node = table.nodes[at as usize];
            let mut total = 0u64;
            for (bit, child) in [(0u32, node.low), (1, node.high)] {
                if mask >> node.level & 1 != 0 && value >> node.level & 1 != bit {
                    continue;
                }
                let child_level = if child & LEAF != 0 { 0 } else { table.nodes[child as usize].level + 1 };
                total += visit(table, child, mask, value, wanted, memo) << free(mask, node.level, child_level);
            }
            memo[at as usize] = Some(total);
            total
        }
        let root_level = if self.root & LEAF != 0 { 0 } else { self.nodes[self.root as usize].level + 1 };
        visit(self, self.root, mask, value, &wanted, &mut memo) << free(mask, 32, root_level)
    }
}

macro_rules! embedded {
    ($name:ident, $file:literal) => {
        pub fn $name() -> &'static Table {
            static TABLE: OnceLock<Table> = OnceLock::new();
            TABLE.get_or_init(|| {
                Table::parse(include_str!(concat!("../tables/", $file))).expect(concat!("embedded ", $file))
            })
        }
    };
}

embedded!(walk_table, "walk.table");
embedded!(writes_table, "writes.table");
embedded!(sm8250_table, "sm8250-kryo585.table");
embedded!(sm8250_names_table, "sm8250-kryo585.names.table");
