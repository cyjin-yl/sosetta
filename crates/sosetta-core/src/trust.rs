// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Copy an original image's Apple trust-cache attributes to its translation.
//!
//! Ported from `im4p_payload` and `trust_cache_entries` in
//! `scripts/route_a_zeta/rewrite-zeta-userland.py` and `add_trust_entry` in
//! `scripts/route_a.py`. Only uncompressed version 2 trust caches in an IM4P
//! of type `trst` (static) or `trcs` (cryptex) are read. The result is a ready
//! entry for an owner trust bundle; nothing is installed.

use std::collections::HashMap;

use crate::json::Json;
use crate::sha256::sha256_hex;

fn fail<T>(message: &str) -> Result<T, String> {
    Err(message.to_owned())
}

/// The type and payload OCTET STRING of an IM4P.
pub fn im4p_payload(blob: &[u8]) -> Result<(String, &[u8]), String> {
    let byte = |at: usize| blob.get(at).copied().ok_or_else(|| "truncated IM4P".to_owned());
    let element = |at: usize| -> Result<(u8, usize, usize), String> {
        let (tag, mut length) = (byte(at)?, usize::from(byte(at + 1)?));
        let mut at = at + 2;
        if length & 0x80 != 0 {
            let count = length & 0x7F;
            length = blob.get(at..at + count).ok_or("truncated IM4P")?.iter()
                .try_fold(0usize, |value, &byte| value.checked_mul(256).map(|value| value + usize::from(byte)))
                .ok_or("IM4P length overflows")?;
            at += count;
        }
        Ok((tag, at, length))
    };
    let (tag, mut at, length) = element(0)?;
    if tag != 0x30 {
        return fail("IM4P is not a DER sequence");
    }
    let end = at.checked_add(length).ok_or("IM4P length overflows")?;
    let mut items: Vec<(u8, &[u8])> = Vec::new();
    while at < end {
        let (tag, start, length) = element(at)?;
        // A slice past the end is cut short, as the reference's slicing is.
        let stop = start.saturating_add(length).min(blob.len());
        items.push((tag, blob.get(start.min(blob.len())..stop).unwrap_or(&[])));
        at = start + length;
    }
    if items.len() < 4 || items[0].1 != b"IM4P" {
        return fail("not an IM4P");
    }
    let kind = String::from_utf8(items[1].1.to_vec()).map_err(|_| "IM4P type is not UTF-8".to_owned())?;
    Ok((kind, items[3].1))
}

/// cdhash -> (hash type, flags, constraint category) of a version 2 trust cache.
pub fn trust_cache_entries(raw: &[u8]) -> Result<HashMap<[u8; 20], [u8; 4]>, String> {
    let word = |at: usize| raw.get(at..at + 4).map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()));
    let (Some(version), Some(count)) = (word(0), word(20)) else { return fail("not a version 2 trust cache") };
    if version != 2 || (raw.len() as u64) != 24 + 24 * u64::from(count) {
        return fail("not a version 2 trust cache");
    }
    Ok((0..count as usize).map(|index| {
        let at = 24 + 24 * index;
        (raw[at..at + 20].try_into().unwrap(), raw[at + 20..at + 24].try_into().unwrap())
    }).collect())
}

/// `add_trust_entry`: record the trust-cache entry the translated image needs.
pub fn add_trust_entry(report: &mut Json, caches: &[(String, Vec<u8>)]) -> Result<(), String> {
    report.set("owner_trust_bundle_installed", false);
    if caches.is_empty() {
        report.set("owner_trust_entry_ready", false);
        return Ok(());
    }
    let (mut entries, mut sources) = (HashMap::new(), Vec::new());
    for (name, container) in caches {
        let (kind, raw) = im4p_payload(container)?;
        if kind != "trst" && kind != "trcs" {
            return Err(format!("unexpected trust-cache IM4P type: {kind}"));
        }
        entries.extend(trust_cache_entries(raw)?);
        sources.push(Json::object().with("name", name.as_str()).with("im4p_type", kind)
            .with("bytes", container.len()).with("sha256", sha256_hex(container)));
    }
    let original = match report.get("original_cdhash") {
        Some(Json::Str(text)) if text.len() == 40 => text.clone(),
        _ => return fail("report has no original cdhash"),
    };
    let key: Vec<u8> = (0..20).map(|at| u8::from_str_radix(&original[2 * at..2 * at + 2], 16))
        .collect::<Result<_, _>>().map_err(|_| "report has no original cdhash".to_owned())?;
    let attributes = entries.get(&<[u8; 20]>::try_from(key).unwrap())
        .ok_or("original image is absent from the provided Apple trust caches")?;
    let cdhash = report.get("cdhash").cloned().unwrap_or(Json::Null);
    report.set("trust_cache_entry", Json::object()
        .with("cdhash", cdhash).with("hash_type", attributes[0]).with("flags", attributes[1])
        .with("constraint_category", attributes[2]).with("copied_from_original", true));
    report.set("owner_trust_entry_ready", true);
    report.set("trust_cache_inputs", Json::List(sources));
    Ok(())
}
