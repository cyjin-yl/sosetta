// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Deterministic persistent AOT cache key computation (`#![no_std]` core +
//! optional `std` Mach-O `cdhash` / `code_sha256` extraction).
//!
//! Used by `sosetta aot-cache-key`, `UniXNU`, and `sosettad` to map a signed or
//! unsigned arm64/arm64e binary deterministically to
//! `/var/db/sosetta/<aa>/<bb>/<hash>.aot` without hardcoding hash formats.

use crate::sha256::{hex_encode_32, Sha256};

/// Domain separator pinned into every AOT cache key digest.
pub const AOT_CACHE_KEY_DOMAIN: &[u8] = b"sosetta-aot-cache-key-v1\0";
/// Default translator ABI revision tag included in the cache key.
pub const DEFAULT_TRANSLATOR_ABI_REV: &str = "v1";
/// Default lowering policy tag included in the cache key.
pub const DEFAULT_LOWERING_POLICY: &str = "plain-pointer-abi";
/// Default on-device persistent AOT cache root directory.
pub const DEFAULT_DB_ROOT: &str = "/var/db/sosetta";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AotCacheKeyError {
    EmptyTarget,
    EmptyAbiRev,
    EmptyPolicy,
    InvalidBinaryId,
}

impl AotCacheKeyError {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptyTarget => "target_id must not be empty",
            Self::EmptyAbiRev => "translator_abi_rev must not be empty",
            Self::EmptyPolicy => "lowering_policy must not be empty",
            Self::InvalidBinaryId => "binary identifier must be 40 (cdhash) or 64 (sha256) hex chars",
        }
    }
}

/// Normalize a 40-char (`cdhash`) or 64-char (`code_sha256`) ASCII hex string
/// into lowercase ASCII in `out[..len]`.
pub fn normalize_binary_id_hex(input: &str, out: &mut [u8; 64]) -> Result<usize, AotCacheKeyError> {
    let bytes = input.as_bytes();
    if bytes.len() != 40 && bytes.len() != 64 {
        return Err(AotCacheKeyError::InvalidBinaryId);
    }
    for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
        *dst = match b {
            b'0'..=b'9' | b'a'..=b'f' => b,
            b'A'..=b'F' => b + 32,
            _ => return Err(AotCacheKeyError::InvalidBinaryId),
        };
    }
    Ok(bytes.len())
}

fn update_len_prefixed(h: &mut Sha256, field: &[u8]) {
    let len = (field.len() as u64).to_be_bytes();
    h.update(&len);
    h.update(field);
}

/// Compute the canonical 32-byte SHA-256 persistent AOT cache key over
/// `(target_id, translator_abi_rev, lowering_policy, binary_id_hex)`.
///
/// Length-prefixes each field after `AOT_CACHE_KEY_DOMAIN` so distinct tuples
/// can never collide across field boundaries.
pub fn compute_aot_cache_key_bytes(
    target_id: &str,
    translator_abi_rev: &str,
    lowering_policy: &str,
    binary_id_hex: &str,
) -> Result<[u8; 32], AotCacheKeyError> {
    if target_id.is_empty() {
        return Err(AotCacheKeyError::EmptyTarget);
    }
    if translator_abi_rev.is_empty() {
        return Err(AotCacheKeyError::EmptyAbiRev);
    }
    if lowering_policy.is_empty() {
        return Err(AotCacheKeyError::EmptyPolicy);
    }
    let mut norm = [0u8; 64];
    let norm_len = normalize_binary_id_hex(binary_id_hex, &mut norm)?;

    let mut h = Sha256::new();
    h.update(AOT_CACHE_KEY_DOMAIN);
    update_len_prefixed(&mut h, target_id.as_bytes());
    update_len_prefixed(&mut h, translator_abi_rev.as_bytes());
    update_len_prefixed(&mut h, lowering_policy.as_bytes());
    update_len_prefixed(&mut h, &norm[..norm_len]);
    Ok(h.finalize())
}

/// Format a 32-byte AOT cache key digest into the canonical relative path
/// `<aa>/<bb>/<64-hex>.aot` (74 ASCII bytes, zero heap allocation).
pub fn format_aot_cache_relpath(digest: &[u8; 32]) -> [u8; 74] {
    let hex = hex_encode_32(digest);
    let mut out = [0u8; 74];
    out[0] = hex[0];
    out[1] = hex[1];
    out[2] = b'/';
    out[3] = hex[2];
    out[4] = hex[3];
    out[5] = b'/';
    for (dst, &b) in out[6..70].iter_mut().zip(hex.iter()) {
        *dst = b;
    }
    out[70] = b'.';
    out[71] = b'a';
    out[72] = b'o';
    out[73] = b't';
    out
}

#[cfg(feature = "std")]
pub use std_imp::{aot_cache_key, binary_id_from_macho, AotCacheKey};

#[cfg(feature = "std")]
mod std_imp {
    use super::*;
    use crate::macho::{self, MachO};
    use crate::sha256::{cdhash_hex, sha256_hex};

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct AotCacheKey {
        pub target_id: String,
        pub translator_abi_rev: String,
        pub lowering_policy: String,
        pub binary_id: String,
        pub binary_id_kind: &'static str,
        pub key_sha256: String,
        pub relative_path: String,
    }

    impl AotCacheKey {
        pub fn db_path(&self, db_root: &str) -> String {
            let trimmed = db_root.trim_end_matches('/');
            if trimmed.is_empty() {
                format!("/{}", self.relative_path)
            } else {
                format!("{trimmed}/{}", self.relative_path)
            }
        }
    }

    /// Compute the canonical persistent AOT cache key and `<aa>/<bb>/<hash>.aot`
    /// relative path for a known hex `cdhash` (40 hex chars) or `code_sha256`
    /// (64 hex chars).
    pub fn aot_cache_key(
        target_id: &str,
        translator_abi_rev: &str,
        lowering_policy: &str,
        binary_id_hex: &str,
    ) -> Result<AotCacheKey, String> {
        let mut norm = [0u8; 64];
        let norm_len = normalize_binary_id_hex(binary_id_hex, &mut norm)
            .map_err(|e| e.as_str().to_owned())?;
        let digest = compute_aot_cache_key_bytes(
            target_id,
            translator_abi_rev,
            lowering_policy,
            binary_id_hex,
        )
        .map_err(|e| e.as_str().to_owned())?;
        let hex = hex_encode_32(&digest);
        let rel = format_aot_cache_relpath(&digest);
        let binary_id = std::str::from_utf8(&norm[..norm_len]).unwrap().to_owned();
        let binary_id_kind = if norm_len == 40 { "cdhash" } else { "code_sha256" };
        Ok(AotCacheKey {
            target_id: target_id.to_owned(),
            translator_abi_rev: translator_abi_rev.to_owned(),
            lowering_policy: lowering_policy.to_owned(),
            binary_id,
            binary_id_kind,
            key_sha256: std::str::from_utf8(&hex).unwrap().to_owned(),
            relative_path: std::str::from_utf8(&rel).unwrap().to_owned(),
        })
    }

    /// Extract the canonical binary identity from a thin or universal Mach-O:
    /// - Signed Mach-O with a valid SHA-256 `CodeDirectory` -> `(cdhash, "cdhash")`
    /// - Unsigned Mach-O (no `LC_CODE_SIGNATURE`) -> `(sha256(slice), "code_sha256")`
    pub fn binary_id_from_macho(
        data: &[u8],
        universal_slice: bool,
    ) -> Result<(String, &'static str), String> {
        let slice = if universal_slice {
            macho::thin_arm64e(data)
                .map_err(|e| format!("universal Mach-O error: {e}"))?
                .0
        } else {
            if data.len() >= 4 {
                let magic = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                if magic == 0xCAFE_BABE || magic == 0xCAFE_BABF {
                    return Err("input is a universal (fat) Mach-O; pass --universal-slice".into());
                }
            }
            data
        };

        let image = MachO::parse(slice).map_err(|e| format!("Mach-O parse error: {e}"))?;
        if let Some(sig) = image.code_signature {
            let cd = macho::validated_code_directory(slice, sig, false)
                .map_err(|e| format!("CodeDirectory validation failed: {e}"))?;
            let cdhash = cdhash_hex(&slice[cd.at..cd.at + cd.length]);
            Ok((cdhash, "cdhash"))
        } else {
            Ok((sha256_hex(slice), "code_sha256"))
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn aot_cache_key_is_deterministic_case_normalized_and_boundary_safe() {
        let cd_upper = "0123456789ABCDEF0123456789ABCDEF01234567";
        let cd_lower = "0123456789abcdef0123456789abcdef01234567";
        let k1 = aot_cache_key("sm8250-kryo585", "v1", "plain-pointer-abi", cd_upper).unwrap();
        let k2 = aot_cache_key("sm8250-kryo585", "v1", "plain-pointer-abi", cd_lower).unwrap();
        assert_eq!(k1, k2);
        assert_eq!(k1.binary_id, cd_lower);
        assert_eq!(k1.binary_id_kind, "cdhash");
        assert_eq!(k1.key_sha256.len(), 64);
        assert_eq!(
            k1.relative_path,
            format!("{}/{}/{}.aot", &k1.key_sha256[0..2], &k1.key_sha256[2..4], k1.key_sha256)
        );
        assert_eq!(
            k1.db_path(DEFAULT_DB_ROOT),
            format!("/var/db/sosetta/{}", k1.relative_path)
        );

        // Changing any component or moving bytes across a field boundary changes the key.
        let k_abi = aot_cache_key("sm8250-kryo585", "v2", "plain-pointer-abi", cd_lower).unwrap();
        let k_pol = aot_cache_key("sm8250-kryo585", "v1", "plain-pointer-abi,share-helpers", cd_lower).unwrap();
        let k_bnd1 = aot_cache_key("ab", "cd", "ef", cd_lower).unwrap();
        let k_bnd2 = aot_cache_key("abc", "d", "ef", cd_lower).unwrap();
        assert_ne!(k1.key_sha256, k_abi.key_sha256);
        assert_ne!(k1.key_sha256, k_pol.key_sha256);
        assert_ne!(k_bnd1.key_sha256, k_bnd2.key_sha256);

        // 64-hex code_sha256 is accepted and classified properly.
        let h64 = "a".repeat(64);
        let k64 = aot_cache_key("sm8250-kryo585", "v1", "plain-pointer-abi", &h64).unwrap();
        assert_eq!(k64.binary_id_kind, "code_sha256");

        // Invalid lengths or non-hex rejected.
        assert!(aot_cache_key("sm8250-kryo585", "v1", "plain-pointer-abi", "1234").is_err());
        assert!(aot_cache_key("sm8250-kryo585", "v1", "plain-pointer-abi", &"g".repeat(40)).is_err());
        assert!(aot_cache_key("", "v1", "plain-pointer-abi", cd_lower).is_err());
    }

    #[test]
    fn binary_id_from_unsigned_macho_uses_code_sha256() {
        let mut raw = vec![0u8; 64];
        raw[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        raw[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
        raw[8..12].copy_from_slice(&2u32.to_le_bytes());
        raw[12..16].copy_from_slice(&2u32.to_le_bytes());
        let (id, kind) = binary_id_from_macho(&raw, false).unwrap();
        assert_eq!(kind, "code_sha256");
        assert_eq!(id, crate::sha256::sha256_hex(&raw));
    }
}
