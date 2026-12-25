// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Pure-Rust, zero-dependency, `#![no_std]` SHA-256 and HMAC-SHA256 (FIPS 180-4 / RFC 2104).

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: IV,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 && self.buf_len < 64 {
            let take = core::cmp::min(64 - self.buf_len, data.len());
            let mut i = 0;
            while i < take {
                if let (Some(dst), Some(&src)) = (self.buf.get_mut(self.buf_len + i), data.get(i)) {
                    *dst = src;
                }
                i += 1;
            }
            self.buf_len += take;
            data = data.get(take..).unwrap_or(&[]);
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            } else {
                // A short (including empty) update consumed all of data but
                // leaves a buffered prefix. Do not reset its length below.
                return;
            }
        }
        while let Some((chunk, rest)) = data.split_first_chunk::<64>() {
            self.compress(chunk);
            data = rest;
        }
        let rem = data.len().min(64);
        let mut i = 0;
        while i < rem {
            self.buf[i] = data[i];
            i += 1;
        }
        self.buf_len = rem;
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        let idx = self.buf_len.min(63);
        self.buf[idx] = 0x80;
        self.buf_len = idx + 1;
        if self.buf_len > 56 {
            let mut i = self.buf_len;
            while i < 64 {
                self.buf[i] = 0;
                i += 1;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        let mut i = self.buf_len;
        while i < 56 {
            self.buf[i] = 0;
            i += 1;
        }
        let len_bytes = bit_len.to_be_bytes();
        let mut j = 0;
        while j < 8 {
            self.buf[56 + j] = len_bytes[j];
            j += 1;
        }
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        let mut w_idx = 0;
        while w_idx < 8 {
            let wb = self.state[w_idx].to_be_bytes();
            out[4 * w_idx] = wb[0];
            out[4 * w_idx + 1] = wb[1];
            out[4 * w_idx + 2] = wb[2];
            out[4 * w_idx + 3] = wb[3];
            w_idx += 1;
        }
        out
    }

    #[inline(always)]
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let d = sha256(key);
        let mut i = 0;
        while i < 32 {
            k_block[i] = d[i];
            i += 1;
        }
    } else {
        let n = key.len().min(64);
        let mut i = 0;
        while i < n {
            k_block[i] = key[i];
            i += 1;
        }
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

pub fn hex_encode_32(bytes: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        out[2 * i] = HEX[(b >> 4) as usize];
        out[2 * i + 1] = HEX[(b & 0xf) as usize];
    }
    out
}

#[cfg(feature = "std")]
pub fn sha256_hex(data: &[u8]) -> std::string::String {
    let d = sha256(data);
    let h = hex_encode_32(&d);
    core::str::from_utf8(&h).unwrap().to_owned()
}

#[cfg(feature = "std")]
pub fn cdhash_hex(cd_bytes: &[u8]) -> std::string::String {
    let d = sha256(cd_bytes);
    let h = hex_encode_32(&d);
    core::str::from_utf8(&h[..40]).unwrap().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn hmac_sha256_rfc4231_case1() {
        let key = [0x0bu8; 20];
        let mac = hmac_sha256(&key, b"Hi There");
        let hex = hex_encode_32(&mac);
        assert_eq!(
            core::str::from_utf8(&hex).unwrap(),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
    }

    // Independent Python 3.13 hashlib/OpenSSL 3.5 oracle, not this SHA implementation:
    // hashlib.sha256(bytes((i * 37 + 11) & 255 for i in range(n))).hexdigest()
    // The lengths span padding boundaries and one, two and many compression blocks.
    const HASHLIB_VECTORS: &[(usize, &str)] = &[
        (
            0,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            1,
            "e7cf46a078fed4fafd0b5e3aff144802b853f8ae459a4f0c14add3314b7cc3a6",
        ),
        (
            55,
            "2900465fcb533e05a158fd2b3be0e5e3b03740d83060aa3580e0d98a96bf2384",
        ),
        (
            56,
            "31454ff48ef36af2f08fd511bdc37d9d5855ac23e992e5ff5445cb6b7674a674",
        ),
        (
            63,
            "5f6401b96532c36de4e65beec0409b69b1d181864c8009b7a04f43e5d56350d1",
        ),
        (
            64,
            "94eb5de4943613fd048dc93393ab06877405faa39c11f53e9386083339833e7e",
        ),
        (
            65,
            "fc518669b6eb4b4dd91827ecacef86689c725bd5bab888fd3b26dbb196eec954",
        ),
        (
            127,
            "0fe729ff19257bd6fec853acc2ea355f6b34b58e6c0f684c3e188fcdfcd9baae",
        ),
        (
            128,
            "0aedd4856f8eba0963627336ad5144a9a7dbe12498e6066f0165fc97d8ddee4c",
        ),
        (
            129,
            "4f1757ae4bffbae86d775b831765b75af154d52f7deaa46dd378051a2d3ad57f",
        ),
        (
            257,
            "08570fb3dfab53bcb3e8f4ca60b7331d9c603460a45d978226e18dd019468d07",
        ),
        (
            1025,
            "7bec35b7137ed53c8a2f2e7d254838c9bbd8b0d3cd93f8d006fc776f8d50ce15",
        ),
    ];

    fn patterned_bytes() -> [u8; 1025] {
        core::array::from_fn(|index| (index * 37 + 11) as u8)
    }

    #[test]
    fn sha256_every_two_part_split_matches_hashlib() {
        let bytes = patterned_bytes();
        for &(length, expected) in HASHLIB_VECTORS {
            assert_eq!(
                sha256_hex(&bytes[..length]),
                expected,
                "one-shot length={length}"
            );
            for split in 0..=length {
                let mut hash = Sha256::new();
                hash.update(&bytes[..split]);
                hash.update(&bytes[split..length]);
                let digest = hex_encode_32(&hash.finalize());
                assert_eq!(
                    core::str::from_utf8(&digest).unwrap(),
                    expected,
                    "length={length}, split={split}"
                );
            }
        }
    }

    #[test]
    fn sha256_fixed_chunks_with_and_without_empty_updates_match_hashlib() {
        let bytes = patterned_bytes();
        // Four-byte chunks reproduce the PAuth candidate digest's update pattern.
        for &(length, expected) in HASHLIB_VECTORS {
            for step in [1, 2, 4, 7, 31, 55, 56, 63, 64, 65, 127] {
                for empty_between in [false, true] {
                    let mut hash = Sha256::new();
                    hash.update(&[]);
                    for chunk in bytes[..length].chunks(step) {
                        hash.update(chunk);
                        if empty_between {
                            hash.update(&[]);
                        }
                    }
                    let digest = hex_encode_32(&hash.finalize());
                    assert_eq!(
                        core::str::from_utf8(&digest).unwrap(),
                        expected,
                        "length={length}, step={step}, empty_between={empty_between}"
                    );
                }
            }
        }
    }

    #[test]
    fn sha256_mixed_chunks_crossing_blocks_match_hashlib() {
        let bytes = patterned_bytes();
        let schedule = [0, 1, 55, 0, 4, 56, 63, 64, 65, 0, 3, 127];
        for &(length, expected) in HASHLIB_VECTORS {
            let mut hash = Sha256::new();
            let (mut at, mut part) = (0usize, 0usize);
            while at < length {
                let next = (at + schedule[part % schedule.len()]).min(length);
                hash.update(&bytes[at..next]);
                at = next;
                part += 1;
            }
            hash.update(&[]);
            let digest = hex_encode_32(&hash.finalize());
            assert_eq!(
                core::str::from_utf8(&digest).unwrap(),
                expected,
                "length={length}"
            );
        }
    }
}
