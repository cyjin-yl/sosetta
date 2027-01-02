// SPDX-License-Identifier: AGPL-3.0-only
//! Synthetic arm64e input shared by the public CLI tests and cache benchmark.

pub fn signed_with_limit(words: &[u32], page_shift: u8, sig_off: usize) -> Vec<u8> {
    let base: u64 = 0x1_0000_0000;
    let text_off: usize = 0x400;
    let page_size: usize = 1 << page_shift;
    let slots = sig_off.div_ceil(page_size);
    let ident = b"sosetta.aot.fixture\0";
    let version: u32 = 0x20400;
    let ident_off: usize = 88;
    let hash_off: usize = ((ident_off + ident.len() + 7) / 8) * 8;
    let mut cd = vec![0u8; hash_off + 32 * slots];
    let cd_len = cd.len() as u32;
    cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
    cd[4..8].copy_from_slice(&cd_len.to_be_bytes());
    cd[8..12].copy_from_slice(&version.to_be_bytes());
    cd[12..16].copy_from_slice(&2u32.to_be_bytes());
    cd[16..20].copy_from_slice(&(hash_off as u32).to_be_bytes());
    cd[20..24].copy_from_slice(&(ident_off as u32).to_be_bytes());
    cd[28..32].copy_from_slice(&(slots as u32).to_be_bytes());
    cd[32..36].copy_from_slice(&(sig_off as u32).to_be_bytes());
    cd[36] = 32;
    cd[37] = 2;
    cd[39] = page_shift;
    cd[72..80].copy_from_slice(&(sig_off as u64).to_be_bytes());
    cd[ident_off..ident_off + ident.len()].copy_from_slice(ident);

    let sb_hdr_len = 20usize;
    let sig_size = sb_hdr_len + cd.len();

    let mut sec = vec![0u8; 80];
    sec[..6].copy_from_slice(b"__text");
    sec[16..22].copy_from_slice(b"__TEXT");
    sec[32..40].copy_from_slice(&(base + text_off as u64).to_le_bytes());
    sec[40..48].copy_from_slice(&(words.len() as u64 * 4).to_le_bytes());
    sec[48..52].copy_from_slice(&(text_off as u32).to_le_bytes());
    sec[52..56].copy_from_slice(&2u32.to_le_bytes());
    sec[64..68].copy_from_slice(&0x8000_0400u32.to_le_bytes());

    let mut text_cmd = vec![0u8; 72];
    text_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
    text_cmd[4..8].copy_from_slice(&152u32.to_le_bytes());
    text_cmd[8..14].copy_from_slice(b"__TEXT");
    text_cmd[24..32].copy_from_slice(&base.to_le_bytes());
    text_cmd[32..40].copy_from_slice(&(sig_off as u64).to_le_bytes());
    text_cmd[48..56].copy_from_slice(&(sig_off as u64).to_le_bytes());
    text_cmd[56..60].copy_from_slice(&5u32.to_le_bytes());
    text_cmd[60..64].copy_from_slice(&5u32.to_le_bytes());
    text_cmd[64..68].copy_from_slice(&1u32.to_le_bytes());
    text_cmd.extend_from_slice(&sec);

    let mut le_cmd = vec![0u8; 72];
    le_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
    le_cmd[4..8].copy_from_slice(&72u32.to_le_bytes());
    le_cmd[8..18].copy_from_slice(b"__LINKEDIT");
    le_cmd[24..32].copy_from_slice(&(base + sig_off as u64).to_le_bytes());
    le_cmd[32..40].copy_from_slice(&(page_size as u64).to_le_bytes());
    le_cmd[40..48].copy_from_slice(&(sig_off as u64).to_le_bytes());
    le_cmd[48..56].copy_from_slice(&(sig_size as u64).to_le_bytes());
    le_cmd[56..60].copy_from_slice(&1u32.to_le_bytes());
    le_cmd[60..64].copy_from_slice(&1u32.to_le_bytes());

    let mut cs_cmd = vec![0u8; 16];
    cs_cmd[0..4].copy_from_slice(&0x1Du32.to_le_bytes());
    cs_cmd[4..8].copy_from_slice(&16u32.to_le_bytes());
    cs_cmd[8..12].copy_from_slice(&(sig_off as u32).to_le_bytes());
    cs_cmd[12..16].copy_from_slice(&(sig_size as u32).to_le_bytes());

    let mut main_cmd = vec![0u8; 24];
    main_cmd[0..4].copy_from_slice(&0x8000_0028u32.to_le_bytes());
    main_cmd[4..8].copy_from_slice(&24u32.to_le_bytes());
    main_cmd[8..16].copy_from_slice(&(text_off as u64).to_le_bytes());

    let cmds = [text_cmd, le_cmd, main_cmd, cs_cmd];
    let cmds_len = cmds.iter().map(Vec::len).sum::<usize>() as u32;
    let mut img = vec![0u8; sig_off + sig_size];
    img[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    img[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
    img[8..12].copy_from_slice(&2u32.to_le_bytes());
    img[12..16].copy_from_slice(&2u32.to_le_bytes());
    img[16..20].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
    img[20..24].copy_from_slice(&cmds_len.to_le_bytes());
    let mut off = 32;
    for chunk in &cmds {
        img[off..off + chunk.len()].copy_from_slice(chunk);
        off += chunk.len();
    }
    for (chunk, word) in img[text_off..].chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }

    for (page, slot) in img[..sig_off].chunks(page_size).zip(cd[hash_off..].chunks_exact_mut(32)) {
        slot.copy_from_slice(&sosetta_core::sha256::sha256(page));
    }

    let mut sb = vec![0u8; sb_hdr_len];
    sb[0..4].copy_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sb[4..8].copy_from_slice(&(sig_size as u32).to_be_bytes());
    sb[8..12].copy_from_slice(&1u32.to_be_bytes());
    sb[12..16].copy_from_slice(&0u32.to_be_bytes());
    sb[16..20].copy_from_slice(&(sb_hdr_len as u32).to_be_bytes());
    img[sig_off..sig_off + sb.len()].copy_from_slice(&sb);
    img[sig_off + sb.len()..sig_off + sig_size].copy_from_slice(&cd);
    img
}
