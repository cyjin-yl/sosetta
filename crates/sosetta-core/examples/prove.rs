// SPDX-License-Identifier: BSD-2-Clause-Patent
// Development aid: print a digest of the code proof of one Mach-O file.
use sosetta_core::proof;
use sosetta_core::sha256::sha256_hex;

fn main() {
    let path = std::env::args().nth(1).expect("usage: prove FILE");
    let data = std::fs::read(path).unwrap();
    let image = sosetta_core::image::parse(&data).unwrap();
    let sections = proof::instruction_sections(&image).unwrap();
    let started = std::time::Instant::now();
    let proof = match proof::prove(&data, &image, &sections) {
        Ok(proof) => proof,
        Err(error) => { println!("{{\"error\": {:?}}}", error.0); return; }
    };
    let mut lines = String::new();
    for (index, address) in proof.insns.iter() {
        if let Some(grade) = proof.code[index] {
            lines.push_str(&format!("{address:#x} {}\n", grade.name()));
        }
    }
    let mut words: Vec<u64> = proof.data_words.iter().copied().collect();
    words.sort();
    let words: String = words.iter().map(|w| format!("{w:#x}\n")).collect();
    let mut anomalies = std::collections::BTreeMap::new();
    for (kind, _) in &proof.anomalies { *anomalies.entry(kind.name()).or_insert(0) += 1; }
    let rejected: Vec<String> = proof.roots.rejected.iter().map(|(a, g)| format!("{a:#x}/{}", g.name())).collect();
    println!("{{\"proven\": {}, \"code_sha256\": \"{}\", \"grades\": {:?}, \"data_words\": {}, \"data_sha256\": \"{}\", \"tables\": {}, \"table_entries\": {}, \"anomalies\": {:?}, \"unwind\": {}, \"pointer\": {}, \"landing\": {}, \"start\": {}, \"gap\": {}, \"rejected\": {}, \"rejected_sha256\": \"{}\", \"seconds\": {:.2}}}",
        proof.proven(), sha256_hex(lines.as_bytes()), proof::grade_counts(&proof), proof.data_words.len(), sha256_hex(words.as_bytes()),
        proof.tables.len(), proof.tables.iter().map(|t| t.entries).sum::<u64>(), anomalies, proof.roots.unwind, proof.roots.pointer_accepted,
        proof.roots.ordered_accepted.iter().map(|g| g.1).sum::<usize>(), proof.roots.start_accepted, proof.roots.gap_accepted.map_or_else(|| "null".to_owned(), |gap| gap.to_string()), rejected.len(), sha256_hex(rejected.join("\n").as_bytes()),
        started.elapsed().as_secs_f64());
}
