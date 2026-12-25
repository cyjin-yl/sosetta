// SPDX-License-Identifier: BSD-2-Clause-Patent
// Development aid: translate one Mach-O and write the image and the report.
use sosetta_core::stage2::{self, RetainedPolicy};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (input, output, report_path) = (&args[1], &args[2], &args[3]);
    let strip = args.iter().any(|arg| arg == "--strip-cms-to-adhoc");
    let share = args.iter().any(|arg| arg == "--share-helpers");
    let data = std::fs::read(input).unwrap();
    let started = std::time::Instant::now();
    match stage2::translate(&data, RetainedPolicy::Report, share, strip, &Default::default()) {
        Ok((image, report)) => {
            std::fs::write(output, &image).unwrap();
            std::fs::write(report_path, report.pretty() + "\n").unwrap();
            eprintln!("ok {:.2}s", started.elapsed().as_secs_f64());
        }
        Err(error) => {
            std::fs::write(report_path, format!("{{\"error\": {:?}}}\n", error.0)).unwrap();
            eprintln!("error: {}", error.0);
        }
    }
}
