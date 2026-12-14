// Native clock wrapper around the unchanged repository workload.
#[path = "../../../../sensor_fusion/examples/navigation_wasm_profile.rs"]
mod workload;
use std::{hint::black_box, time::Instant};
fn main() {
    assert!(!cfg!(debug_assertions), "release-only profile");
    let count: u32 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(2000);
    println!("operation,run,samples,microseconds_per_call");
    for (aided, name) in [(0, "NavigationFilter::prediction"), (1, "NavigationFilter::constraints_10HzGnss")] {
        black_box(workload::profile_core(100, aided));
        let mut times = [0.0f64; 5];
        for (index, value) in times.iter_mut().enumerate() {
            let start = Instant::now();
            let checksum = black_box(workload::profile_core(black_box(count), black_box(aided)));
            *value = start.elapsed().as_secs_f64() * 1e6 / f64::from(count);
            println!("{name},{index},{count},{value:.6}");
            eprintln!("{name},{index},checksum_bits={:08x},checksum={checksum:.9e}", checksum.to_bits());
        }
        times.sort_by(f64::total_cmp);
        println!("{name},median,{count},{:.6}", times[2]);
    }
}
