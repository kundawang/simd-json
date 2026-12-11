//! Acceptance benchmark for the bounded streaming string auditor.
//!
//! Reproduces the runtime-quality gate from the design brief:
//! fixed WSL Linux, 12_000 records of 4 KiB high-density strings, the median
//! of three runs must stay at or below 1.2 s and the extra peak memory below
//! 96 MiB.
//!
//! The input is generated one record at a time and fed through fixed-size
//! chunks, so the process never holds the whole ~48 MiB stream — that is the
//! realistic streaming shape and exactly what the bounded-memory guarantee is
//! about. Run with:
//!
//! ```text
//! cargo run --release --example stream_perf
//! ```

use simd_json::stream::{AuditEvent, StringAuditor};
use std::time::Instant;

const RECORDS: usize = 12_000;
const TARGET_RECORD_BYTES: usize = 4096;
const CHUNK: usize = 4096;

/// Peak resident set size in KiB, read from Linux procfs.
fn peak_rss_kib() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .expect("numeric VmHWM");
        }
    }
    0
}

/// Build one high-density JSON string record of exactly `TARGET_RECORD_BYTES`
/// wire bytes including the surrounding quotes. Density comes from cycling
/// plain text, simple escapes, `\u` escapes and raw multibyte UTF-8.
fn build_record(out: &mut Vec<u8>) {
    out.clear();
    out.push(b'"');
    let fragments: &[&[u8]] = &[
        b"plain-ascii-0123456789",
        b"\\n\\t\\r\\\\\\\"",
        b"\\u00e9\\u4e2d\\ud83d\\ude00",
        "日本語-🎉-é".as_bytes(),
        b"xyz-",
    ];
    let mut k = 0;
    while out.len() < TARGET_RECORD_BYTES - 1 {
        let f = fragments[k % fragments.len()];
        k += 1;
        if out.len() + f.len() < TARGET_RECORD_BYTES - 1 {
            out.extend_from_slice(f);
        } else {
            // Guarantee progress on the small remainder instead of spinning
            // when no whole fragment fits.
            out.push(b'a');
        }
    }
    out.truncate(TARGET_RECORD_BYTES - 1);
    out.push(b'"');
    debug_assert_eq!(out.len(), TARGET_RECORD_BYTES);
}

fn run_once() -> (std::time::Duration, usize, usize) {
    let mut auditor = StringAuditor::with_chunk_hint(CHUNK);
    let mut record = Vec::with_capacity(TARGET_RECORD_BYTES + 16);
    // A fixed-size feed buffer so records cross chunk boundaries constantly.
    let mut feed = Vec::with_capacity(CHUNK + 64);
    let mut produced = 0usize;
    let mut decoded_bytes = 0usize;

    let start = Instant::now();
    for _ in 0..RECORDS {
        build_record(&mut record);
        feed.extend_from_slice(&record);
        feed.push(b'\n');

        // Flush whole chunks; keep the partial tail for the next record.
        while feed.len() >= CHUNK {
            auditor.push_chunk(&feed[..CHUNK]);
            feed.drain(..CHUNK);
            while let Some(event) = auditor.next_event() {
                if let AuditEvent::Record(r) = event {
                    produced += 1;
                    decoded_bytes += r.as_str().len();
                }
            }
        }
    }
    if !feed.is_empty() {
        auditor.push_chunk(&feed);
        while let Some(event) = auditor.next_event() {
            if let AuditEvent::Record(r) = event {
                produced += 1;
                decoded_bytes += r.as_str().len();
            }
        }
    }
    auditor.finish().expect("all records well-formed");
    let elapsed = start.elapsed();

    assert_eq!(produced, RECORDS);
    (elapsed, auditor.buffered_len(), decoded_bytes)
}

fn main() {
    let baseline_rss = peak_rss_kib();

    let mut timings = Vec::new();
    let mut last_buffered = 0;
    let mut last_decoded = 0;
    for run in 0..3 {
        let (elapsed, buffered, decoded) = run_once();
        println!(
            "run {run}: {:>9.3} ms  (buffered in flight: {buffered} B, decoded: {decoded} B)",
            elapsed.as_secs_f64() * 1000.0
        );
        timings.push(elapsed);
        last_buffered = buffered;
        last_decoded = decoded;
    }
    timings.sort();
    let median = timings[1];

    let peak_rss = peak_rss_kib();
    let extra_kib = peak_rss.saturating_sub(baseline_rss);
    let total_input_mib = (RECORDS * TARGET_RECORD_BYTES) as f64 / (1024.0 * 1024.0);

    println!();
    println!(
        "records:            {RECORDS} x {TARGET_RECORD_BYTES} B ({total_input_mib:.1} MiB input)"
    );
    println!(
        "median time:        {:.3} ms  (gate: <= 1200 ms)",
        median.as_secs_f64() * 1000.0
    );
    println!("in-flight buffer:   {last_buffered} B after drain (gate: bounded, not whole stream)");
    println!("decoded bytes:      {last_decoded}");
    println!("baseline RSS:       {baseline_rss} KiB");
    println!("peak RSS:           {peak_rss} KiB");
    println!(
        "extra peak memory:  {extra_kib} KiB = {:.2} MiB (gate: <= 96 MiB)",
        extra_kib as f64 / 1024.0
    );

    assert!(median.as_secs_f64() <= 1.2, "median exceeded 1.2 s gate");
    assert!(
        extra_kib <= 96 * 1024,
        "extra peak memory exceeded 96 MiB gate"
    );
    println!("\nGATES PASSED");
}
