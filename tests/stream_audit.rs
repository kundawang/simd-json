//! Acceptance harness for the bounded, resumable string auditor in
//! `simd_json::stream`.
//!
//! The four gates from the design brief:
//!
//! 1. Functional equivalence — decoded values, offsets, escapes and first
//!    error positions match a whole-document parse.
//! 2. Runtime quality — throughput and peak memory are measured by the
//!    `stream_audit` benchmark; here we pin the bounded-buffer invariant
//!    directly.
//! 3. State lifecycle — arbitrary chunking, cancellation and malformed tails
//!    all resume from a deterministic checkpoint.
//! 4. Compatibility — the existing whole-document parser, invalid UTF-8,
//!    trailing bytes and error semantics are untouched (covered by the rest
//!    of the suite; this file adds cross-checks that reference them).

use simd_json::prelude::*;
use simd_json::stream::{AuditEventBuf, IssueKind, StringAuditor};
use simd_json::{Buffers, Tape, fill_tape, to_borrowed_value_with_buffers};

use proptest::prelude::*;

/// Run one complete stream through the auditor with a fixed chunk size,
/// returning all owned events.
fn audit_chunked(stream: &[u8], chunk: usize) -> Vec<AuditEventBuf> {
    let mut auditor = StringAuditor::with_chunk_hint(chunk);
    for block in stream.chunks(chunk.max(1)) {
        auditor.push_chunk(block);
    }
    let events = auditor.drain_events();
    auditor
        .finish()
        .expect("well-formed stream finishes cleanly");
    events
}

/// Reference decode of one quoted JSON string via the ordinary whole-document
/// parser (a root-level JSON string).
fn reference_decode(json_string: &[u8]) -> String {
    let mut doc = json_string.to_vec();
    let value = to_borrowed_value_with_buffers(&mut doc, &mut Buffers::default())
        .expect("reference document must parse");
    value.as_str().expect("root is a string").to_owned()
}

#[test]
fn decoded_values_match_whole_document_parser() {
    // A deliberately escape-heavy, multibyte-heavy record set.
    // `unicode ` (no inner quote) followed by CJK and emoji bytes.
    let multibyte = {
        let mut v = br#""unicode "#.to_vec();
        v.extend_from_slice("日本語🎉".as_bytes());
        v.push(b'"');
        v
    };
    let mixed = {
        let mut v = br#""mixed "#.to_vec();
        v.extend_from_slice("é".as_bytes());
        v.extend_from_slice(br#" and \\ backslash and \/ slash""#);
        v
    };
    let records: Vec<Vec<u8>> = vec![
        br#""simple""#.to_vec(),
        // `with newline tab and "quote` using ordinary (non-raw) escapes.
        b"\"with\\nnewline\\tand\\\"quote\"".to_vec(),
        multibyte,
        br#""surrogate pair \ud83d\ude00""#.to_vec(),
        mixed,
        br#""""#.to_vec(), // empty string
    ];
    let stream = records.join(&b' ');

    for chunk in [1, 2, 3, 7, 16, 64, 1024] {
        let events = audit_chunked(&stream, chunk);
        let decoded: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                AuditEventBuf::Record(s, _, _) => Some(s.clone()),
                AuditEventBuf::Issue(_) => None,
            })
            .collect();
        assert_eq!(decoded.len(), records.len(), "chunk={chunk}");
        for (got, raw) in decoded.iter().zip(records.iter()) {
            assert_eq!(got, &reference_decode(raw), "chunk={chunk}");
        }
    }
}

#[test]
fn record_offsets_are_absolute_and_stable_across_chunking() {
    let stream = br#""aaaa" "bbbbbb" "cc""#;
    // Hand-computed `[start, end)` byte ranges of the three quoted records.
    let expected = [(0usize, 6usize), (7, 15), (16, 20)];
    for chunk in [1, 2, 5, 8, 100] {
        let events = audit_chunked(stream, chunk);
        let ranges: Vec<(usize, usize)> = events
            .iter()
            .filter_map(|e| match e {
                AuditEventBuf::Record(_, a, b) => Some((*a, *b)),
                AuditEventBuf::Issue(_) => None,
            })
            .collect();
        assert_eq!(ranges, expected, "chunk={chunk}");
    }
}

#[test]
fn chunking_is_observationally_invisible() {
    let stream = br#""abc\ndef" "ghi" "j\"k" "lm""#;
    let whole = audit_chunked(stream, stream.len());
    for chunk in 1..stream.len() {
        assert_eq!(audit_chunked(stream, chunk), whole, "chunk size {chunk}");
    }
    // And feeding a single byte at a time matches the single-block feed.
    let mut bytewise = StringAuditor::new();
    for &b in stream {
        bytewise.push_chunk(core::slice::from_ref(&b));
    }
    assert_eq!(bytewise.drain_events(), whole);
}

#[test]
fn cancellation_and_resume_from_checkpoint_replays_tail_exactly() {
    let stream = br#""zero" "one" "two" "three" "four""#;

    // Drive an auditor up to an arbitrary cancellation point.
    let mut auditor = StringAuditor::with_chunk_hint(11);
    auditor.push_chunk(&stream[..23]); // cuts inside the third record
    let prefix = auditor.drain_events();
    let checkpoint = auditor.checkpoint();

    // The prefix events are exactly those fully contained before the cut.
    assert!(
        prefix
            .iter()
            .all(|e| matches!(e, AuditEventBuf::Record(..)))
    );

    // Resume the tail through a fresh auditor anchored at the checkpoint, so
    // its reported offsets remain absolute in the original stream.
    let expected = audit_chunked(stream, 4096);
    let mut tail_auditor = StringAuditor::with_chunk_hint_and_offset(4096, checkpoint);
    tail_auditor.push_chunk(&stream[checkpoint..]);
    let mut actual = prefix;
    actual.extend(tail_auditor.drain_events());
    tail_auditor
        .finish()
        .expect("tail finishes at the same boundary");
    assert_eq!(actual, expected);

    // Every byte after the checkpoint is covered, with offsets absolute.
    assert_eq!(tail_auditor.checkpoint(), stream.len());
}

#[test]
fn malformed_tail_reports_then_continues_at_next_record() {
    // Bad escape in the first record, valid records afterwards.
    let stream = b"\"bad\\x\" \"good1\" \"good2\"";
    let events = audit_chunked(stream, 5);
    let mut issues = Vec::new();
    let mut records = Vec::new();
    for e in events {
        match e {
            AuditEventBuf::Issue(i) => issues.push((i.index(), i.kind())),
            AuditEventBuf::Record(s, _, _) => records.push(s),
        }
    }
    assert_eq!(issues, vec![(5, IssueKind::InvalidEscape)]);
    assert_eq!(records, ["good1", "good2"]);
}

#[test]
fn unterminated_final_string_is_an_error_with_a_stable_position() {
    let stream = b"\"closed\" \"open";
    let mut auditor = StringAuditor::new();
    auditor.push_chunk(stream);
    let events = auditor.drain_events();
    assert_eq!(events.len(), 1);
    let err = auditor.finish().expect_err("unterminated string must fail");
    assert_eq!(err.index(), 9); // opening quote of `"open`
}

#[test]
fn invalid_utf8_is_reported_at_first_bad_byte_and_recovery_continues() {
    // `"ok" "` is 6 bytes, then a lead byte at 6 whose required continuation
    // is missing: the next byte (offset 7) is the first offending byte.
    let mut stream = b"\"ok\" \"".to_vec();
    stream.push(0xC3);
    stream.push(0x28); // invalid continuation
    stream.extend_from_slice(b"\" \"after\"");

    for chunk in [1, 2, 3, 8, 64] {
        let events = audit_chunked(&stream, chunk);
        let issues: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                AuditEventBuf::Issue(i) => Some((i.index(), i.kind())),
                _ => None,
            })
            .collect();
        let records: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                AuditEventBuf::Record(s, _, _) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(issues, vec![(7, IssueKind::InvalidUtf8)], "chunk={chunk}");
        assert_eq!(records, ["ok", "after"], "chunk={chunk}");
    }
}

#[test]
fn rolling_buffer_never_holds_the_whole_stream() {
    // 50_000 small records, ~200 KiB of total input.
    let record = b"\"0123456789abcdef\""; // 18 bytes
    let total_records = 50_000;
    let mut auditor = StringAuditor::with_chunk_hint(64);
    let mut seen = 0;
    let mut max_buffered = 0usize;
    let mut produced = 0usize;

    let mut feed = |auditor: &mut StringAuditor, block: &[u8]| {
        auditor.push_chunk(block);
        while let Some(event) = auditor.next_event() {
            if matches!(event, simd_json::stream::AuditEvent::Record(_)) {
                produced += 1;
            }
        }
        max_buffered = max_buffered.max(auditor.buffered_len());
    };

    for _ in 0..total_records {
        feed(&mut auditor, record);
        feed(&mut auditor, b" ");
        seen += 1;
    }
    auditor.finish().unwrap();
    assert_eq!(produced, seen);
    // Only in-flight bytes may be retained: a record plus a separator, never
    // the accumulated stream. The rolling allocation is likewise small.
    assert!(max_buffered <= record.len() + 1, "saw {max_buffered}");
    assert!(auditor.buffer_capacity_for_test() < 1024);
}

#[test]
fn reused_auditor_keeps_allocation_and_resets_state() {
    let mut auditor = StringAuditor::with_chunk_hint(128);
    auditor.push_chunk(br#""first stream""#);
    let first = auditor.drain_events();
    auditor.finish().unwrap();
    assert_eq!(first.len(), 1);

    let cap_before = auditor.buffer_capacity_for_test();
    auditor.reset();
    assert_eq!(auditor.checkpoint(), 0);
    assert_eq!(auditor.buffered_len(), 0);

    auditor.push_chunk(br#""second""#);
    let second = auditor.drain_events();
    auditor.finish().unwrap();
    assert_eq!(second.len(), 1);
    assert!(matches!(second[0], AuditEventBuf::Record(ref s, ..) if s == "second"));
    assert_eq!(auditor.buffer_capacity_for_test(), cap_before);
}

#[test]
fn whole_document_parser_behaviour_is_unchanged_alongside() {
    // A regular document still parses through the untouched tape path and
    // yields the same DOM before and after the auditor is used.
    let doc = br#"{"s":"hello\nworld","n":42,"a":[true,null]}"#;
    let mut buffers = Buffers::default();
    let mut tape = Tape::null();
    let mut tape_doc = doc.to_vec();
    fill_tape(&mut tape_doc, &mut buffers, &mut tape).unwrap();
    assert!(tape.0.len() > 1);

    let mut dom_doc = doc.to_vec();
    let v = to_borrowed_value_with_buffers(&mut dom_doc, &mut Buffers::default()).unwrap();
    assert_eq!(
        v.get("s").and_then(ValueAsScalar::as_str),
        Some("hello\nworld")
    );
    assert_eq!(v.get("n").and_then(ValueAsScalar::as_u64), Some(42));
}

/// A valid JSON string fragment on the wire (already escape-encoded), drawn
/// from plain ASCII, simple escapes, `\u` escapes and raw multibyte UTF-8.
fn json_wire_fragment() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        "([a-z]{0,8})".prop_map(|s| s.into_bytes()),
        Just(br#"\n"#.to_vec()),
        Just(br#"\t"#.to_vec()),
        Just(br#"\\"#.to_vec()),
        Just(br#"\""#.to_vec()),
        Just(br#"\/"#.to_vec()),
        Just(br#"\ud83d\ude00"#.to_vec()), // surrogate pair -> 😀
        Just(br#"\u00e9"#.to_vec()),       // é
        Just(br#"\u4e2d"#.to_vec()),       // 中
        Just("日本語".as_bytes().to_vec()),
        Just("é".as_bytes().to_vec()),
    ]
}

fn valid_record_wire() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(json_wire_fragment(), 0..6).prop_map(|frags| {
        let mut v = Vec::new();
        v.push(b'"');
        for f in frags {
            v.extend_from_slice(&f);
        }
        v.push(b'"');
        v
    })
}

proptest! {
    /// Any sequence of valid records joined by whitespace must decode to the
    /// same events regardless of how the byte stream is split into chunks,
    /// and the one-shot audit must agree with every chunked audit.
    #[test]
    fn arbitrary_chunking_never_changes_events(
        records in prop::collection::vec(valid_record_wire(), 1..12),
        sep in " |\n|\t|\r|  ",
        chunk in 1usize..37usize,
    ) {
        let mut stream = Vec::new();
        for (i, rec) in records.iter().enumerate() {
            if i > 0 {
                stream.extend_from_slice(sep.as_bytes());
            }
            stream.extend_from_slice(rec);
        }

        let whole = audit_chunked(&stream, stream.len().max(1));

        let mut auditor = StringAuditor::with_chunk_hint(chunk as usize);
        for block in stream.chunks(chunk as usize) {
            auditor.push_chunk(block);
        }
        let chunked = auditor.drain_events();
        auditor.finish().unwrap();

        // No issues for an all-valid stream, and identical records/offsets.
        prop_assert!(chunked.iter().all(|e| matches!(e, AuditEventBuf::Record(..))));
        prop_assert_eq!(&chunked, &whole);

        // Every decoded value must match the whole-document parser.
        for rec in records {
            let mut doc = rec.clone();
            let value = to_borrowed_value_with_buffers(&mut doc, &mut Buffers::default())
                .expect("generated record must parse whole-document");
            let expected = value.as_str().expect("root string").to_owned();
            prop_assert!(
                chunked
                    .iter()
                    .any(|e| matches!(e, AuditEventBuf::Record(s, ..) if *s == expected)),
                "decoded value {expected:?} missing from audit"
            );
        }
    }

    /// Feeding the same stream through checkpoints (cancellation + fresh
    /// auditor anchored at the checkpoint) reproduces the one-shot events
    /// with absolute offsets preserved.
    #[test]
    fn checkpoint_resume_preserves_offsets(
        records in prop::collection::vec(valid_record_wire(), 2..8),
        cut in 1usize..200usize,
    ) {
        let mut stream = Vec::new();
        for (i, rec) in records.iter().enumerate() {
            if i > 0 {
                stream.push(b' ');
            }
            stream.extend_from_slice(rec);
        }
        let cut = cut.min(stream.len().saturating_sub(1)).max(1);

        let mut first = StringAuditor::with_chunk_hint(7);
        first.push_chunk(&stream[..cut]);
        let prefix = first.drain_events();
        let checkpoint = first.checkpoint();

        let mut tail = StringAuditor::with_chunk_hint_and_offset(256, checkpoint);
        tail.push_chunk(&stream[checkpoint..]);
        let mut merged = prefix;
        merged.extend(tail.drain_events());
        tail.finish().unwrap();

        let expected = audit_chunked(&stream, 4096);
        prop_assert_eq!(merged, expected);
        prop_assert_eq!(tail.checkpoint(), stream.len());
    }
}
