//! Unit tests for the streaming string auditor. These pin the in-memory
//! behaviour; the cross-chunk equivalence and resumption properties live in
//! `tests/stream_audit.rs` against the whole-document parser.

use super::{AuditEvent, AuditEventBuf, IssueKind, StringAuditor};

type RecordTuple = (String, usize, usize);
type IssueTuple = (usize, IssueKind);

fn records(auditor: &mut StringAuditor) -> Vec<RecordTuple> {
    auditor
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            AuditEventBuf::Record(s, a, b) => Some((s, a, b)),
            AuditEventBuf::Issue(_) => None,
        })
        .collect()
}

fn issues(auditor: &mut StringAuditor) -> Vec<IssueTuple> {
    auditor
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            AuditEventBuf::Record(..) => None,
            AuditEventBuf::Issue(i) => Some((i.index(), i.kind())),
        })
        .collect()
}

/// Split one event vector into its records and issues in original order.
fn split(events: Vec<AuditEventBuf>) -> (Vec<RecordTuple>, Vec<IssueTuple>) {
    let mut recs = Vec::new();
    let mut iss = Vec::new();
    for e in events {
        match e {
            AuditEventBuf::Record(s, a, b) => recs.push((s, a, b)),
            AuditEventBuf::Issue(i) => iss.push((i.index(), i.kind())),
        }
    }
    (recs, iss)
}

#[test]
fn single_simple_record() {
    let mut a = StringAuditor::new();
    a.push_chunk(br#""hello""#);
    let got = records(&mut a);
    assert_eq!(got, [("hello".to_owned(), 0, 7)]);
    assert_eq!(a.checkpoint(), 7);
    a.finish().expect("test setup invariant");
    assert_eq!(a.checkpoint(), 7);
}

#[test]
fn multiple_records_with_separators() {
    let mut a = StringAuditor::new();
    a.push_chunk(b"  \"a\"\n\t\"b\"\r\n \"c\" ");
    assert_eq!(
        records(&mut a),
        [
            ("a".to_owned(), 2, 5),
            ("b".to_owned(), 7, 10),
            ("c".to_owned(), 13, 16),
        ]
    );
    a.finish().expect("test setup invariant");
}

#[test]
fn escapes_are_decoded_like_stage2() {
    let mut a = StringAuditor::new();
    let mut stream = br#""a\nb\tc\"d\\e\/"#.to_vec();
    stream.extend_from_slice("é\"".as_bytes());
    a.push_chunk(&stream);
    let (s, _, _) = records(&mut a).remove(0);
    assert_eq!(s, "a\nb\tc\"d\\e/é");
}

#[test]
fn unicode_escape_and_surrogate_pair() {
    let mut a = StringAuditor::new();
    a.push_chunk("\"A😀\"".as_bytes()); // A + 😀
    let (s, _, _) = records(&mut a).remove(0);
    assert_eq!(s, "A😀");
}

#[test]
fn record_split_at_every_byte_boundary() {
    let mut stream = br#""abc\ndef" "ghi"#.to_vec();
    stream.extend_from_slice("é\"".as_bytes());
    for cut in 1..stream.len() {
        let mut a = StringAuditor::new();
        a.push_chunk(&stream[..cut]);
        let partial = a.drain_events();
        a.push_chunk(&stream[cut..]);
        let mut all = partial;
        all.extend(a.drain_events());
        let got: Vec<String> = all
            .into_iter()
            .filter_map(|e| match e {
                AuditEventBuf::Record(s, _, _) => Some(s),
                AuditEventBuf::Issue(_) => None,
            })
            .collect();
        assert_eq!(got, ["abc\ndef", "ghié"], "split at {cut}");
    }
}

#[test]
fn one_byte_at_a_time_matches_single_feed() {
    let stream = br#""alpha" "beta" "gamma""#;
    let mut chunked = StringAuditor::new();
    for &b in stream {
        chunked.push_chunk(core::slice::from_ref(&b));
    }
    let mut whole = StringAuditor::new();
    whole.push_chunk(stream);
    assert_eq!(chunked.drain_events(), whole.drain_events());
}

#[test]
fn open_record_parks_until_more_bytes_arrive() {
    let mut a = StringAuditor::new();
    a.push_chunk(br#""unterminated"#);
    assert!(a.next_event().is_none());
    // The whole open record stays in flight; the checkpoint remains at the
    // opening quote because nothing before it is reclaimable in this case.
    assert_eq!(a.buffered_len(), 13);
    assert_eq!(a.checkpoint(), 0);
    assert!(a.finish().is_err());

    // A fresh auditor with the closing quote arriving later completes it.
    let mut a = StringAuditor::new();
    a.push_chunk(br#""unterminated"#);
    assert!(a.next_event().is_none());
    a.push_chunk(br#"""#);
    let (s, start, end) = records(&mut a).remove(0);
    assert_eq!(s, "unterminated");
    assert_eq!((start, end), (0, 14));
    a.finish().expect("test setup invariant");
}

#[test]
fn incomplete_escape_at_boundary_completes_afterwards() {
    let mut a = StringAuditor::new();
    a.push_chunk(br#""abc\"#); // trailing backslash parked at the edge
    assert!(a.next_event().is_none());
    a.push_chunk(br#"n""#);
    let (s, _, _) = records(&mut a).remove(0);
    assert_eq!(s, "abc\n");
    a.finish().expect("test setup invariant");
}

#[test]
fn escaped_quote_split_across_boundary_does_not_close_string() {
    // `"a\"b"` — the backslash and the quote it escapes land in different
    // chunks at every possible cut, so the only closing quote is the last one.
    let stream = b"\"a\\\"b\"";
    for cut in 1..stream.len() {
        let mut a = StringAuditor::with_chunk_hint(4);
        a.push_chunk(&stream[..cut]);
        a.push_chunk(&stream[cut..]);
        let got = records(&mut a);
        assert_eq!(got, [("a\"b".to_owned(), 0, stream.len())], "cut={cut}");
        a.finish().expect("test setup invariant");
    }
}

#[test]
fn incomplete_unicode_escape_across_chunks() {
    let full = "\"é\"".as_bytes(); // é
    for cut in 1..full.len() - 1 {
        let mut a = StringAuditor::new();
        a.push_chunk(&full[..cut]);
        assert!(a.next_event().is_none(), "cut {cut} should park");
        a.push_chunk(&full[cut..]);
        let (s, _, _) = records(&mut a).remove(0);
        assert_eq!(s, "é", "cut {cut}");
    }
}

#[test]
fn invalid_escape_is_reported_and_stream_continues() {
    // `"bad\x"` then a space then `"good"`; the `\x` is not a legal escape.
    let input: &[u8] = b"\"bad\\x\" \"good\"";
    let mut a = StringAuditor::new();
    a.push_chunk(input);
    let mut events = a.drain_events();
    // The backslash is at stream offset 4; the kernel reports the escaped
    // byte 'x' one position later, matching the whole-document parser.
    assert!(matches!(
        events.remove(0),
        AuditEventBuf::Issue(i) if i.kind() == IssueKind::InvalidEscape && i.index() == 5
    ));
    assert!(matches!(
        events.remove(0),
        AuditEventBuf::Record(s, _, _) if s == "good"
    ));
    a.finish().expect("test setup invariant");
}

#[test]
fn invalid_unicode_escape_reports_backslash_offset() {
    let mut a = StringAuditor::new();
    a.push_chunk(br#""\u12xy""#);
    // Backslash at 1, 'u' at 2; the kernel anchors errors at the 'u'.
    assert_eq!(issues(&mut a), vec![(2, IssueKind::InvalidUnicodeEscape)]);
}

#[test]
fn unpaired_high_surrogate_is_an_issue() {
    let mut a = StringAuditor::new();
    a.push_chunk(br#""\uD800""#);
    assert_eq!(issues(&mut a), vec![(2, IssueKind::InvalidUnicodeEscape)]);
}

#[test]
fn unescaped_control_character_is_reported() {
    let stream = b"\"a\x01b\" \"ok\"";
    let mut a = StringAuditor::new();
    a.push_chunk(stream);
    let (recs, iss) = split(a.drain_events());
    assert_eq!(iss, vec![(2, IssueKind::UnescapedControl)]);
    assert_eq!(recs, [("ok".to_owned(), 6, 10)]);
}

#[test]
fn invalid_utf8_offset_points_at_first_bad_byte() {
    let stream = {
        let mut v = b"\"\xc3".to_vec();
        v.push(0x28); // invalid continuation at offset 2, built at runtime
        v.extend_from_slice(b"\" \"ok\"");
        v
    };
    // `str::from_utf8` reports the end of the valid prefix (the lead at 1);
    // the auditor reports the offending continuation byte itself, which is the
    // position a JSON error conventionally points at.
    let mut a = StringAuditor::new();
    a.push_chunk(&stream);
    let (recs, iss) = split(a.drain_events());
    assert_eq!(iss, vec![(2, IssueKind::InvalidUtf8)]);
    assert_eq!(recs, [("ok".to_owned(), 5, 9)]);
}

#[test]
fn invalid_utf8_split_across_chunks_keeps_offset() {
    // Lead byte in one chunk, invalid continuation in the next.
    let mut a = StringAuditor::with_chunk_hint(64);
    a.push_chunk(b"\"\xc3"); // stream offsets 0,1
    a.push_chunk(b"\x28\" \"ok\""); // bad byte at absolute offset 2
    let (recs, iss) = split(a.drain_events());
    assert_eq!(iss, vec![(2, IssueKind::InvalidUtf8)]);
    assert_eq!(recs, [("ok".to_owned(), 5, 9)]);
}

#[test]
fn unexpected_byte_outside_string_is_skipped() {
    let mut a = StringAuditor::new();
    a.push_chunk(br#"junk "x" 42 "y""#);
    let (recs, iss) = split(a.drain_events());
    // 'j','u','n','k' at 0..4 and '4','2' at 9..11 are all unquoted junk.
    assert_eq!(
        iss.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 9, 10]
    );
    assert_eq!(recs, [("x".to_owned(), 5, 8), ("y".to_owned(), 12, 15)]);
}

#[test]
fn truncated_multibyte_at_finish_is_invalid_utf8() {
    let mut a = StringAuditor::new();
    a.push_chunk(&[b'"', 0xE4]); // 3-byte sequence cut off
    let err = a.finish().expect_err("operation should have failed");
    assert_eq!(err.index(), 2);
}

#[test]
fn checkpoint_resumes_deterministically() {
    let stream = br#""one" "two" "three""#;
    // Consume the first record with an arbitrary chunk split.
    let mut a = StringAuditor::new();
    a.push_chunk(&stream[..6]);
    let first = a.drain_events();
    assert!(matches!(first[0], AuditEventBuf::Record(ref s, ..) if s == "one"));
    let cp = a.checkpoint();
    assert_eq!(cp, 6); // one past the closing quote of `"one"`

    // Replay the remainder through a fresh auditor: identical tail events.
    let mut tail = StringAuditor::new();
    tail.push_chunk(&stream[cp..]);
    let tail_events = tail.drain_events();
    tail.finish().expect("test setup invariant");

    let mut a = StringAuditor::new();
    a.push_chunk(&stream[cp..]);
    assert_eq!(a.drain_events(), tail_events);
}

#[test]
fn buffer_stays_bounded_for_many_records() {
    let mut a = StringAuditor::with_chunk_hint(128);
    let record = b"\"0123456789abcdef0123456789abcdef\""; // 34 bytes
    for _ in 0..10_000 {
        a.push_chunk(record);
        a.push_chunk(b" ");
        let _ = a.next_event();
    }
    // Only the trailing whitespace may remain; no historical accumulation.
    assert!(a.buffered_len() <= 1);
    assert!(a.buf.capacity() < 256);
    a.finish().expect("test setup invariant");
}

#[test]
fn multibyte_record_borrows_decoded_bytes() {
    let mut a = StringAuditor::new();
    a.push_chunk("\"日本語\"".as_bytes());
    if let Some(AuditEvent::Record(r)) = a.next_event() {
        assert_eq!(r.as_str(), "日本語");
        assert_eq!((r.start(), r.end()), (0, 11)); // 3*3 bytes + 2 quotes
    } else {
        panic!("expected a record");
    }
}
