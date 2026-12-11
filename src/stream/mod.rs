//! Bounded, resumable auditing of JSON strings arriving in arbitrary chunks.
//!
//! The ordinary parse entry points require one contiguous document:
//! [`crate::serde::from_reader`] first does `read_to_end` into a buffer that
//! grows with the whole stream, and the string unescaper needs the complete
//! string plus SIMD padding in one allocation. A producer that hands over
//! fixed-size blocks of a very large stream therefore pays for the whole
//! concatenation up front and loses the input offset of anything that fails
//! mid-way.
//!
//! [`StringAuditor`] removes both limits:
//!
//! * **Bounded memory** — it keeps only the bytes of the record currently in
//!   flight plus one working chunk, never the whole stream. Bytes belonging to
//!   completed records are released as their events are taken out.
//! * **Resumable** — every state transition is driven by plain byte input, so
//!   an audit split into any sequence of [`StringAuditor::push_chunk`] calls
//!   yields exactly the same events as one call with the concatenated input.
//!   A paused audit, a cancelled record, or a malformed tail all resume from a
//!   deterministic checkpoint: the first byte after the last fully consumed
//!   record ([`StringAuditor::checkpoint`]).
//! * **Identical semantics** — each completed JSON string is decoded with the
//!   same in-place unescaping kernel used by stage 2
//!   ([`crate::impls::native::parse_str`]), while UTF-8 is validated by a
//!   streaming state machine ([`utf8::StreamingUtf8`]) that reports the first
//!   invalid byte at the same absolute offset a whole-document parse would.
//!
//! The wire format is a sequence of JSON string records separated by JSON
//! whitespace (spaces, tabs, `\n`, `\r`), for example one quoted record per
//! line. Anything outside a string that is not whitespace is reported as an
//! [`AuditIssue`] and skipped, mirroring stage 1's treatment of unquoted junk.
//!
//! ```
//! use simd_json::stream::{AuditEvent, StringAuditor};
//!
//! let stream = br#""hello\nworld" "escaped \"quote\"""#;
//! let mut auditor = StringAuditor::new();
//! // Feed the stream in deliberately awkward 7-byte blocks.
//! for block in stream.chunks(7) {
//!     auditor.push_chunk(block);
//! }
//! let mut got = Vec::new();
//! while let Some(event) = auditor.next_event() {
//!     if let AuditEvent::Record(record) = event {
//!         got.push(record.as_str().to_owned());
//!     }
//! }
//! assert_eq!(got, ["hello\nworld", "escaped \"quote\""]);
//! ```

mod utf8;

use utf8::StreamingUtf8;

use crate::error::{Error, ErrorType};
use crate::impls::native;
use crate::{InputView, SillyWrapper};
use std::mem::MaybeUninit;

/// Extra initialized bytes kept behind the rolling buffer's logical content.
///
/// The unescaping kernel performs SIMD-width over-reads while scanning for the
/// closing quote; this padding makes those reads in bounds exactly like the
/// padded copy [`crate::Deserializer`] builds for stage 2.
const PADDING: usize = crate::SIMDINPUT_LENGTH;

/// A JSON string record decoded from the stream.
///
/// The record borrows the auditor's rolling buffer. Its bytes have been
/// unescaped in place, so taking a record out does not allocate; the borrow is
/// released when the record is dropped (or when the next event is requested).
#[derive(Debug)]
pub struct StringRecord<'a> {
    decoded: &'a str,
    /// Absolute stream offset of the record's opening quote.
    start: usize,
    /// Absolute stream offset one past the record's closing quote.
    end: usize,
}

impl<'a> StringRecord<'a> {
    /// The decoded string content, with all JSON escapes resolved.
    #[must_use]
    pub fn as_str(&self) -> &'a str {
        self.decoded
    }

    /// Absolute byte offset of the record's opening `"` in the whole stream.
    #[must_use]
    pub fn start(&self) -> usize {
        self.start
    }

    /// Absolute byte offset one past the record's closing `"` in the whole
    /// stream, i.e. the first byte that belongs to the separator or the next
    /// record.
    #[must_use]
    pub fn end(&self) -> usize {
        self.end
    }
}

impl AsRef<str> for StringRecord<'_> {
    fn as_ref(&self) -> &str {
        self.decoded
    }
}

/// A non-fatal problem found while scanning the stream.
///
/// Issues never poison the auditor: after reporting one, scanning resumes at
/// the next deterministic boundary so subsequent valid records still come
/// through. A fatal end-of-stream condition (an unterminated record, a
/// multibyte sequence cut at the final boundary, or invalid UTF-8) is reported
/// separately by [`StringAuditor::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditIssue {
    /// Absolute stream offset of the offending byte.
    index: usize,
    /// What was wrong.
    kind: IssueKind,
}

/// Classification of an [`AuditIssue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueKind {
    /// A byte that is neither JSON whitespace nor part of a string appeared
    /// outside quotes.
    UnexpectedByte,
    /// A raw control character (`0x00..=0x1F`) appeared inside a string
    /// without being escaped.
    UnescapedControl,
    /// An invalid escape such as `\x`, at the backslash offset.
    InvalidEscape,
    /// A malformed `\u` escape (bad hex digit, or an unpaired surrogate), at
    /// the backslash offset.
    InvalidUnicodeEscape,
    /// A byte sequence that is not valid UTF-8, at the first invalid byte.
    InvalidUtf8,
}

impl AuditIssue {
    /// Absolute stream offset of the offending byte.
    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }

    /// What the problem was.
    #[must_use]
    pub fn kind(&self) -> IssueKind {
        self.kind
    }

    /// Convert the issue into the library's shared [`Error`] type, keeping the
    /// same index semantics as the whole-document parser.
    #[must_use]
    pub fn to_error(&self) -> Error {
        let err_type = match self.kind {
            IssueKind::UnexpectedByte => ErrorType::UnexpectedCharacter,
            IssueKind::UnescapedControl | IssueKind::InvalidEscape => ErrorType::InvalidEscape,
            IssueKind::InvalidUnicodeEscape => ErrorType::InvalidUnicodeCodepoint,
            IssueKind::InvalidUtf8 => ErrorType::InvalidUtf8,
        };
        Error::new(self.index, None, err_type)
    }
}

/// What the auditor produced for one scan step.
#[derive(Debug)]
pub enum AuditEvent<'a> {
    /// A complete, successfully decoded string record.
    Record(StringRecord<'a>),
    /// A recoverable problem; the auditor has already moved past it.
    Issue(AuditIssue),
}

impl<'a> AuditEvent<'a> {
    /// Borrow the contained record, if this event is a record.
    #[must_use]
    pub fn as_record(&self) -> Option<&StringRecord<'a>> {
        match self {
            AuditEvent::Record(r) => Some(r),
            AuditEvent::Issue(_) => None,
        }
    }

    /// Borrow the contained issue, if this event is an issue.
    #[must_use]
    pub fn as_issue(&self) -> Option<&AuditIssue> {
        match self {
            AuditEvent::Record(_) => None,
            AuditEvent::Issue(i) => Some(i),
        }
    }
}

/// Owned counterpart of [`AuditEvent`] returned by
/// [`StringAuditor::drain_events`]; the decoded string is copied so it
/// outlives the auditor's rolling buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditEventBuf {
    /// An owned decoded record: `(content, start_offset, end_offset)`.
    Record(String, usize, usize),
    /// A recoverable issue.
    Issue(AuditIssue),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Between records: only whitespace and opening quotes are legal.
    Gap,
    /// Inside a string, accumulating until the unescaped closing quote.
    InString,
}

/// Incremental, bounded auditor for a stream of JSON string records.
///
/// See the [module documentation](self) for the guarantees and wire format.
#[derive(Debug)]
pub struct StringAuditor {
    /// Rolling storage: `[0..len)` is unconsumed input, followed by
    /// [`PADDING`] initialized zero bytes for SIMD over-reads.
    buf: Vec<u8>,
    /// Logical content length; capacity is always at least `len + PADDING`.
    len: usize,
    /// Offset within `buf` up to which content has already been turned into
    /// events. `[0..consumed)` is reclaimable.
    consumed: usize,
    /// Absolute stream offset of `buf[0]`.
    base: usize,
    phase: Phase,
    /// Offset within `buf` of the current string's opening quote, while in
    /// [`Phase::InString`].
    string_start: usize,
    /// Offset within `buf` of the next interior byte to examine while in
    /// [`Phase::InString`]. Persisted across parking and compaction so a
    /// record spanning many chunks is scanned once, byte for byte, instead of
    /// restarting from the opening quote on every chunk (which would be
    /// quadratic in the record length).
    string_scan: usize,
    /// Whether the last scanned byte of the open string was a backslash, so a
    /// quote arriving in the next chunk is known to be escaped. Persisted
    /// across chunk boundaries and parking events.
    string_escaped: bool,
    utf8: StreamingUtf8,
    /// Absolute offset one past every UTF-8 error already turned into an
    /// event, so one invalid byte is never reported twice across records.
    utf8_reported_until: usize,
    /// Scratch storage the unescaper uses for strings containing escapes.
    escape_buf: Vec<MaybeUninit<u8>>,
}

impl Default for StringAuditor {
    fn default() -> Self {
        Self::new()
    }
}

impl StringAuditor {
    /// Create an empty auditor.
    #[must_use]
    pub fn new() -> Self {
        Self::with_chunk_hint(4096)
    }

    /// Create an auditor pre-sized for chunks of roughly `chunk_hint` bytes
    /// and records up to that size, avoiding the first few growth
    /// reallocations. The hint bounds nothing: larger chunks and records grow
    /// the rolling buffer on demand.
    #[must_use]
    pub fn with_chunk_hint(chunk_hint: usize) -> Self {
        Self::with_chunk_hint_and_offset(chunk_hint, 0)
    }

    /// As [`Self::with_chunk_hint`], but every reported offset is shifted by
    /// `start_offset`. Use this when resuming a stream from
    /// [`Self::checkpoint`]: feed the remaining bytes into an auditor created
    /// with the checkpoint as the start offset and all event offsets stay
    /// absolute within the original stream.
    #[must_use]
    pub fn with_chunk_hint_and_offset(chunk_hint: usize, start_offset: usize) -> Self {
        let cap = chunk_hint.max(1).saturating_add(PADDING);
        let buf = vec![0_u8; cap];
        let escape_cap = chunk_hint.max(PADDING).saturating_add(PADDING);
        let escape_buf = vec![MaybeUninit::new(0_u8); escape_cap];
        Self {
            buf,
            len: 0,
            consumed: 0,
            base: start_offset,
            phase: Phase::Gap,
            string_start: 0,
            string_scan: 0,
            string_escaped: false,
            utf8: StreamingUtf8::new(),
            utf8_reported_until: start_offset,
            escape_buf,
        }
    }

    /// Reset the auditor to its empty initial state while retaining all
    /// allocations, so it can be reused for another stream without growing
    /// buffers again.
    pub fn reset(&mut self) {
        self.buf[..self.len].fill(0);
        self.len = 0;
        self.consumed = 0;
        self.base = 0;
        self.phase = Phase::Gap;
        self.string_start = 0;
        self.string_scan = 0;
        self.string_escaped = false;
        self.utf8.reset();
        self.utf8_reported_until = 0;
        self.write_padding();
    }

    /// Absolute stream offset one past the last byte fully consumed into an
    /// event.
    ///
    /// This is the deterministic resume point: a stream replayed from this
    /// offset through a fresh auditor produces exactly the remaining events.
    /// Bytes before it may be discarded by the producer.
    #[must_use]
    pub fn checkpoint(&self) -> usize {
        self.base + self.consumed
    }

    /// Number of stream bytes currently held (records in flight plus bytes not
    /// yet scanned). This is the quantity the bounded-memory guarantee covers.
    #[must_use]
    pub fn buffered_len(&self) -> usize {
        self.len - self.consumed
    }

    /// Total rolling-buffer allocation in bytes, including the SIMD over-read
    /// padding. Exposed for tests that pin the bounded-memory guarantee.
    #[must_use]
    #[doc(hidden)]
    pub fn buffer_capacity_for_test(&self) -> usize {
        self.buf.len()
    }

    /// Append the next block of the stream.
    ///
    /// Chunk boundaries carry no semantic meaning: splitting or joining
    /// blocks never changes the emitted events.
    pub fn push_chunk(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        // Validate the new bytes against the state carried from previous
        // chunks, so a multibyte sequence split on a boundary stays valid.
        self.utf8.update(chunk, self.base + self.len);
        self.compact();
        let needed = self.len + chunk.len() + PADDING;
        if self.buf.len() < needed {
            // The whole allocation stays initialized: logical content lives
            // in `[0..len)` and `[len..len+PADDING)` is the SIMD over-read
            // zone, so growing fills the new tail with zeroes directly.
            self.buf.resize(needed, 0);
        }
        self.buf[self.len..self.len + chunk.len()].copy_from_slice(chunk);
        self.len += chunk.len();
        self.write_padding();
    }

    /// Keep the zero padding directly behind the logical content.
    #[cfg_attr(not(feature = "no-inline"), inline)]
    fn write_padding(&mut self) {
        self.buf[self.len..self.len + PADDING].fill(0);
    }

    /// Move unconsumed content to the front, reclaiming finished-record bytes.
    fn compact(&mut self) {
        if self.consumed == 0 {
            return;
        }
        debug_assert!(self.consumed <= self.len);
        if self.consumed < self.len {
            self.buf.copy_within(self.consumed..self.len, 0);
        }
        if self.phase == Phase::InString {
            // The opening quote and scan cursor never pass the scan position.
            debug_assert!(self.string_start <= self.consumed);
            debug_assert!(self.string_scan <= self.len);
            self.string_start -= self.consumed;
            self.string_scan = self.string_scan.saturating_sub(self.consumed);
        }
        self.len -= self.consumed;
        self.base += self.consumed;
        self.consumed = 0;
        self.write_padding();
    }

    /// Take the next event, or `None` when no complete event can be produced
    /// from the buffered bytes yet.
    pub fn next_event(&mut self) -> Option<AuditEvent<'_>> {
        if self.consumed >= self.len {
            return None;
        }
        match self.phase {
            Phase::Gap => self.scan_gap(),
            Phase::InString => self.scan_string(),
        }
    }

    /// Skip whitespace in [`Phase::Gap`], then either open a string or report
    /// the first junk byte.
    fn scan_gap(&mut self) -> Option<AuditEvent<'_>> {
        let mut i = self.consumed;
        while i < self.len {
            let b = self.buf[i];
            if is_ws(b) {
                i += 1;
                continue;
            }
            if b == b'"' {
                self.phase = Phase::InString;
                self.string_start = i;
                self.string_scan = i + 1;
                self.string_escaped = false;
                self.consumed = i;
                return self.scan_string();
            }
            // Unquoted junk: report the byte and step over it. Resuming at the
            // very next byte is the deterministic resync point.
            let index = self.base + i;
            self.consumed = i + 1;
            return Some(AuditEvent::Issue(AuditIssue {
                index,
                kind: IssueKind::UnexpectedByte,
            }));
        }
        self.consumed = i;
        None
    }

    /// Drain every event currently derivable from the buffered bytes. The
    /// returned events own their decoded copies, so they outlive the auditor's
    /// rolling buffer.
    pub fn drain_events(&mut self) -> Vec<AuditEventBuf> {
        let mut out = Vec::new();
        while let Some(event) = self.next_event() {
            out.push(match event {
                AuditEvent::Record(r) => {
                    AuditEventBuf::Record(r.decoded.to_owned(), r.start, r.end)
                }
                AuditEvent::Issue(i) => AuditEventBuf::Issue(i),
            });
        }
        out
    }

    /// Scan from the opening quote to an unescaped closing quote, then decode
    /// the complete record with the stage-2 unescaping kernel.
    ///
    /// Scanning resumes at the persisted `string_scan` cursor, so a record
    /// spread over many chunks costs one linear pass in total, not a fresh
    /// pass over the already-seen prefix on every chunk.
    fn scan_string(&mut self) -> Option<AuditEvent<'_>> {
        let start = self.string_start;
        let abs_start = self.base + start;
        let mut i = self.string_scan;
        // A backslash escapes exactly the byte that follows it, so an
        // escaped quote (`\"`) must not terminate the string. The parity is
        // persisted in `string_escaped` because the dangling backslash may be
        // the final buffered byte, with the escaped byte in the next chunk.
        let mut escaped = self.string_escaped;
        while i < self.len {
            let b = self.buf[i];
            if escaped {
                escaped = false;
                i += 1;
                continue;
            }
            if b == b'\\' {
                escaped = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                self.string_escaped = false;
                return Some(self.emit_record(start, i, abs_start));
            }
            i += 1;
        }
        // No closing quote in the buffered bytes: park deterministically at
        // the boundary, remembering both the resume cursor and whether a
        // backslash dangles. The whole open record (from `start`) stays in the
        // rolling buffer; nothing before the opening quote is reclaimable.
        self.string_scan = i;
        self.string_escaped = escaped;
        self.consumed = start;
        None
    }

    /// Decode `buf[start..=close]` (a complete quoted string) in place and
    /// hand it out, translating any kernel or validation error to an
    /// absolute-offset issue.
    fn emit_record(&mut self, start: usize, close: usize, abs_start: usize) -> AuditEvent<'_> {
        let record_end_abs = self.base + close + 1;

        // A whole-document parse rejects invalid UTF-8 before stage 2 and
        // therefore never materializes this string. Do the same: a record
        // containing a bad byte yields an issue, never an invalid `&str`. The
        // watermark guarantees each bad byte is reported exactly once.
        if let Some(bad) = self.utf8.invalid_at()
            && bad >= self.utf8_reported_until
            && bad < record_end_abs
        {
            self.utf8_reported_until = bad + 1;
            self.finish_record(close);
            return AuditEvent::Issue(AuditIssue {
                index: bad,
                kind: IssueKind::InvalidUtf8,
            });
        }

        // Stage 1 rejects unescaped control characters inside strings.
        if let Some(p) = self.buf[start + 1..close].iter().position(|&b| b <= 0x1F) {
            self.finish_record(close);
            return AuditEvent::Issue(AuditIssue {
                index: self.base + start + 1 + p,
                kind: IssueKind::UnescapedControl,
            });
        }

        // Ensure the escape scratch can hold the whole (worst-case 1:1)
        // decoded string plus SIMD over-read room.
        let record_len = close + 1 - start;
        if self.escape_buf.len() < record_len + PADDING {
            self.escape_buf
                .resize(record_len + PADDING, MaybeUninit::new(0));
        }

        let view = InputView::from_slice(&self.buf[..self.len + PADDING]);
        let result = unsafe {
            native::parse_str(
                SillyWrapper::from(self.buf.as_mut_ptr()),
                view,
                &mut self.escape_buf,
                start,
            )
        };
        match result {
            Ok(decoded) => {
                let out_len = decoded.len();
                debug_assert_eq!(decoded.as_ptr(), unsafe {
                    self.buf.as_ptr().add(start + 1)
                });
                // Re-borrow through the auditor's own lifetime; the bytes were
                // just validated/decoded by the kernel.
                let decoded_str: &str = unsafe {
                    core::str::from_utf8_unchecked(core::slice::from_raw_parts(
                        self.buf.as_ptr().add(start + 1),
                        out_len,
                    ))
                };
                self.finish_record(close);
                AuditEvent::Record(StringRecord {
                    decoded: decoded_str,
                    start: abs_start,
                    end: record_end_abs,
                })
            }
            Err(err) => {
                let kind = match err.error() {
                    ErrorType::InvalidUnicodeCodepoint => IssueKind::InvalidUnicodeEscape,
                    _ => IssueKind::InvalidEscape,
                };
                // The kernel reports offsets relative to the byte after the
                // opening quote; translate to the absolute stream offset.
                let index = abs_start + 1 + err.index();
                self.finish_record(close);
                AuditEvent::Issue(AuditIssue { index, kind })
            }
        }
    }

    /// Mark the record ending at the closing quote `close` as consumed and
    /// return to gap scanning.
    #[cfg_attr(not(feature = "no-inline"), inline)]
    fn finish_record(&mut self, close: usize) {
        self.consumed = close + 1;
        self.phase = Phase::Gap;
    }

    /// Validate the end of the stream after all chunks have been pushed.
    ///
    /// # Errors
    ///
    /// * [`ErrorType::UnterminatedString`] if the final bytes open a string
    ///   whose closing quote never arrives.
    /// * [`ErrorType::InvalidUtf8`] if a multibyte sequence is cut by the end,
    ///   or an invalid byte was never reached by record scanning.
    ///
    /// On success every buffered byte has been consumed and
    /// [`Self::checkpoint`] equals the total stream length.
    pub fn finish(&mut self) -> Result<(), Error> {
        if let Some(bad) = self.utf8.invalid_at()
            && bad >= self.utf8_reported_until
        {
            return Err(Error::new(bad, None, ErrorType::InvalidUtf8));
        }
        if !self.utf8.is_at_boundary() {
            return Err(Error::new(
                self.base + self.len,
                None,
                ErrorType::InvalidUtf8,
            ));
        }
        if self.phase == Phase::InString {
            return Err(Error::new(
                self.base + self.string_start,
                Some('"'),
                ErrorType::UnterminatedString,
            ));
        }
        // Drain any whitespace/junk still buffered so the checkpoint reaches
        // the total length; non-whitespace would already have been emitted.
        let _ = self.drain_events();
        Ok(())
    }
}

#[cfg_attr(not(feature = "no-inline"), inline)]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[cfg(test)]
mod tests;
