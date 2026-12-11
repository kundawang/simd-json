//! Streaming, chunk-boundary-safe UTF-8 validator.
//!
//! Unlike [`core::str::from_utf8`], which can only see one contiguous slice,
//! this state machine carries the state of a multibyte sequence across the
//! arbitrary chunk boundaries a [`super::StringAuditor`] is fed. A sequence
//! split between two chunks (e.g. the lead byte of a 3-byte sequence in one
//! chunk and its continuation bytes in the next) is accepted; a byte that
//! violates the grammar is rejected at its own absolute byte offset, matching
//! the position `str::from_utf8` would report on the concatenated stream.

/// State of the UTF-8 decoder between chunks.
///
/// The pending state remembers the code point assembled so far (`cp`), the
/// number of continuation bytes still expected, and the inclusive range the
/// final code point must fall into. The lower bound rejects overlong
/// encodings; the upper bound rejects UTF-16 surrogate halves and code points
/// beyond `U+10FFFF`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Utf8State {
    /// Between code points, expecting a lead byte or ASCII.
    Accept,
    /// Inside a multibyte sequence:
    /// `(cp_assembled, continuations_left, min_cp, max_cp)`.
    Pending(u32, u8, u32, u32),
    /// Sentinel reached exactly when a byte violates the UTF-8 grammar.
    Invalid,
}

/// A UTF-8 validator that survives chunk boundaries and remembers the first
/// invalid byte's absolute offset in the stream.
#[derive(Debug, Clone)]
pub(super) struct StreamingUtf8 {
    state: Utf8State,
    /// Absolute offset of the first invalid byte seen, if any.
    invalid_at: Option<usize>,
}

impl Default for StreamingUtf8 {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingUtf8 {
    /// Start a fresh validation.
    #[cfg_attr(not(feature = "no-inline"), inline)]
    pub(super) fn new() -> Self {
        Self {
            state: Utf8State::Accept,
            invalid_at: None,
        }
    }

    /// Reset all state, including a latched error, so the validator can be
    /// reused for a new stream.
    #[cfg_attr(not(feature = "no-inline"), inline)]
    pub(super) fn reset(&mut self) {
        self.state = Utf8State::Accept;
        self.invalid_at = None;
    }

    /// Feed one chunk. `base` is the absolute stream offset of `chunk[0]`.
    ///
    /// Validation never short-circuits: every byte is consumed so that the
    /// state at the end of the chunk is correct even after an error, which
    /// keeps resynchronisation deterministic.
    pub(super) fn update(&mut self, chunk: &[u8], base: usize) {
        let mut state = self.state;
        for (i, &byte) in chunk.iter().enumerate() {
            state = next_state(state, byte);
            if state == Utf8State::Invalid {
                if self.invalid_at.is_none() {
                    self.invalid_at = Some(base + i);
                }
                // Resume decoding from the next byte as a fresh code point,
                // matching `from_utf8`'s per-sequence error reporting.
                state = Utf8State::Accept;
            }
        }
        self.state = state;
    }

    /// Absolute offset of the first invalid byte, or `None` if everything fed
    /// so far (including any sequence still open at the last boundary) is
    /// valid.
    #[cfg_attr(not(feature = "no-inline"), inline)]
    pub(super) fn invalid_at(&self) -> Option<usize> {
        self.invalid_at
    }

    /// Whether the validator sits between complete code points and can
    /// therefore be parked at a chunk boundary.
    #[cfg_attr(not(feature = "no-inline"), inline)]
    pub(super) fn is_at_boundary(&self) -> bool {
        matches!(self.state, Utf8State::Accept)
    }
}

#[cfg_attr(not(feature = "no-inline"), inline)]
fn next_state(state: Utf8State, byte: u8) -> Utf8State {
    let b = u32::from(byte);
    match state {
        Utf8State::Accept => match byte {
            0x00..=0x7F => Utf8State::Accept,
            // 2-byte: C2..=DF, always non-overlong.
            0xC2..=0xDF => Utf8State::Pending(b & 0x1F, 1, 0x80, 0x7FF),
            // 3-byte: E0 needs A0..=BF next (min 0x800); ED must stay below
            // the surrogate range (max 0xD7FF); ordinary leads span U+0800..
            // U+FFFF.
            0xE0 => Utf8State::Pending(b & 0x0F, 2, 0x800, 0xFFFF),
            0xE1..=0xEC | 0xEE..=0xEF => Utf8State::Pending(b & 0x0F, 2, 0x80, 0xFFFF),
            0xED => Utf8State::Pending(b & 0x0F, 2, 0x800, 0xD7FF),
            // 4-byte sequences all decode into U+10000..=U+10FFFF. The
            // continuation-byte range check rejects F0's overlong starts and
            // F4's out-of-range ends via the assembled code-point bound.
            0xF0..=0xF4 => Utf8State::Pending(b & 0x07, 3, 0x0001_0000, 0x0010_FFFF),
            // Continuation byte without a lead, or an impossible lead.
            _ => Utf8State::Invalid,
        },
        Utf8State::Pending(cp, left, min, max) => {
            if !(0x80..=0xBF).contains(&b) {
                return Utf8State::Invalid;
            }
            let cp = (cp << 6) | (b & 0x3F);
            if left == 1 {
                if !(min..=max).contains(&cp) {
                    return Utf8State::Invalid;
                }
                Utf8State::Accept
            } else {
                // The bounds only constrain the final assembled point; carry
                // them through untouched.
                Utf8State::Pending(cp, left - 1, min, max)
            }
        }
        Utf8State::Invalid => Utf8State::Accept,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_all(bytes: &[u8]) -> Option<usize> {
        let mut v = StreamingUtf8::new();
        v.update(bytes, 0);
        v.invalid_at()
    }

    #[test]
    fn ascii_and_valid_multibyte() {
        assert_eq!(validate_all("héllo 日本語 🎉".as_bytes()), None);
    }

    #[test]
    fn split_every_way_is_still_valid() {
        let data = "a日b🎉cß".as_bytes();
        for cut in 0..=data.len() {
            let mut v = StreamingUtf8::new();
            v.update(&data[..cut], 0);
            v.update(&data[cut..], cut);
            assert_eq!(v.invalid_at(), None, "split at {cut}");
            assert!(v.is_at_boundary());
        }
    }

    #[test]
    fn reports_same_offset_as_from_utf8() {
        let mut data = b"abc".to_vec();
        data.push(0xFF); // invalid lead byte at offset 3
        data.extend_from_slice(b"ok");
        let expected = core::str::from_utf8(&data)
            .expect_err("the 0xFF byte makes this invalid")
            .valid_up_to();
        assert_eq!(validate_all(&data), Some(expected));
    }

    #[test]
    fn truncated_sequence_rejected_on_continuation() {
        // Lead of a 3-byte sequence, then a non-continuation byte.
        let data = [b'a', 0xE4, b'x'];
        assert_eq!(validate_all(&data), Some(2));
    }

    #[test]
    fn overlong_and_surrogates_are_rejected() {
        assert!(validate_all(&[0xC0, 0x80]).is_some()); // overlong NUL
        assert!(validate_all(&[0xE0, 0x80, 0x80]).is_some()); // overlong
        assert!(validate_all(&[0xED, 0xA0, 0x80]).is_some()); // U+D800 surrogate
        assert!(validate_all(&[0xF4, 0x90, 0x80, 0x80]).is_some()); // > U+10FFFF
        assert!(validate_all(&[0xF0, 0x80, 0x80, 0x80]).is_some()); // overlong 4-byte
    }

    #[test]
    fn boundary_code_points_are_accepted() {
        // Smallest 2-, 3- and 4-byte encodings, and the largest valid point.
        assert_eq!(validate_all(&[0xC2, 0x80]), None); // U+0080
        assert_eq!(validate_all(&[0xE0, 0xA0, 0x80]), None); // U+0800
        assert_eq!(validate_all(&[0xF0, 0x90, 0x80, 0x80]), None); // U+10000
        assert_eq!(validate_all(&[0xF4, 0x8F, 0xBF, 0xBF]), None); // U+10FFFF
        assert_eq!(validate_all(&[0xED, 0x9F, 0xBF]), None); // U+D7FF, last before surrogates
        assert_eq!(validate_all(&[0xEE, 0x80, 0x80]), None); // U+E000, first after surrogates
    }

    #[test]
    fn boundary_inside_sequence_stays_pending() {
        let mut v = StreamingUtf8::new();
        v.update(&[0xE4], 0);
        assert!(!v.is_at_boundary());
        assert_eq!(v.invalid_at(), None);
        v.update(&[0xB8, 0xAD], 1); // 中
        assert!(v.is_at_boundary());
        assert_eq!(v.invalid_at(), None);
    }

    #[test]
    fn error_offset_is_absolute_across_chunks() {
        let mut v = StreamingUtf8::new();
        v.update(&[b'z', b'z', 0xE4], 10); // open sequence at stream offset 12
        v.update(b"!", 13); // bad continuation at stream offset 13
        assert_eq!(v.invalid_at(), Some(13));
    }
}
