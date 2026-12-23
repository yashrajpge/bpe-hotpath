package bpe

import "unicode/utf8"

// pieceClass is what the splitter groups runs by.
type pieceClass int

const (
	classSpace pieceClass = iota
	classLetter
	classDigit
	classOther
)

func classOf(r rune) pieceClass {
	switch {
	case r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f':
		return classSpace
	case unicodeIsSpace(r):
		return classSpace
	case unicodeIsLetter(r):
		return classLetter
	case unicodeIsDigit(r):
		return classDigit
	default:
		return classOther
	}
}

// Split cuts text into the pieces the trainer counts and the encoder is
// expected to see.
//
// It is GPT-2-shaped rather than GPT-2-identical: a run of letters, of digits or
// of punctuation is one piece, and the last character of a whitespace run joins
// the piece that follows it, which is what keeps a leading space attached to a
// word. Splitting on whitespace alone, as this package used to do, means no
// merge can ever contain a space, so "the" and " the" cannot be different
// tokens. With this splitter they can.
//
// The one invariant that matters is that the pieces concatenate back to the
// input exactly; the tests check it over the whole corpus, not on a few
// examples.
func Split(text []byte) [][]byte {
	pieces := make([][]byte, 0, len(text)/4+1)
	for i := 0; i < len(text); {
		j := pieceEnd(text, i)
		pieces = append(pieces, text[i:j])
		i = j
	}
	return pieces
}

// pieceEnd returns the end offset of the piece starting at i.
//
// It is the only implementation of the splitter's rules. Split collects the
// offsets into a slice and the encoders walk them one at a time, which is what
// keeps the pieces the trainer counted and the pieces the encoder merges inside
// from drifting apart. A caller that wants the pieces without the allocation
// walks the text with this function.
func pieceEnd(text []byte, i int) int {
	n := len(text)
	r, size := utf8.DecodeRune(text[i:])
	if r == utf8.RuneError && size == 1 {
		// A byte that is not valid UTF-8 is its own piece.
		return i + 1
	}
	class := classOf(r)
	if class != classSpace {
		j := i
		for j < n {
			r2, s2 := utf8.DecodeRune(text[j:])
			if r2 == utf8.RuneError && s2 == 1 || classOf(r2) != class {
				break
			}
			j += s2
		}
		return j
	}
	// A whitespace run: everything but the last character is its own piece, and
	// the last character joins the run that follows it.
	j := i
	lastStart := i
	for j < n {
		r2, s2 := utf8.DecodeRune(text[j:])
		if r2 == utf8.RuneError && s2 == 1 || classOf(r2) != classSpace {
			break
		}
		lastStart = j
		j += s2
	}
	if j >= n {
		return j
	}
	if lastStart > i {
		return lastStart
	}
	k := j
	next, _ := utf8.DecodeRune(text[j:])
	nextClass := classOf(next)
	for k < n {
		r3, s3 := utf8.DecodeRune(text[k:])
		if r3 == utf8.RuneError && s3 == 1 || classOf(r3) != nextClass {
			break
		}
		k += s3
	}
	return k
}

// encodePieces walks text with the splitter and concatenates the encoding of
// each piece. Merges never cross a piece boundary, because the trainer only ever
// counted pairs inside one piece.
func encodePieces(text []byte, encode func(piece []byte) []int) []int {
	if len(text) == 0 {
		return nil
	}
	var out []int
	for i := 0; i < len(text); {
		j := pieceEnd(text, i)
		out = append(out, encode(text[i:j])...)
		i = j
	}
	return out
}
