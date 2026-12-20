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
	n := len(text)
	i := 0
	for i < n {
		r, size := utf8.DecodeRune(text[i:])
		if r == utf8.RuneError && size == 1 {
			// A byte that is not valid UTF-8 is its own piece, so splitting never
			// drops or rewrites anything.
			pieces = append(pieces, text[i:i+1])
			i++
			continue
		}
		class := classOf(r)
		if class == classSpace {
			j := i
			lastStart := i
			for j < n {
				r2, s2 := utf8.DecodeRune(text[j:])
				if r2 == utf8.RuneError && s2 == 1 {
					break
				}
				if classOf(r2) != classSpace {
					break
				}
				lastStart = j
				j += s2
			}
			if j >= n {
				pieces = append(pieces, text[i:j])
				i = j
				continue
			}
			if lastStart > i {
				pieces = append(pieces, text[i:lastStart])
			}
			// The last whitespace character joins the run that follows it.
			k := j
			next, size2 := utf8.DecodeRune(text[j:])
			nextClass := classOf(next)
			for k < n {
				r3, s3 := utf8.DecodeRune(text[k:])
				if r3 == utf8.RuneError && s3 == 1 {
					break
				}
				if classOf(r3) != nextClass {
					break
				}
				k += s3
			}
			_ = size2
			pieces = append(pieces, text[lastStart:k])
			i = k
			continue
		}
		j := i
		for j < n {
			r2, s2 := utf8.DecodeRune(text[j:])
			if r2 == utf8.RuneError && s2 == 1 {
				break
			}
			if classOf(r2) != class {
				break
			}
			j += s2
		}
		pieces = append(pieces, text[i:j])
		i = j
	}
	return pieces
}
