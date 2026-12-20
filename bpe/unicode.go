package bpe

import "unicode"

// Kept behind small functions so the splitter reads as classes rather than as
// unicode tables, and so a future change (say, treating combining marks with
// letters) has one place to land.
func unicodeIsSpace(r rune) bool { return unicode.IsSpace(r) }
func unicodeIsLetter(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsMark(r)
}
func unicodeIsDigit(r rune) bool { return unicode.IsDigit(r) || unicode.IsNumber(r) }
