package bpe

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

func TestSplitCases(t *testing.T) {
	cases := map[string][]string{
		"hello world": {"hello", " world"},
		"  hello":     {" ", " hello"},
		"a  b":        {"a", " ", " b"},
		"123abc":      {"123", "abc"},
		"don't":       {"don", "'", "t"},
		"3.14 is pi":  {"3", ".", "14", " is", " pi"},
		"café 東京":     {"café", " 東京"},
		"":            nil,
		"\n\n":        {"\n\n"},
		"line\nbreak": {"line", "\nbreak"},
		"  ":          {"  "},
		"a, b!":       {"a", ",", " b", "!"},
		"tab\there":   {"tab", "\there"},
	}
	for input, want := range cases {
		got := Split([]byte(input))
		gotStrings := make([]string, len(got))
		for i, piece := range got {
			gotStrings[i] = string(piece)
		}
		if len(gotStrings) != len(want) {
			t.Fatalf("%q split into %v, want %v", input, gotStrings, want)
		}
		for i := range want {
			if gotStrings[i] != want[i] {
				t.Fatalf("%q split into %v, want %v", input, gotStrings, want)
			}
		}
	}
}

func TestSplitKeepsEveryByte(t *testing.T) {
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		t.Skipf("no corpus: %v", err)
	}
	pieces := Split(text)
	if len(pieces) == 0 {
		t.Fatal("no pieces")
	}
	joined := strings.Builder{}
	joined.Grow(len(text))
	for _, piece := range pieces {
		joined.Write(piece)
	}
	if joined.String() != string(text) {
		t.Fatalf("pieces do not concatenate back to the corpus: %d bytes in, %d out",
			len(text), joined.Len())
	}
	for _, piece := range pieces {
		if len(piece) == 0 {
			t.Fatal("splitter produced an empty piece")
		}
	}
	t.Logf("%d bytes split into %d pieces, average %.2f bytes", len(text), len(pieces),
		float64(len(text))/float64(len(pieces)))
}

func TestSplitHandlesInvalidUTF8(t *testing.T) {
	input := []byte{0x61, 0xff, 0x62}
	pieces := Split(input)
	var back []byte
	for _, piece := range pieces {
		back = append(back, piece...)
	}
	if string(back) != string(input) {
		t.Fatalf("invalid UTF-8 was not preserved: %v vs %v", back, input)
	}
}

func TestTrainingSeesSpacesAndSplitsWordsFromTheirLeadingSpace(t *testing.T) {
	corpus := []byte("the the the  the the them theme the the of of of of of")
	v := Train(corpus, 40)
	withSpace := 0
	for rank, pair := range v.Merges {
		left, err := v.Token(pair.Left)
		if err != nil {
			t.Fatal(err)
		}
		merged, err := v.Token(256 + rank)
		if err != nil {
			t.Fatal(err)
		}
		if len(merged) > 0 && merged[0] == ' ' {
			withSpace++
		}
		if len(left) == 0 {
			t.Fatalf("merge %d has an empty left token", rank)
		}
	}
	if withSpace == 0 {
		t.Fatal("no merge starts with a space, so training still cannot see word boundaries")
	}
	plain := v.EncodeHeap([]byte("the"))
	spaced := v.EncodeHeap([]byte(" the"))
	if equal(plain, spaced) {
		t.Fatalf("\"the\" and \" the\" encode identically (%v), so the split bought nothing", plain)
	}
}

func TestPieceEndWalksTheSamePiecesAsSplit(t *testing.T) {
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		t.Skipf("no corpus: %v", err)
	}
	inputs := [][]byte{text, []byte(""), []byte("a"), []byte("  "), []byte("a  b\n\tc"), []byte("café 東京 🌧"), {0xff, 0xfe, 'a'}, []byte("trailing   ")}
	for _, input := range inputs {
		pieces := Split(input)
		var joined []byte
		var walked [][]byte
		for i := 0; i < len(input); {
			j := pieceEnd(input, i)
			if j <= i {
				t.Fatalf("pieceEnd made no progress at %d in %q", i, input)
			}
			walked = append(walked, input[i:j])
			joined = append(joined, input[i:j]...)
			i = j
		}
		if len(walked) != len(pieces) {
			t.Fatalf("walked %d pieces, Split returned %d for %q", len(walked), len(pieces), input)
		}
		for k := range walked {
			if !bytes.Equal(walked[k], pieces[k]) {
				t.Fatalf("piece %d differs: walked %q, Split %q", k, walked[k], pieces[k])
			}
		}
		if !bytes.Equal(joined, input) {
			t.Fatalf("pieces do not concatenate back to the input for %q", input)
		}
	}
}
