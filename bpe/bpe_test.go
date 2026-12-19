package bpe

import (
	"bytes"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

const sample = `It is a truth universally acknowledged, that a single man in possession
of a good fortune, must be in want of a wife.
However little known the feelings or views of such a man may be on his first
entering a neighbourhood, this truth is so well fixed in the minds of the
surrounding families, that he is considered as the rightful property of some one
or other of their daughters.`

func trainSample(t *testing.T, merges int) *Vocab {
	t.Helper()
	v := Train([]byte(sample), merges)
	if len(v.Merges) == 0 {
		t.Fatal("training produced no merges")
	}
	return v
}

func TestTrainIsDeterministic(t *testing.T) {
	a := Train([]byte(sample), 40)
	b := Train([]byte(sample), 40)
	if len(a.Merges) != len(b.Merges) {
		t.Fatalf("merge counts differ: %d vs %d", len(a.Merges), len(b.Merges))
	}
	for i := range a.Merges {
		if a.Merges[i] != b.Merges[i] {
			t.Fatalf("merge %d differs: %v vs %v", i, a.Merges[i], b.Merges[i])
		}
	}
}

func TestTrainStopsWhenNothingIsLeftToMerge(t *testing.T) {
	v := Train([]byte("aa"), 10)
	if len(v.Merges) != 1 {
		t.Fatalf("expected a single merge for a two-symbol corpus, got %d", len(v.Merges))
	}
}

func TestMergedTokenBytesAreConcatenation(t *testing.T) {
	v := trainSample(t, 60)
	for rank, pair := range v.Merges {
		left, err := v.Token(pair.Left)
		if err != nil {
			t.Fatal(err)
		}
		right, err := v.Token(pair.Right)
		if err != nil {
			t.Fatal(err)
		}
		merged, err := v.Token(256 + rank)
		if err != nil {
			t.Fatal(err)
		}
		want := string(left) + string(right)
		if string(merged) != want {
			t.Fatalf("merge %d token is %q, want %q", rank, merged, want)
		}
	}
}

func TestEncodersAgreeOnCorpusText(t *testing.T) {
	v := trainSample(t, 120)
	inputs := []string{sample, "of a good fortune", "zzzz qqqq", "", "a", "  spaced   out  ", "naïve café 東京"}
	random := rand.New(rand.NewSource(7))
	words := []string{"a", "the", "of", "fortune", "daughters", "universally", "wife"}
	for i := 0; i < 200; i++ {
		line := ""
		for j := 0; j < 1+random.Intn(8); j++ {
			line += words[random.Intn(len(words))] + " "
		}
		inputs = append(inputs, line)
	}
	for _, input := range inputs {
		naive := v.EncodeNaive([]byte(input))
		list := v.EncodeList([]byte(input))
		heap := v.EncodeHeap([]byte(input))
		if !equal(naive, list) {
			t.Fatalf("list encoder disagrees with naive on %q: %v vs %v", input, naive, list)
		}
		if !equal(naive, heap) {
			t.Fatalf("heap encoder disagrees with naive on %q: %v vs %v", input, naive, heap)
		}
	}
}

func TestRoundTrip(t *testing.T) {
	v := trainSample(t, 120)
	inputs := []string{sample, "", "café 東京 🌧", "of the"}
	for _, input := range inputs {
		for _, enc := range []struct {
			name string
			fn   func([]byte) []int
		}{{"naive", v.EncodeNaive}, {"list", v.EncodeList}, {"heap", v.EncodeHeap}} {
			ids := enc.fn([]byte(input))
			back, err := v.Decode(ids)
			if err != nil {
				t.Fatalf("%s: %v", enc.name, err)
			}
			if string(back) != input {
				t.Fatalf("%s round trip changed %q into %q", enc.name, input, back)
			}
		}
	}
}

func TestEncodeEmptyIsEmpty(t *testing.T) {
	v := trainSample(t, 20)
	if ids := v.EncodeNaive(nil); len(ids) != 0 {
		t.Fatalf("naive returned %v for empty input", ids)
	}
	if ids := v.EncodeList(nil); len(ids) != 0 {
		t.Fatalf("list returned %v for empty input", ids)
	}
	if ids := v.EncodeHeap(nil); len(ids) != 0 {
		t.Fatalf("heap returned %v for empty input", ids)
	}
}

func TestUnmergeableTextStaysBytes(t *testing.T) {
	v := NewVocab()
	ids := v.EncodeHeap([]byte("abc"))
	want := []int{97, 98, 99}
	if !equal(ids, want) {
		t.Fatalf("got %v, want %v", ids, want)
	}
}

func TestVocabSurvivesDisk(t *testing.T) {
	v := trainSample(t, 60)
	path := filepath.Join(t.TempDir(), "merges.txt")
	if err := v.Save(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Len() != v.Len() {
		t.Fatalf("vocabulary size changed: %d vs %d", loaded.Len(), v.Len())
	}
	for i := range v.Merges {
		if loaded.Merges[i] != v.Merges[i] {
			t.Fatalf("merge %d changed on disk", i)
		}
	}
	probe := []byte("a good fortune")
	if !equal(loaded.EncodeHeap(probe), v.EncodeHeap(probe)) {
		t.Fatal("loaded vocabulary encodes differently")
	}
}

func TestLoadRejectsBrokenTable(t *testing.T) {
	cases := map[string]string{
		"bad header":   "nope v1\nmerges 0\n",
		"bad field":    "bpe v1\nmerges 1\n0 97\n",
		"out of range": "bpe v1\nmerges 1\n0 97 999\n",
		"wrong count":  "bpe v1\nmerges 2\n0 97 98\n",
		"bad rank":     "bpe v1\nmerges 1\n3 97 98\n",
	}
	for name, body := range cases {
		path := filepath.Join(t.TempDir(), "bad.txt")
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(path); err == nil {
			t.Fatalf("%s: expected an error", name)
		}
	}
}

func TestDecodeRejectsUnknownID(t *testing.T) {
	v := NewVocab()
	if _, err := v.Decode([]int{300}); err == nil {
		t.Fatal("expected an error for an id outside the vocabulary")
	}
}

func equal(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Regression: a merge removes a node, and an older heap entry for that node
// still pointed at a live neighbour, so the encoder merged a token that was no
// longer in the list and then walked a corrupted list. The naive encoder caught
// it; this pins the exact input that failed.
func TestHeapSkipsEntriesForRemovedNodes(t *testing.T) {
	corpus := []byte("abab aaab bbaa abba baab aabb abab ab ba abab")
	v := Train(corpus, 40)
	inputs := []string{"abaaab", "abaaaba", "baaab", "aabaaab", "ababaaab"}
	for _, input := range inputs {
		naive := v.EncodeNaive([]byte(input))
		heap := v.EncodeHeap([]byte(input))
		list := v.EncodeList([]byte(input))
		if !equal(naive, heap) {
			t.Fatalf("heap disagrees with naive on %q: %v vs %v", input, heap, naive)
		}
		if !equal(naive, list) {
			t.Fatalf("list disagrees with naive on %q: %v vs %v", input, list, naive)
		}
	}
}

func TestTokenizerMatchesCorpusAndKeepsReturnedIDs(t *testing.T) {
	v, err := Load("../data/merges.txt")
	if err != nil {
		t.Fatal(err)
	}
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		t.Fatal(err)
	}
	tok := NewTokenizer(v)
	first := []byte("It is a truth universally acknowledged")
	keep := tok.Encode(first)
	want := v.EncodeHeap(first)
	for n, line := range bytes.Split(text, []byte{'\n'}) {
		if got := tok.Encode(line); !equal(got, v.EncodeHeap(line)) {
			t.Fatalf("token IDs differ on line %d", n+1)
		}
	}
	if !equal(keep, want) {
		t.Fatal("a later request overwrote a returned token slice")
	}
	if tok.Encode(nil) != nil {
		t.Fatal("expected nil for an empty request")
	}
}
