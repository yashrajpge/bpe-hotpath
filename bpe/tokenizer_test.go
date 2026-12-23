package bpe

import (
	"bytes"
	"math/rand"
	"os"
	"testing"
)

func trainedForTest(t *testing.T) *Vocab {
	t.Helper()
	corpus := append([]byte(sample), []byte(" of a good fortune, must be in want of a wife. the the the and and of of to to")...)
	v := Train(corpus, 80)
	if len(v.Merges) == 0 {
		t.Fatal("training produced no merges")
	}
	return v
}

func TestTokenizerMatchesStatelessEncoder(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	inputs := []string{sample, "of a good fortune", "zzzz", "", "a", "the the the", "café 東京 🌧"}
	random := rand.New(rand.NewSource(11))
	words := []string{"a", "the", "of", "fortune", "wife", "good", "want"}
	for i := 0; i < 100; i++ {
		line := ""
		for j := 0; j < 1+random.Intn(10); j++ {
			line += words[random.Intn(len(words))] + " "
		}
		inputs = append(inputs, line)
	}
	for _, input := range inputs {
		want := v.EncodeHeap([]byte(input))
		got := tok.Encode([]byte(input))
		if !equal(want, got) {
			t.Fatalf("reusable tokenizer disagrees on %q: %v vs %v", input, got, want)
		}
	}
}

func TestTokenizerReuseDoesNotLeakBetweenCalls(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	long := make([]byte, 0, 512)
	for i := 0; i < 64; i++ {
		long = append(long, []byte("the good fortune ")...)
	}
	// A long call first, then a short one: the short result must not carry any
	// state from the long one, which is what the dead flags and list links would
	// leak if reset were wrong.
	longWant := v.EncodeHeap(long)
	if got := tok.Encode(long); !equal(got, longWant) {
		t.Fatalf("long input differs from the stateless encoder")
	}
	short := []byte("the of")
	if got, want := tok.Encode(short), v.EncodeHeap(short); !equal(got, want) {
		t.Fatalf("short input after a long one differs: %v vs %v", got, want)
	}
	if got, want := tok.Encode(short), v.EncodeHeap(short); !equal(got, want) {
		t.Fatalf("repeated short input differs: %v vs %v", got, want)
	}
}

func TestTokenizerGrowsAndShrinks(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	small := []byte("the of")
	large := make([]byte, 4096)
	for i := range large {
		large[i] = "the of a good fortune"[i%len("the of a good fortune")]
	}
	for _, input := range [][]byte{small, large, small, large, nil, small} {
		if got, want := tok.Encode(input), v.EncodeHeap(input); !equal(got, want) {
			t.Fatalf("buffer growth changed the result for %d bytes: %v vs %v", len(input), got, want)
		}
	}
}

func TestTokenizerHandlesNilVocab(t *testing.T) {
	var tok *Tokenizer
	if got := tok.Encode([]byte("anything")); got != nil {
		t.Fatalf("nil tokenizer returned %v", got)
	}
	empty := NewTokenizer(nil)
	if got := empty.Encode([]byte("anything")); got != nil {
		t.Fatalf("tokenizer without a vocabulary returned %v", got)
	}
	if empty.Vocab() != nil {
		t.Fatal("tokenizer without a vocabulary reported one")
	}
}

func TestTokenizerStopsAllocatingAfterWarmup(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	input := []byte(sample)
	tok.Encode(input) // warm the buffers
	allocs := testing.AllocsPerRun(100, func() {
		tok.Encode(input)
	})
	if allocs > 0 {
		t.Fatalf("reusable tokenizer still allocates %.2f times per call", allocs)
	}
	stateless := testing.AllocsPerRun(10, func() {
		v.EncodeHeap(input)
	})
	if stateless < 1 {
		t.Fatalf("expected the stateless encoder to allocate, measured %.2f", stateless)
	}
	t.Logf("allocations per call: reusable %.2f, stateless %.2f", allocs, stateless)
}

func TestCloneHasItsOwnBuffers(t *testing.T) {
	v := trainedForTest(t)
	first := NewTokenizer(v)
	second := first.Clone()
	if second == nil || second.Vocab() != v {
		t.Fatal("clone should share the vocabulary")
	}
	if first == second {
		t.Fatal("clone should not be the same tokenizer")
	}
	a := []byte("the good fortune of a wife")
	b := []byte("a completely different request with other words")
	wantA := v.EncodeHeap(a)
	wantB := v.EncodeHeap(b)
	if got := first.Encode(a); !equal(got, wantA) {
		t.Fatal("first tokenizer disagrees before interleaving")
	}
	if got := second.Encode(b); !equal(got, wantB) {
		t.Fatal("clone disagrees on its first call")
	}
	// Interleave: the two tokenizers must not share state.
	if got := first.Encode(a); !equal(got, wantA) {
		t.Fatal("first tokenizer was disturbed by the clone")
	}
	if got := second.Encode(b); !equal(got, wantB) {
		t.Fatal("clone was disturbed by the first tokenizer")
	}
	var nilTok *Tokenizer
	if nilTok.Clone() != nil {
		t.Fatal("cloning a nil tokenizer should give nil")
	}
}

func TestLargeInputDoesNotRaiseRetainedBuffers(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	small := []byte("of a good fortune, must be in want of a wife")

	tok.Encode(small)
	before := tok.Retained()
	if before == 0 {
		t.Fatal("a small input should leave the tokenizer holding its buffers")
	}

	big := make([]byte, MaxRetained*4)
	for i := range big {
		big[i] = sample[i%len(sample)]
	}
	want := v.EncodeHeap(big)
	got := tok.Encode(big)
	if !equal(want, got) {
		t.Fatalf("oversized input encoded wrongly: %d tokens, want %d", len(got), len(want))
	}

	longest := 0
	for i := 0; i < len(big); {
		j := pieceEnd(big, i)
		if j-i > longest {
			longest = j - i
		}
		i = j
	}
	if after := tok.Retained(); after > longest {
		t.Fatalf("retained capacity rose to %d after a %d-byte input whose longest piece is %d",
			after, len(big), longest)
	} else if after > MaxRetained {
		t.Fatalf("retained capacity %d is above the cap %d", after, MaxRetained)
	}

	// The result aliases the tokenizer's buffers, so keep a copy before reusing it.
	kept := append([]int(nil), got...)
	wantSmall := v.EncodeHeap(small)
	if out := tok.Encode(small); !equal(out, wantSmall) {
		t.Fatal("small input after an oversized one disagrees with the heap encoder")
	}
	if !equal(kept, want) {
		t.Fatal("the copy of the oversized result does not match the heap encoder")
	}
	if after := tok.Retained(); after > longest && after > before {
		t.Fatalf("retained capacity moved to %d after reuse, longest piece was %d", after, longest)
	}
}

func TestRetainedStaysUnderCapAcrossSizes(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	for _, n := range []int{0, 1, 7, 4096, MaxRetained, MaxRetained + 1, MaxRetained * 2} {
		text := make([]byte, n)
		for i := range text {
			text[i] = sample[i%len(sample)]
		}
		tok.Encode(text)
		if r := tok.Retained(); r > MaxRetained {
			t.Fatalf("after %d bytes the tokenizer retains %d elements, cap is %d", n, r, MaxRetained)
		}
	}
}

func TestMergesStayInsidePieces(t *testing.T) {
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		t.Skipf("no corpus: %v", err)
	}
	v, err := Load("../data/merges.txt")
	if err != nil {
		t.Skipf("no merge table: %v", err)
	}
	// Encoding the text as one blob and encoding each piece on its own have to
	// agree: a merge is a statement about one piece, so nothing may span two.
	whole := v.EncodeHeap(text)
	var perPiece []int
	for _, piece := range Split(text) {
		perPiece = append(perPiece, v.EncodeHeap(piece)...)
	}
	if !equal(whole, perPiece) {
		t.Fatalf("whole-text encoding differs from per-piece: %d vs %d tokens", len(whole), len(perPiece))
	}
	tok := NewTokenizer(v)
	if !equal(tok.Encode(text), perPiece) {
		t.Fatal("the reusable tokenizer disagrees with per-piece encoding")
	}
	// And the pieces decode back to the input.
	if decoded, err := v.Decode(whole); err != nil || !bytes.Equal(decoded, text) {
		t.Fatalf("round trip through the vocabulary failed: %v", err)
	}
}

func TestBuffersAreSizedToTheLongestPiece(t *testing.T) {
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	text := bytes.Repeat([]byte("the of a good fortune must be in want of a wife "), 5000)
	longest := 0
	for i := 0; i < len(text); {
		j := pieceEnd(text, i)
		if j-i > longest {
			longest = j - i
		}
		i = j
	}
	tok.Encode(text)
	if r := tok.Retained(); r > longest {
		t.Fatalf("tokenizer retains %d elements for a %d-byte input whose longest piece is %d",
			r, len(text), longest)
	}
}
