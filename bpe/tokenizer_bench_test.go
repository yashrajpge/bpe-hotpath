package bpe

import (
	"os"
	"strings"
	"testing"
)

func requestInputs(b *testing.B, size int) [][]byte {
	b.Helper()
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		b.Skipf("no corpus: %v", err)
	}
	inputs := make([][]byte, 0, 512)
	for offset := 0; offset+size <= len(text) && len(inputs) < 512; offset += size * 3 {
		inputs = append(inputs, text[offset:offset+size])
	}
	if len(inputs) == 0 {
		b.Skip("corpus too small for this request size")
	}
	return inputs
}

func benchTokenizer(b *testing.B, size int, reuse bool) {
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		b.Skipf("no corpus: %v", err)
	}
	vocab := Train(text, 400)
	inputs := requestInputs(b, size)
	tok := NewTokenizer(vocab)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		input := inputs[i%len(inputs)]
		if reuse {
			tok.Encode(input)
		} else {
			vocab.EncodeHeap(input)
		}
	}
}

func BenchmarkStateless128(b *testing.B) { benchTokenizer(b, 128, false) }
func BenchmarkReusable128(b *testing.B)  { benchTokenizer(b, 128, true) }
func BenchmarkStateless512(b *testing.B) { benchTokenizer(b, 512, false) }
func BenchmarkReusable512(b *testing.B)  { benchTokenizer(b, 512, true) }

func TestTokenizerExampleUsage(t *testing.T) {
	// The contract users have to know: the ids alias the tokenizer's buffers.
	v := trainedForTest(t)
	tok := NewTokenizer(v)
	first := tok.Encode([]byte("the good fortune"))
	kept := append([]int(nil), first...)
	tok.Encode([]byte("of a wife"))
	if !equal(kept, v.EncodeHeap([]byte("the good fortune"))) {
		t.Fatal("a copied result should survive the next call")
	}
	if len(strings.TrimSpace(string(v.tokens[kept[0]]))) == 0 && kept[0] >= 256 {
		t.Fatal("token bytes should be non-empty")
	}
}
