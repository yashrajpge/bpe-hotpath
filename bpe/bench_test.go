package bpe

import (
	"os"
	"strings"
	"testing"
)

func corpusLines(b *testing.B) [][]byte {
	b.Helper()
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		b.Skipf("no corpus: %v", err)
	}
	lines := make([][]byte, 0, 4096)
	for _, line := range strings.Split(string(text), "\n") {
		if line != "" {
			lines = append(lines, []byte(line))
		}
	}
	return lines
}

func benchmarkEncoder(b *testing.B, encode func(*Vocab, []byte) []int) {
	text, err := os.ReadFile("../data/corpus.txt")
	if err != nil {
		b.Skipf("no corpus: %v", err)
	}
	vocab := Train(text, 400)
	lines := corpusLines(b)
	b.SetBytes(int64(len(text)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for _, line := range lines {
			encode(vocab, line)
		}
	}
}

func BenchmarkEncodeNaive(b *testing.B) {
	benchmarkEncoder(b, func(v *Vocab, line []byte) []int { return v.EncodeNaive(line) })
}

func BenchmarkEncodeList(b *testing.B) {
	benchmarkEncoder(b, func(v *Vocab, line []byte) []int { return v.EncodeList(line) })
}

func BenchmarkEncodeHeap(b *testing.B) {
	benchmarkEncoder(b, func(v *Vocab, line []byte) []int { return v.EncodeHeap(line) })
}
