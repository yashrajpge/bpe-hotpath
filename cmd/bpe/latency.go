package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/yashrajpge/bpe-hotpath/bpe"
)

// runLatency measures per-request tokenizer latency at request-sized inputs.
//
// The corpus benchmark answers "how many bytes per second", which is the wrong
// question for a serving path: one request is a few hundred bytes and what
// matters is the distribution of per-call times, including the allocations the
// runtime charges to that call. This command draws fixed-size slices from the
// corpus, checks that both implementations agree, and reports p50/p95/p99 for
// each along with the allocation rate.
func runLatency(args []string) error {
	fs := flag.NewFlagSet("latency", flag.ExitOnError)
	vocabPath := fs.String("vocab", "data/merges.txt", "merge table")
	corpusPath := fs.String("corpus", "data/corpus.txt", "corpus to draw requests from")
	sizeList := fs.String("sizes", "32,64,128,512", "request sizes in bytes, comma separated")
	samples := fs.Int("samples", 2000, "requests per size")
	seed := fs.Int64("seed", 1, "input sampling seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	vocab, err := bpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	corpus, err := os.ReadFile(*corpusPath)
	if err != nil {
		return err
	}
	sizes, err := parseSizes(*sizeList)
	if err != nil {
		return err
	}

	fmt.Printf("latency over %d requests per size, inputs drawn from %s with seed %d\n\n",
		*samples, *corpusPath, *seed)
	fmt.Printf("%5s %-10s %8s %8s %8s %9s %11s %11s %10s\n",
		"size", "encoder", "p50 us", "p95 us", "p99 us", "max us", "allocs/call", "bytes/call", "tokens/req")

	tokenizer := bpe.NewTokenizer(vocab)
	for _, size := range sizes {
		inputs := drawInputs(corpus, size, *samples, *seed)

		// Both paths must agree before either is timed.
		for i, input := range inputs {
			want := vocab.EncodeHeap(input)
			got := tokenizer.Encode(input)
			if !sameIDs(want, got) {
				return fmt.Errorf("encoders disagree at size %d, request %d", size, i)
			}
		}

		for _, impl := range []struct {
			name    string
			encode  func([]byte) []int
			tokeniz bool
		}{
			{"stateless", vocab.EncodeHeap, false},
			{"reusable", tokenizer.Encode, true},
		} {
			durations := make([]time.Duration, len(inputs))
			var tokens int
			var mem runtime.MemStats
			runtime.GC()
			runtime.ReadMemStats(&mem)
			beforeAlloc, beforeMallocs := mem.TotalAlloc, mem.Mallocs
			for i, input := range inputs {
				start := time.Now()
				ids := impl.encode(input)
				durations[i] = time.Since(start)
				tokens += len(ids)
			}
			runtime.ReadMemStats(&mem)
			calls := float64(len(inputs))
			bytesPerCall := float64(mem.TotalAlloc-beforeAlloc) / calls
			allocsPerCall := float64(mem.Mallocs-beforeMallocs) / calls
			sort.Slice(durations, func(i, j int) bool { return durations[i] < durations[j] })
			p50 := durations[len(durations)*50/100]
			p95 := durations[len(durations)*95/100]
			p99 := durations[len(durations)*99/100]
			max := durations[len(durations)-1]
			fmt.Printf("%5d %-10s %8.2f %8.2f %8.2f %9.2f %11.2f %11.0f %10.1f\n",
				size, impl.name,
				float64(p50.Nanoseconds())/1000, float64(p95.Nanoseconds())/1000,
				float64(p99.Nanoseconds())/1000, float64(max.Nanoseconds())/1000,
				allocsPerCall, bytesPerCall, float64(tokens)/calls)
		}
	}
	return nil
}

func parseSizes(list string) ([]int, error) {
	var sizes []int
	for _, field := range strings.Split(list, ",") {
		field = strings.TrimSpace(field)
		if field == "" {
			continue
		}
		size, err := strconv.Atoi(field)
		if err != nil {
			return nil, fmt.Errorf("not a size: %q", field)
		}
		if size < 1 {
			return nil, fmt.Errorf("size must be positive: %d", size)
		}
		sizes = append(sizes, size)
	}
	if len(sizes) == 0 {
		return nil, fmt.Errorf("no sizes given")
	}
	return sizes, nil
}

// drawInputs takes fixed-size slices from the corpus, so every request has the
// same length and the timings compare like with like.
func drawInputs(corpus []byte, size, count int, seed int64) [][]byte {
	random := rand.New(rand.NewSource(seed + int64(size)))
	if len(corpus) <= size {
		size = len(corpus)
	}
	inputs := make([][]byte, count)
	for i := range inputs {
		offset := random.Intn(len(corpus) - size + 1)
		inputs[i] = corpus[offset : offset+size]
	}
	return inputs
}

func sameIDs(a, b []int) bool {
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
