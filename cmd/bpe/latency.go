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
	"sync"
	"time"

	"github.com/yashrajpge/bpe-hotpath/bpe"
)

// runLatency measures per-request tokenizer latency at request-sized inputs.
//
// The corpus benchmark answers "how many bytes per second", which is the wrong
// question for a serving path: one request is a few hundred bytes and what
// matters is the distribution of per-call times, including the allocations the
// runtime charges to that call. This command draws request-sized slices from the
// corpus, checks that the encoders agree, and reports p50/p95/p99, throughput
// and allocation rate.
//
// --mix cycles through several request sizes so the numbers reflect a request
// distribution rather than one size, and --goroutines runs N workers with one
// tokenizer each, which is how a server would hold them.
func runLatency(args []string) error {
	fs := flag.NewFlagSet("latency", flag.ExitOnError)
	vocabPath := fs.String("vocab", "data/merges.txt", "merge table")
	corpusPath := fs.String("corpus", "data/corpus.txt", "corpus to draw requests from")
	sizeList := fs.String("sizes", "32,64,128,512", "request sizes in bytes, comma separated")
	mix := fs.String("mix", "", "request sizes to cycle through, comma separated; overrides --sizes")
	samples := fs.Int("samples", 2000, "requests per size, or requests in total with --mix")
	goroutines := fs.Int("goroutines", 1, "worker goroutines, one tokenizer each")
	seed := fs.Int64("seed", 1, "input sampling seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *goroutines < 1 {
		return fmt.Errorf("goroutines must be at least 1")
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
	if *mix != "" {
		sizes, err = parseSizes(*mix)
		if err != nil {
			return err
		}
	}

	type set struct {
		label  string
		inputs [][]byte
	}
	var sets []set
	if *mix != "" {
		sets = append(sets, set{"mix", drawPlan(corpus, buildPlan(sizes, *samples, true), *seed)})
	} else {
		for _, size := range sizes {
			sets = append(sets, set{strconv.Itoa(size), drawPlan(corpus, buildPlan([]int{size}, *samples, false), *seed)})
		}
	}

	// Every encoder has to agree on every request before any of them is timed.
	checker := bpe.NewTokenizer(vocab)
	total, largest := 0, 0
	for _, s := range sets {
		for i, input := range s.inputs {
			total += len(input)
			if len(input) > largest {
				largest = len(input)
			}
			want := vocab.EncodeHeap(input)
			if !sameIDs(want, checker.Encode(input)) {
				return fmt.Errorf("encoders disagree on request %d of set %s", i, s.label)
			}
		}
	}

	workers := []int{1}
	if *goroutines > 1 {
		workers = append(workers, *goroutines)
	}
	fmt.Printf("latency over %d bytes of requests (%d per size class), workers %v, inputs from %s with seed %d\n\n",
		total, *samples, workers, *corpusPath, *seed)
	fmt.Printf("largest request %d bytes; a reusable tokenizer holds %d of at most %d elements (%d bytes) after it\n\n",
		largest, checker.Retained(), bpe.MaxRetained, bpe.MaxRetained)
	fmt.Printf("%-6s %-10s %5s %8s %8s %8s %10s %10s %9s\n",
		"req", "encoder", "work", "p50 us", "p95 us", "p99 us", "req/s", "allocs/req", "bytes/req")

	for _, impl := range []struct {
		name   string
		encode func(tok *bpe.Tokenizer, input []byte) []int
	}{
		{"stateless", func(_ *bpe.Tokenizer, input []byte) []int { return vocab.EncodeHeap(input) }},
		{"reusable", func(tok *bpe.Tokenizer, input []byte) []int { return tok.Encode(input) }},
	} {
		for _, s := range sets {
			for _, n := range workers {
				r := measure(impl.encode, vocab, s.inputs, n)
				fmt.Printf("%-6s %-10s %5d %8.2f %8.2f %8.2f %10.0f %10.2f %9.0f\n",
					s.label, impl.name, n,
					float64(r.p50.Nanoseconds())/1000, float64(r.p95.Nanoseconds())/1000,
					float64(r.p99.Nanoseconds())/1000, r.perSecond, r.allocsPerRequest, r.bytesPerRequest)
			}
		}
	}
	return nil
}

type row struct {
	p50, p95, p99    time.Duration
	perSecond        float64
	allocsPerRequest float64
	bytesPerRequest  float64
}

// measure runs the encoder over the inputs with n workers, each holding its own
// tokenizer, and summarises the per-call times.
func measure(encode func(tok *bpe.Tokenizer, input []byte) []int, vocab *bpe.Vocab,
	inputs [][]byte, workers int) row {
	durations := make([]time.Duration, len(inputs))
	var mem runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&mem)
	beforeAlloc, beforeMallocs := mem.TotalAlloc, mem.Mallocs

	start := time.Now()
	var wg sync.WaitGroup
	per := len(inputs) / workers
	for w := 0; w < workers; w++ {
		lo, hi := w*per, (w+1)*per
		if w == workers-1 {
			hi = len(inputs)
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			tok := bpe.NewTokenizer(vocab)
			for i := lo; i < hi; i++ {
				t0 := time.Now()
				encode(tok, inputs[i])
				durations[i] = time.Since(t0)
			}
		}(lo, hi)
	}
	wg.Wait()
	elapsed := time.Since(start)

	runtime.ReadMemStats(&mem)
	calls := float64(len(inputs))
	sorted := append([]time.Duration(nil), durations...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	return row{
		p50:              sorted[len(sorted)*50/100],
		p95:              sorted[len(sorted)*95/100],
		p99:              sorted[len(sorted)*99/100],
		perSecond:        calls / elapsed.Seconds(),
		allocsPerRequest: float64(mem.Mallocs-beforeMallocs) / calls,
		bytesPerRequest:  float64(mem.TotalAlloc-beforeAlloc) / calls,
	}
}

// buildPlan repeats each size `samples` times, or cycles through the sizes when
// the caller asked for a mix.
func buildPlan(sizes []int, samples int, mixed bool) []int {
	plan := make([]int, 0, len(sizes)*samples)
	if mixed {
		for i := 0; i < samples; i++ {
			plan = append(plan, sizes[i%len(sizes)])
		}
		return plan
	}
	for _, size := range sizes {
		for i := 0; i < samples; i++ {
			plan = append(plan, size)
		}
	}
	return plan
}

// drawPlan cuts one request per entry in the plan, at a random offset in the
// corpus, so every request has the length the plan asked for.
func drawPlan(corpus []byte, plan []int, seed int64) [][]byte {
	random := rand.New(rand.NewSource(seed))
	inputs := make([][]byte, len(plan))
	for i, size := range plan {
		if size > len(corpus) {
			size = len(corpus)
		}
		offset := random.Intn(len(corpus) - size + 1)
		inputs[i] = corpus[offset : offset+size]
	}
	return inputs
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
