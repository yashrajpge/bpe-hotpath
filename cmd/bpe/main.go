// Command bpe trains a byte-level BPE table and runs the three encoders
// against a corpus so their speed can be compared on the same input.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/yashrajpge/bpe-hotpath/bpe"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: bpe train|encode|decode|bench|latency|verify [flags]")
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "train":
		err = runTrain(os.Args[2:])
	case "encode":
		err = runEncode(os.Args[2:])
	case "decode":
		err = runDecode(os.Args[2:])
	case "bench":
		err = runBench(os.Args[2:])
	case "verify":
		err = runVerify(os.Args[2:])
	case "latency":
		err = runLatency(os.Args[2:])
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n", os.Args[1])
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func runTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	corpus := fs.String("corpus", "data/corpus.txt", "training corpus")
	merges := fs.Int("merges", 400, "number of merges to learn")
	out := fs.String("out", "data/merges.txt", "where to write the merge table")
	if err := fs.Parse(args); err != nil {
		return err
	}
	text, err := os.ReadFile(*corpus)
	if err != nil {
		return err
	}
	start := time.Now()
	vocab := bpe.Train(text, *merges)
	if err := vocab.Save(*out); err != nil {
		return err
	}
	fmt.Printf("learned %d merges from %d bytes of %s in %s, vocabulary %d\n",
		len(vocab.Merges), len(text), *corpus, time.Since(start).Round(time.Millisecond), vocab.Len())
	fmt.Printf("wrote %s\n", *out)
	return nil
}

func runEncode(args []string) error {
	fs := flag.NewFlagSet("encode", flag.ExitOnError)
	vocabPath := fs.String("vocab", "data/merges.txt", "merge table")
	encoder := fs.String("encoder", "heap", "naive, list or heap")
	if err := fs.Parse(args); err != nil {
		return err
	}
	vocab, err := bpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	text := strings.Join(fs.Args(), " ")
	if text == "" {
		data, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		text = string(data)
	}
	ids, err := encodeWith(vocab, *encoder, []byte(text))
	if err != nil {
		return err
	}
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.Itoa(id)
	}
	fmt.Println(strings.Join(parts, " "))
	fmt.Fprintf(os.Stderr, "%d bytes -> %d tokens with the %s encoder\n", len(text), len(ids), *encoder)
	return nil
}

func runDecode(args []string) error {
	fs := flag.NewFlagSet("decode", flag.ExitOnError)
	vocabPath := fs.String("vocab", "data/merges.txt", "merge table")
	if err := fs.Parse(args); err != nil {
		return err
	}
	vocab, err := bpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	fields := fs.Args()
	if len(fields) == 0 {
		data, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		fields = strings.Fields(string(data))
	}
	ids := make([]int, 0, len(fields))
	for _, field := range fields {
		id, err := strconv.Atoi(field)
		if err != nil {
			return fmt.Errorf("not a token id: %q", field)
		}
		ids = append(ids, id)
	}
	out, err := vocab.Decode(ids)
	if err != nil {
		return err
	}
	os.Stdout.Write(out)
	return nil
}

func runBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	vocabPath := fs.String("vocab", "data/merges.txt", "merge table")
	corpus := fs.String("corpus", "data/corpus.txt", "corpus to encode")
	repeat := fs.Int("repeat", 3, "passes over the corpus")
	if err := fs.Parse(args); err != nil {
		return err
	}
	vocab, err := bpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	text, err := os.ReadFile(*corpus)
	if err != nil {
		return err
	}
	lines := splitLines(string(text))
	totalBytes := 0
	for _, line := range lines {
		totalBytes += len(line)
	}
	names := []string{"naive", "list", "heap"}
	fmt.Printf("corpus %s: %d lines, %d bytes, %d merges in %s, %d passes\n\n",
		*corpus, len(lines), totalBytes, len(vocab.Merges), *vocabPath, *repeat)
	fmt.Printf("%-6s %10s %8s %10s %10s %10s %9s\n", "enc", "tokens", "vs ref", "wall ms", "MB/s", "Mtok/s", "alloc MB")
	var references [][]int
	for _, name := range names {
		var tokens int
		var allocBytes uint64
		var mem runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&mem)
		before := mem.TotalAlloc
		start := time.Now()
		for pass := 0; pass < *repeat; pass++ {
			tokens = 0
			for i, line := range lines {
				ids, err := encodeWith(vocab, name, line)
				if err != nil {
					return err
				}
				tokens += len(ids)
				if pass == 0 {
					if references == nil {
						references = make([][]int, len(lines))
					}
					if name == "naive" {
						references[i] = ids
					} else if !equalIDs(references[i], ids) {
						return fmt.Errorf("%s disagrees with naive on line %d", name, i+1)
					}
				}
			}
		}
		elapsed := time.Since(start)
		runtime.ReadMemStats(&mem)
		allocBytes = mem.TotalAlloc - before
		perRun := elapsed / time.Duration(*repeat)
		secs := perRun.Seconds()
		same := "reference"
		if name != "naive" {
			same = "same"
		}
		fmt.Printf("%-6s %10d %8s %10.2f %10.1f %10.3f %9.1f\n",
			name, tokens, same, float64(perRun.Microseconds())/1000.0,
			float64(totalBytes)/secs/1e6, float64(tokens)/secs/1e6,
			float64(allocBytes)/float64(*repeat)/1e6)
	}
	return nil
}

func runVerify(args []string) error {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	vocabPath := fs.String("vocab", "data/merges.txt", "merge table")
	corpus := fs.String("corpus", "data/corpus.txt", "corpus to check")
	if err := fs.Parse(args); err != nil {
		return err
	}
	vocab, err := bpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	text, err := os.ReadFile(*corpus)
	if err != nil {
		return err
	}
	lines := splitLines(string(text))
	checked := 0
	for _, line := range lines {
		ids := vocab.EncodeHeap(line)
		back, err := vocab.Decode(ids)
		if err != nil {
			return err
		}
		if string(back) != string(line) {
			return fmt.Errorf("round trip changed %q into %q", first(string(line), 40), first(string(back), 40))
		}
		naive := vocab.EncodeNaive(line)
		if !equalIDs(naive, ids) {
			return fmt.Errorf("naive and heap disagree on %q", first(string(line), 40))
		}
		checked++
	}
	fmt.Printf("round trip and encoder agreement hold on %d lines\n", checked)
	return nil
}

func encodeWith(vocab *bpe.Vocab, name string, text []byte) ([]int, error) {
	switch name {
	case "naive":
		return vocab.EncodeNaive(text), nil
	case "list":
		return vocab.EncodeList(text), nil
	case "heap":
		return vocab.EncodeHeap(text), nil
	default:
		return nil, fmt.Errorf("unknown encoder %q", name)
	}
}

func splitLines(text string) [][]byte {
	reader := bufio.NewScanner(strings.NewReader(text))
	reader.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lines := make([][]byte, 0, 8192)
	for reader.Scan() {
		line := reader.Bytes()
		if len(line) == 0 {
			continue
		}
		kept := make([]byte, len(line))
		copy(kept, line)
		lines = append(lines, kept)
	}
	return lines
}

func equalIDs(a, b []int) bool {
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

func first(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}
