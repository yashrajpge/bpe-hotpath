package bpe

import (
	"bufio"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Pair is two adjacent token ids. A merge joins them into a single token.
type Pair struct {
	Left  int
	Right int
}

// Vocab is a byte-level byte-pair-encoding table.
//
// Ids 0-255 are the raw bytes. Every merge appends one token, so the token
// created by merge rank r has id 256+r. Encoding is then "apply merges in rank
// order", which is what the three encoders in this package implement.
type Vocab struct {
	Merges []Pair
	rank   map[Pair]int
	tokens [][]byte
}

// NewVocab returns a vocabulary holding only the 256 byte tokens.
func NewVocab() *Vocab {
	v := &Vocab{rank: make(map[Pair]int, 1024), tokens: make([][]byte, 256, 1024)}
	for i := 0; i < 256; i++ {
		v.tokens[i] = []byte{byte(i)}
	}
	return v
}

// Len is the vocabulary size: 256 byte tokens plus one per merge.
func (v *Vocab) Len() int { return len(v.tokens) }

// Rank reports the merge rank of a pair, and whether the pair is in the table.
func (v *Vocab) Rank(p Pair) (int, bool) {
	r, ok := v.rank[p]
	return r, ok
}

// add appends a merge and returns the id of the token it creates.
func (v *Vocab) add(p Pair) int {
	id := len(v.tokens)
	merged := make([]byte, 0, len(v.tokens[p.Left])+len(v.tokens[p.Right]))
	merged = append(merged, v.tokens[p.Left]...)
	merged = append(merged, v.tokens[p.Right]...)
	v.tokens = append(v.tokens, merged)
	v.rank[p] = len(v.Merges)
	v.Merges = append(v.Merges, p)
	return id
}

// Token returns the bytes a token id stands for.
func (v *Vocab) Token(id int) ([]byte, error) {
	if id < 0 || id >= len(v.tokens) {
		return nil, fmt.Errorf("token id %d outside vocabulary of %d", id, len(v.tokens))
	}
	return v.tokens[id], nil
}

// Decode turns token ids back into bytes.
func (v *Vocab) Decode(ids []int) ([]byte, error) {
	out := make([]byte, 0, len(ids)*3)
	for _, id := range ids {
		tok, err := v.Token(id)
		if err != nil {
			return nil, err
		}
		out = append(out, tok...)
	}
	return out, nil
}

func byteIDs(text []byte) []int {
	ids := make([]int, len(text))
	for i, b := range text {
		ids[i] = int(b)
	}
	return ids
}

// Save writes the merge table as text, one merge per line, in rank order.
func (v *Vocab) Save(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	fmt.Fprintf(w, "bpe v1\nmerges %d\n", len(v.Merges))
	for i, p := range v.Merges {
		fmt.Fprintf(w, "%d %d %d\n", i, p.Left, p.Right)
	}
	return w.Flush()
}

// Load reads a merge table written by Save. The merges are replayed in order,
// so the token bytes are rebuilt rather than stored twice.
func Load(path string) (*Vocab, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	v := NewVocab()
	line := 0
	expected := -1
	for scanner.Scan() {
		line++
		text := strings.TrimSpace(scanner.Text())
		if text == "" {
			continue
		}
		if line == 1 {
			if text != "bpe v1" {
				return nil, fmt.Errorf("unexpected header %q", text)
			}
			continue
		}
		if strings.HasPrefix(text, "merges ") {
			n, err := strconv.Atoi(strings.TrimPrefix(text, "merges "))
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", line, err)
			}
			expected = n
			continue
		}
		fields := strings.Fields(text)
		if len(fields) != 3 {
			return nil, fmt.Errorf("line %d: expected 3 fields, got %d", line, len(fields))
		}
		var nums [3]int
		for i, field := range fields {
			n, err := strconv.Atoi(field)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", line, err)
			}
			nums[i] = n
		}
		if nums[0] != len(v.Merges) {
			return nil, fmt.Errorf("line %d: rank %d out of order, expected %d", line, nums[0], len(v.Merges))
		}
		for _, id := range []int{nums[1], nums[2]} {
			if id < 0 || id >= v.Len() {
				return nil, fmt.Errorf("line %d: id %d not defined yet", line, id)
			}
		}
		v.add(Pair{Left: nums[1], Right: nums[2]})
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if expected >= 0 && expected != len(v.Merges) {
		return nil, fmt.Errorf("header says %d merges, file holds %d", expected, len(v.Merges))
	}
	return v, nil
}
