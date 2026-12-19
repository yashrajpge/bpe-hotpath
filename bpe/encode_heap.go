package bpe

import "container/heap"

// item is a candidate merge at a list position, keyed by merge rank.
type item struct {
	rank int
	pos  int
}

type itemHeap []item

func (h itemHeap) Len() int { return len(h) }
func (h itemHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].pos < h[j].pos
}
func (h itemHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *itemHeap) Push(x any)   { *h = append(*h, x.(item)) }
func (h *itemHeap) Pop() any     { old := *h; n := len(old); it := old[n-1]; *h = old[:n-1]; return it }

// EncodeHeap applies merges with a linked list plus a min-heap of candidate
// pairs, which is the shape a tokenizer in a serving path wants.
//
// The heap holds (rank, position) entries. A merge removes a node from the
// list, so an entry can name a position that no longer exists, and a merge next
// door can change the pair at a position that does. A popped entry is therefore
// acted on only if its position is still live and still carries the same rank;
// everything else is dropped as stale. Each merge pushes at most two new
// candidates, so the work is O(n log n) rather than a rescan per merge.
func (v *Vocab) EncodeHeap(text []byte) []int {
	n := len(text)
	if n == 0 {
		return nil
	}
	ids := byteIDs(text)
	prev := make([]int, n)
	next := make([]int, n)
	dead := make([]bool, n)
	h := make(itemHeap, 0, n)
	return v.mergeHeap(ids, prev, next, dead, &h)
}

// Tokenizer reuses scratch space between requests to the same vocabulary.
// A Tokenizer is for one goroutine at a time; returned token IDs are caller-owned.
type Tokenizer struct {
	vocab           *Vocab
	ids, prev, next []int
	dead            []bool
	h               itemHeap
}

// NewTokenizer creates a sequential encoder for v.
func NewTokenizer(v *Vocab) *Tokenizer { return &Tokenizer{vocab: v} }

// Encode applies the same merges as EncodeHeap, retaining scratch space for the
// largest input seen so far. Empty input returns nil.
func (t *Tokenizer) Encode(text []byte) []int {
	n := len(text)
	if n == 0 {
		return nil
	}
	if cap(t.ids) < n {
		t.ids, t.prev, t.next = make([]int, n), make([]int, n), make([]int, n)
		t.dead = make([]bool, n)
		if cap(t.h) < n {
			t.h = make(itemHeap, 0, n)
		}
	}
	ids, dead := t.ids[:n], t.dead[:n]
	for i, b := range text {
		ids[i] = int(b)
	}
	clear(dead)
	t.h = t.h[:0]
	return t.vocab.mergeHeap(ids, t.prev[:n], t.next[:n], dead, &t.h)
}

func (v *Vocab) mergeHeap(ids, prev, next []int, dead []bool, h *itemHeap) []int {
	n := len(ids)
	for i := 0; i < n; i++ {
		prev[i] = i - 1
		next[i] = i + 1
	}
	next[n-1] = -1
	head := 0

	for i := 0; i+1 < n; i++ {
		if r, ok := v.rank[Pair{Left: ids[i], Right: ids[i+1]}]; ok {
			*h = append(*h, item{rank: r, pos: i})
		}
	}
	heap.Init(h)

	push := func(pos int) {
		if pos < 0 || next[pos] < 0 {
			return
		}
		if r, ok := v.rank[Pair{Left: ids[pos], Right: ids[next[pos]]}]; ok {
			heap.Push(h, item{rank: r, pos: pos})
		}
	}

	for h.Len() > 0 {
		it := heap.Pop(h).(item)
		if it.pos < 0 || dead[it.pos] || next[it.pos] < 0 {
			continue
		}
		if r, ok := v.rank[Pair{Left: ids[it.pos], Right: ids[next[it.pos]]}]; !ok || r != it.rank {
			continue
		}
		j := next[it.pos]
		ids[it.pos] = 256 + it.rank
		dead[j] = true
		k := next[j]
		next[it.pos] = k
		if k >= 0 {
			prev[k] = it.pos
		}
		push(prev[it.pos])
		push(it.pos)
	}

	out := make([]int, 0, n)
	for i := head; i >= 0; i = next[i] {
		out = append(out, ids[i])
	}
	return out
}
