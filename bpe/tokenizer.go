package bpe

// item is a candidate merge at a list position, keyed by merge rank.
type item struct {
	rank int
	pos  int
}

// itemHeap is a min-heap of candidate merges, ordered by rank and then by
// position so ties resolve left to right.
//
// It is a plain slice with its own sift functions rather than container/heap,
// because container/heap takes and returns any: every Push boxes the item and
// allocates. Measured on this corpus that was 221 allocations per call, which is
// the whole thing this tokenizer is trying to avoid.
type itemHeap []item

func (h itemHeap) len() int { return len(h) }

func (h itemHeap) less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].pos < h[j].pos
}

func (h itemHeap) swap(i, j int) { h[i], h[j] = h[j], h[i] }

func (h *itemHeap) push(it item) {
	*h = append(*h, it)
	heap := *h
	i := len(heap) - 1
	for i > 0 {
		parent := (i - 1) / 2
		if !heap.less(i, parent) {
			break
		}
		heap.swap(i, parent)
		i = parent
	}
}

func (h *itemHeap) siftDown(start int) {
	heap := *h
	i := start
	for {
		left, right := 2*i+1, 2*i+2
		smallest := i
		if left < len(heap) && heap.less(left, smallest) {
			smallest = left
		}
		if right < len(heap) && heap.less(right, smallest) {
			smallest = right
		}
		if smallest == i {
			return
		}
		heap.swap(i, smallest)
		i = smallest
	}
}

func (h *itemHeap) pop() item {
	heap := *h
	top := heap[0]
	last := len(heap) - 1
	heap[0] = heap[last]
	heap = heap[:last]
	*h = heap
	h.siftDown(0)
	return top
}

// buffers is the working memory one encoding pass needs: the symbol list, the
// linked-list links, the dead-node flags, the candidate heap and the output.
//
// Kept in a struct so a caller can hold it across requests instead of
// allocating five slices per call. The buffers only grow, and a pass resets the
// dead flags rather than reallocating them.
type buffers struct {
	ids  []int
	prev []int
	next []int
	dead []bool
	work itemHeap
	out  []int
}

// reset sizes the buffers for an input of n bytes, keeping the capacity.
func (b *buffers) reset(n int) {
	if cap(b.ids) < n {
		b.ids = make([]int, n)
		b.prev = make([]int, n)
		b.next = make([]int, n)
		b.dead = make([]bool, n)
		return
	}
	b.ids = b.ids[:n]
	b.prev = b.prev[:n]
	b.next = b.next[:n]
	b.dead = b.dead[:n]
	for i := range b.dead {
		b.dead[i] = false
	}
}

// encodeInto applies merges to text using the caller's buffers and returns the
// token ids in b.out. The returned slice is owned by the buffers: the next call
// overwrites it.
func (v *Vocab) encodeInto(b *buffers, text []byte) []int {
	n := len(text)
	if n == 0 {
		b.out = b.out[:0]
		return b.out
	}
	b.reset(n)
	ids := b.ids
	for i := 0; i < n; i++ {
		ids[i] = int(text[i])
	}
	prev, next, dead := b.prev, b.next, b.dead
	for i := 0; i < n; i++ {
		prev[i] = i - 1
		next[i] = i + 1
	}
	next[n-1] = -1

	h := b.work[:0]
	for i := 0; i+1 < n; i++ {
		if r, ok := v.rank[Pair{Left: ids[i], Right: ids[i+1]}]; ok {
			h = append(h, item{rank: r, pos: i})
		}
	}
	// The initial fill is already a valid heap only if it happens to be ordered,
	// so heapify it explicitly.
	for i := len(h)/2 - 1; i >= 0; i-- {
		h.siftDown(i)
	}

	push := func(pos int) {
		if pos < 0 || next[pos] < 0 {
			return
		}
		if r, ok := v.rank[Pair{Left: ids[pos], Right: ids[next[pos]]}]; ok {
			h.push(item{rank: r, pos: pos})
		}
	}

	for h.len() > 0 {
		it := h.pop()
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
	b.work = h

	b.out = b.out[:0]
	for i := 0; i < n && i >= 0; i = next[i] {
		b.out = append(b.out, ids[i])
	}
	return b.out
}

// MaxRetained is the largest input, in bytes, whose working buffers a
// Tokenizer keeps between calls. A longer input is encoded through a scratch
// buffer that is dropped when the call returns, so one large document cannot
// raise the memory a pooled tokenizer holds for the rest of its life.
//
// 64 KiB of input needs about 1.3 MB of scratch (an int and a bool per byte
// plus the heap), which is the size of a large document rather than of a
// pathological one. Raise it if the serving mix is long documents; lower it if a
// thousand tokenizers are alive at once.
const MaxRetained = 64 << 10

// Tokenizer applies merges using buffers it owns and reuses across calls.
//
// It is the serving-path shape: create one per goroutine, call Encode for every
// request, and hold no more than the tokenizer. The ids Encode returns alias
// those buffers, so copy them if they have to outlive the next call.
type Tokenizer struct {
	vocab *Vocab
	buf   buffers
}

// NewTokenizer returns a tokenizer for a vocabulary.
func NewTokenizer(v *Vocab) *Tokenizer {
	return &Tokenizer{vocab: v}
}

// Clone returns a second tokenizer on the same vocabulary with its own buffers,
// which is what a worker pool wants: one per goroutine, no sharing.
func (t *Tokenizer) Clone() *Tokenizer {
	if t == nil {
		return nil
	}
	return &Tokenizer{vocab: t.vocab}
}

// Vocab returns the vocabulary the tokenizer applies.
func (t *Tokenizer) Vocab() *Vocab {
	if t == nil {
		return nil
	}
	return t.vocab
}

// Encode returns the token ids for text, reusing the tokenizer's buffers.
//
// For an input of at most MaxRetained bytes the result is only valid until the
// next call on the same tokenizer. A longer input is encoded through a scratch
// buffer and the result owns its own array, so it stays valid, but it costs an
// allocation and the tokenizer keeps nothing afterwards.
func (t *Tokenizer) Encode(text []byte) []int {
	if t == nil || t.vocab == nil {
		return nil
	}
	if len(text) > MaxRetained {
		var scratch buffers
		return t.vocab.encodeInto(&scratch, text)
	}
	return t.vocab.encodeInto(&t.buf, text)
}

// Retained reports the capacity, in elements, of each working buffer the
// tokenizer is holding between calls. A server that pools tokenizers can print
// this to see what the pool costs; it is never more than MaxRetained.
func (t *Tokenizer) Retained() int {
	if t == nil {
		return 0
	}
	return cap(t.buf.ids)
}
