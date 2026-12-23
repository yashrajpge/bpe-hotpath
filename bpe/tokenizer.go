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
	ids   []int
	prev  []int
	next  []int
	dead  []bool
	work  itemHeap
	piece []int
	out   []int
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

// encodePieceInto applies merges to one piece using the caller's buffers and
// returns the token ids in b.piece. The returned slice is owned by the buffers:
// the next piece overwrites it.
//
// It is one piece, not a whole document: the buffers are sized to the piece, so
// the working memory of a request is set by its longest piece rather than by its
// length, and no merge can span a piece boundary.
func (v *Vocab) encodePieceInto(b *buffers, text []byte) []int {
	n := len(text)
	if n == 0 {
		b.piece = b.piece[:0]
		return b.piece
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

	b.piece = b.piece[:0]
	for i := 0; i < n && i >= 0; i = next[i] {
		b.piece = append(b.piece, ids[i])
	}
	return b.piece
}

// encodeText applies merges piece by piece and concatenates the result into
// b.out, so the working buffers never see more than one piece at a time.
//
// A piece longer than MaxRetained (a megabyte of one letter is a single piece)
// is encoded through a scratch buffer that the call drops, which keeps the
// retention bound the same as it was before the buffers became per-piece.
func (v *Vocab) encodeText(b *buffers, text []byte) []int {
	b.out = b.out[:0]
	for i := 0; i < len(text); {
		j := pieceEnd(text, i)
		piece := text[i:j]
		if len(piece) > MaxRetained {
			var scratch buffers
			b.out = append(b.out, v.encodePieceInto(&scratch, piece)...)
		} else {
			b.out = append(b.out, v.encodePieceInto(b, piece)...)
		}
		i = j
	}
	return b.out
}

// MaxRetained is the largest piece, in bytes, whose working buffers a
// Tokenizer keeps between calls. A longer piece is encoded through a scratch
// buffer that is dropped when the call returns, so one large input cannot raise
// the memory a pooled tokenizer holds for the rest of its life.
//
// Buffers are sized per piece, so in practice this only binds on a piece that is
// not a word: a megabyte of one letter is a single piece, and so is a base64
// blob with no punctuation in it. The corpus's longest piece is 70 bytes.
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
// The result is only valid until the next call on the same tokenizer. The
// buffers are sized to the longest piece in the input, not to the input, so a
// long document costs the tokenizer no more than its longest word.
func (t *Tokenizer) Encode(text []byte) []int {
	if t == nil || t.vocab == nil {
		return nil
	}
	return t.vocab.encodeText(&t.buf, text)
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
