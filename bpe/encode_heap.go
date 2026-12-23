package bpe

// EncodeHeap applies merges with a linked list plus a min-heap of candidate
// pairs, allocating everything it needs for the call.
//
// The merge loop lives in encodePieceInto, which the reusable Tokenizer shares,
// so this is the stateless form of the same code: same results, one set of
// allocations per call. Use Tokenizer instead when encoding many inputs.
func (v *Vocab) EncodeHeap(text []byte) []int {
	var b buffers
	return v.encodeText(&b, text)
}
