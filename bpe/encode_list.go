package bpe

// EncodeList applies merges over a doubly linked list of ids held in two
// int slices.
//
// Merging is O(1) once the pair is chosen: the right node is unlinked. What
// remains expensive is the choice, because this version rescans the whole list
// for the lowest-ranked pair every round. It exists to separate the cost of
// splicing from the cost of finding the pair, which is what EncodeHeap fixes.
func (v *Vocab) EncodeList(text []byte) []int {
	return encodePieces(text, v.encodeListPiece)
}

func (v *Vocab) encodeListPiece(text []byte) []int {
	n := len(text)
	if n == 0 {
		return nil
	}
	ids := byteIDs(text)
	next := make([]int, n)
	for i := 0; i < n-1; i++ {
		next[i] = i + 1
	}
	next[n-1] = -1
	head := 0
	for {
		bestRank := -1
		for i := head; i >= 0 && next[i] >= 0; i = next[i] {
			if r, ok := v.rank[Pair{Left: ids[i], Right: ids[next[i]]}]; ok {
				if bestRank < 0 || r < bestRank {
					bestRank = r
				}
			}
		}
		if bestRank < 0 {
			break
		}
		want := v.Merges[bestRank]
		for i := head; i >= 0 && next[i] >= 0; i = next[i] {
			j := next[i]
			if ids[i] == want.Left && ids[j] == want.Right {
				ids[i] = 256 + bestRank
				k := next[j]
				next[i] = k
			}
		}
	}
	out := make([]int, 0, n)
	for i := head; i >= 0; i = next[i] {
		out = append(out, ids[i])
	}
	return out
}
