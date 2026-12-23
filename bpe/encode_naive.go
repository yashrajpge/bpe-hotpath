package bpe

// EncodeNaive applies merges by rescanning a plain slice of ids.
//
// Every round finds the lowest-ranked pair anywhere in the slice, merges all of
// its non-overlapping occurrences, and starts again, within one piece: the
// splitter's pieces are the units training counted, so no merge crosses one. It is the definition of
// the algorithm and the reference the other two encoders are checked against,
// not a thing to run on long inputs: each round is a full scan and there can be
// one round per merge.
func (v *Vocab) EncodeNaive(text []byte) []int {
	return encodePieces(text, v.encodeNaivePiece)
}

func (v *Vocab) encodeNaivePiece(text []byte) []int {
	ids := byteIDs(text)
	for len(ids) > 1 {
		bestRank := -1
		var bestPair Pair
		for i := 0; i+1 < len(ids); i++ {
			if r, ok := v.rank[Pair{Left: ids[i], Right: ids[i+1]}]; ok {
				if bestRank < 0 || r < bestRank {
					bestRank, bestPair = r, Pair{Left: ids[i], Right: ids[i+1]}
				}
			}
		}
		if bestRank < 0 {
			break
		}
		merged := make([]int, 0, len(ids))
		for i := 0; i < len(ids); {
			if i+1 < len(ids) && ids[i] == bestPair.Left && ids[i+1] == bestPair.Right {
				merged = append(merged, 256+bestRank)
				i += 2
				continue
			}
			merged = append(merged, ids[i])
			i++
		}
		ids = merged
	}
	return ids
}
