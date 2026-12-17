package bpe

import "strings"

// Train learns numMerges merges from a corpus.
//
// Words are whitespace-delimited, so the space byte never enters a merge and
// the learned table is a word-internal tokenizer. Ties are broken by the lowest
// pair id, which makes training reproducible: the same corpus and merge count
// always produce the same table, in the same order.
func Train(corpus []byte, numMerges int) *Vocab {
	v := NewVocab()
	counts := make(map[string]int, 4096)
	for _, word := range strings.Fields(string(corpus)) {
		counts[word]++
	}
	type wordFreq struct {
		ids  []int
		freq int
	}
	words := make([]wordFreq, 0, len(counts))
	for word, freq := range counts {
		words = append(words, wordFreq{ids: byteIDs([]byte(word)), freq: freq})
	}
	for m := 0; m < numMerges; m++ {
		pairCount := make(map[Pair]int, 8192)
		for _, w := range words {
			for i := 0; i+1 < len(w.ids); i++ {
				pairCount[Pair{Left: w.ids[i], Right: w.ids[i+1]}] += w.freq
			}
		}
		if len(pairCount) == 0 {
			break
		}
		var bestPair Pair
		bestCount := -1
		first := true
		for p, c := range pairCount {
			if first || c > bestCount || (c == bestCount && less(p, bestPair)) {
				bestPair, bestCount, first = p, c, false
			}
		}
		id := v.add(bestPair)
		for i := range words {
			ids := words[i].ids
			out := ids[:0]
			for j := 0; j < len(ids); {
				if j+1 < len(ids) && ids[j] == bestPair.Left && ids[j+1] == bestPair.Right {
					out = append(out, id)
					j += 2
					continue
				}
				out = append(out, ids[j])
				j++
			}
			words[i].ids = out
		}
	}
	return v
}

func less(a, b Pair) bool {
	if a.Left != b.Left {
		return a.Left < b.Left
	}
	return a.Right < b.Right
}
