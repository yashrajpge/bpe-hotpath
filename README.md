# bpe-hotpath

A byte-level byte-pair-encoding tokenizer in Go, with three implementations of
the same algorithm and the numbers to choose between them.

Tokenization is the first thing every inference request touches, so its cost is
paid on every request. The textbook implementation of BPE is simple and slow:
find the lowest-ranked mergeable pair anywhere in the text, merge it, start
again. This repository implements that version as a reference, then two faster
ones, and checks that all three produce identical token ids on the whole corpus
before timing anything.

## The result

`go run ./cmd/bpe bench --vocab data/merges.txt --corpus data/corpus.txt --repeat 3`

Corpus: 397,275 bytes over 6,354 lines, 400 merges, 209,868 tokens per pass.

| encoder | wall ms/pass | MB/s | Mtok/s | alloc MB/pass |
| --- | --- | --- | --- | --- |
| naive (rescan a slice) | 240.6 | 1.7 | 0.872 | 71.6 |
| list (linked list, full rescan per merge) | 221.7 | 1.8 | 0.947 | 9.9 |
| heap (linked list plus a min-heap of pairs) | **56.9** | **7.0** | **3.686** | 25.7 |

Go's own harness agrees, `go test ./bpe -bench . -benchtime 200x`:

```
BenchmarkEncodeNaive       200   250937437 ns/op   1.62 MB/s
BenchmarkEncodeList        200   227395880 ns/op   1.78 MB/s
BenchmarkEncodeHeap        200    58063612 ns/op   6.98 MB/s
```

The heap version is 4.3x the naive one and 3.9x the linked-list one on this
corpus. The interesting part is where the speed comes from. Splicing a merge
into a linked list removes only 8% of the time, because the cost is in choosing
which pair to merge next, not in doing the merge. Replacing the rescan with a
heap is what buys the 3.9x; the allocation column is the price, since the heap
keeps one entry per candidate pair instead of reusing one array.

Measured on one shared cloud box (Xeon 8375C, Go 1.26.6, linux/amd64). Absolute
numbers move between machines; the ratio between the three encoders is the
claim worth carrying.

### One request at a time

The stateless heap encoder creates scratch arrays for every line. For a worker
that handles many requests, create one `bpe.NewTokenizer(vocab)` and call
`tok.Encode(text)` repeatedly. It keeps scratch space for its largest input.
Each returned slice belongs to the caller; later requests do not overwrite it.
Use a separate tokenizer for each concurrent worker.

Here is one run of the same `bench --repeat 3` command on Linux/amd64 (Ryzen 9
270, Go 1.26.8, one pinned CPU, `GOMAXPROCS=1`). Each non-empty corpus line
is one request. Throughput uses the whole corpus; latencies are in microseconds,
grouped by input bytes. The percentile pass is separate from the throughput
pass, with the tokenizer already warm.

| encoder | MB/s | allocated MB/pass | 1–32 B p50/p95/p99 | 33–64 B p50/p95/p99 | 65+ B p50/p95/p99 |
| --- | ---: | ---: | --- | --- | --- |
| stateless heap | 7.8 | 25.7 | 2.46 / 5.35 / 9.23 | 6.78 / 10.04 / 16.25 | 8.57 / 11.93 / 21.09 |
| reusable heap | 8.3 | 8.6 | 2.12 / 4.13 / 7.67 | 6.11 / 8.46 / 11.94 | 7.93 / 10.24 / 16.28 |

## Why a heap needs a correctness check

The heap holds `(rank, position)` entries. A merge removes a node from the list,
and an older entry can still name that dead position; a merge next door changes
the pair at a live position. A popped entry is therefore only acted on if its
position is still live and still carries the same rank.

The first version of `EncodeHeap` checked only the rank. On the input `abaaab`
that was enough to merge a node that was no longer in the list, which corrupted
the neighbour links and lost a merge: the heap returned three tokens where the
naive encoder returned two. The naive encoder is in the test suite for exactly
this reason, and `TestHeapSkipsEntriesForRemovedNodes` pins the input that
failed.

## Train it yourself

```
go run ./cmd/bpe train --corpus data/corpus.txt --merges 400 --out data/merges.txt
```

```
learned 400 merges from 405315 bytes of data/corpus.txt in 673ms, vocabulary 656
```

Training is deterministic: pairs are counted over whitespace-delimited words,
the most frequent pair wins, ties go to the lowest pair id, and the table is
written in rank order. A fresh run on the committed corpus reproduces the
committed `data/merges.txt` byte for byte, which CI checks.

## Encode and decode

```
go run ./cmd/bpe encode --vocab data/merges.txt "It is a truth universally acknowledged"
589 32 267 32 97 32 480 117 264 32 349 105 300 115 509 32 367 469 563 103 271
38 bytes -> 21 tokens with the heap encoder
```

```
go run ./cmd/bpe decode --vocab data/merges.txt 589 32 267 32 97 32 480 117 264 32 349 105 300 115 509 32 367 469 563 103 271
It is a truth universally acknowledged
```

```
go run ./cmd/bpe verify --vocab data/merges.txt --corpus data/corpus.txt
round trip and encoder agreement hold on 6354 lines
```

`verify` checks two invariants over the whole corpus: decoding the encoding
returns the original bytes exactly, and the heap encoder returns the same ids as
the naive one. Both hold on all 6,354 non-empty lines.

## Package

```go
vocab := bpe.Train(corpus, 400)        // learn merges
ids := vocab.EncodeHeap(text)          // hot path
back, err := vocab.Decode(ids)         // exact bytes back
vocab.Save("merges.txt")
vocab, err = bpe.Load("merges.txt")    // replay the table
```

- `EncodeNaive` is the reference: correct, simple, slow.
- `EncodeList` splices on a linked list but rescans to choose the pair.
- `EncodeHeap` keeps candidates in a min-heap keyed by merge rank.
- `Load` rejects a table with a bad header, a rank out of order, an id that is
  not defined yet, or a merge count that disagrees with the header.

## Corpus

`data/corpus.txt` is the first 400 KB of *Pride and Prejudice* (Project
Gutenberg ebook 1342, public domain), committed so every number here
reproduces offline. It is prose, so its word distribution is not a code
distribution; a table trained on source code would compress differently.

## Limits

- Merges are learned from whitespace-delimited words, so the space byte never
  appears inside a merge and nothing merges across a space. Encoding still
  handles arbitrary bytes, including spaces and UTF-8, but a real tokenizer
  wants a pre-tokenization split (GPT-2's regex, or a sentencepiece normaliser)
  in front of this. That is not here.
- No normalisation, no special tokens, no byte fallback policy beyond "every
  byte is already a token".
- The benchmark is single-threaded. Its request latencies do not include network
  time, queueing, inference or contention between workers. Allocated MB/pass
  is cumulative allocation, not peak resident memory.

## Licence

MIT. See `LICENSE`.
