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
| naive (rescan a slice) | 237.6 | 1.7 | 0.883 | 71.6 |
| list (linked list, full rescan per merge) | 225.6 | 1.8 | 0.930 | 9.9 |
| heap (linked list plus a min-heap of pairs) | **47.4** | **8.4** | **4.428** | 23.7 |

The heap version is 5.0x the naive one and 4.8x the linked-list one on this
corpus. The interesting part is where the speed comes from. Splicing a merge
into a linked list removes only 8% of the time, because the cost is in choosing
which pair to merge next, not in doing the merge. Replacing the rescan with a
heap is what buys the 3.9x; the allocation column is the price, since the heap
keeps one entry per candidate pair instead of reusing one array.

Measured on one shared cloud box (Xeon 8375C, Go 1.26.6, linux/amd64). Absolute
numbers move between machines; the ratio between the three encoders is the
claim worth carrying.

## Latency per request

Throughput over a whole corpus is the wrong number for a serving path. One
request is a few hundred bytes, and what a caller feels is the distribution of
per-call times, including the allocations the runtime charges to that call.

```
go run ./cmd/bpe latency --vocab data/merges.txt --corpus data/corpus.txt --samples 2000
```

2,000 requests per size, each a fixed-size slice drawn from the corpus, both
encoders checked to agree before either is timed:

| request | encoder | p50 us | p95 us | p99 us | allocs/call | bytes/call |
| --- | --- | --- | --- | --- | --- | --- |
| 32 B | stateless | 3.14 | 4.12 | 6.27 | 14.8 | 1,781 |
| 32 B | reusable | **2.58** | **3.15** | **3.61** | **0** | **0** |
| 128 B | stateless | 13.53 | 18.46 | 27.04 | 18.8 | 7,141 |
| 128 B | reusable | **11.62** | **13.02** | **16.29** | **0** | **0** |
| 512 B | stateless | 60.01 | 72.83 | 117.83 | 22.9 | 28,870 |
| 512 B | reusable | **52.87** | **58.02** | **61.42** | **0** | **0** |

`bpe.Tokenizer` holds the five working slices across calls, so after one warm-up
request it allocates nothing. The p50 gain is 12-18%; the p99 gain is 40-48%,
because the stateless path's allocations are what the collector interrupts it
for. Go's harness agrees:

```
BenchmarkStateless128    2000   13863 ns/op    7107 B/op   18 allocs/op
BenchmarkReusable128     2000   11855 ns/op       4 B/op    0 allocs/op
BenchmarkStateless512    2000   61983 ns/op   28942 B/op   22 allocs/op
BenchmarkReusable512     2000   53018 ns/op      18 B/op    0 allocs/op
```

The contract that comes with it: the ids `Encode` returns alias the tokenizer's
own buffers, so they are only valid until the next call. Copy them if they have
to outlive it, or keep one tokenizer per goroutine.

Two things fell out of this that are worth naming. The candidate heap used to be
`container/heap`, which takes and returns `any`, so every `Push` boxed the item
and allocated: 221 allocations per call, which was most of what the stateless
path spent. Replacing it with a typed sift-up/sift-down pair removed those, and
the stateless encoder got 20% faster as a side effect (58.1 to 47.4 ms per corpus
pass). The reusable path then had nothing left to remove.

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
- Single-threaded. The latency numbers are one goroutine with no contention; GC
  pressure under many concurrent requests is not measured here.
- `Tokenizer` grows its buffers to the input length and never shrinks them, so a
  single very large input sets the memory a tokenizer holds for the rest of its
  life.
- The benchmark is a throughput measurement on one machine, not a latency
  percentile study.

## Licence

MIT. See `LICENSE`.
