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

Corpus: 397,275 bytes over 6,354 lines, 400 merges, 160,613 tokens per pass
(2.52 bytes per token).

| encoder | wall ms/pass | MB/s | Mtok/s | alloc MB/pass |
| --- | --- | --- | --- | --- |
| naive (rescan a slice) | 232.8 | 1.7 | 0.690 | 78.9 |
| list (linked list, full rescan per merge) | 216.0 | 1.8 | 0.743 | 9.9 |
| heap (linked list plus a min-heap of pairs) | **40.0** | **9.9** | **4.018** | 23.3 |

The heap version is 5.8x the naive one and 5.4x the linked-list one on this
corpus. The interesting part is where the speed comes from. Splicing a merge
into a linked list removes only 8% of the time, because the cost is in choosing
which pair to merge next, not in doing the merge. Replacing the rescan with a
heap is what buys the 3.9x; the allocation column is the price, since the heap
keeps one entry per candidate pair instead of reusing one array.

Measured on one shared cloud box (Xeon 8375C, Go 1.26.6, linux/amd64). Absolute
numbers move between machines; the ratio between the three encoders is the
claim worth carrying.

## Tokenization: what the splitter buys

Training used to count whitespace-delimited words, which means no merge could
ever contain a space, so "the" and " the" had to tokenize the same way. The
corpus is now cut into pieces first (`bpe.Split`): a run of letters, of digits or
of punctuation is one piece, and the last character of a whitespace run joins the
piece after it, which is what keeps a leading space attached to the word.

That is GPT-2-shaped, not GPT-2-identical, and `docs/tokenization.md` states the
rules exactly. The measured effect on the same corpus and the same 400 merges:

| | before (whitespace words) | after (split pieces) |
| --- | --- | --- |
| tokens per corpus pass | 209,868 | **160,613** |
| bytes per token | 1.89 | **2.52** |
| heap encoder, ms per pass | 47.4 | **40.0** |
| naive encoder, ms per pass | 237.6 | 232.8 |

23% fewer tokens for the same bytes: the model that consumes these ids sees a
shorter sequence for the same text, and the encoder does less merging work
because more of the answer is already in the table. Both encoders got faster, and
the gap between them widened, because the per-merge bookkeeping is a larger share
of a shorter job.

## Latency per request

Throughput over a whole corpus is the wrong number for a serving path. One
request is a few hundred bytes, and what a caller feels is the distribution of
per-call times, including the allocations the runtime charges to that call.

```
go run ./cmd/bpe latency --vocab data/merges.txt --corpus data/corpus.txt --samples 2000
```

2,000 requests per size, each a fixed-size slice drawn from the corpus, both
encoders checked to agree before either is timed:

| request | encoder | p50 us | p99 us | req/s | allocs/call |
| --- | --- | --- | --- | --- | --- |
| 32 B | stateless | 3.63 | 8.94 | 247,853 | 14.4 |
| 32 B | reusable | **2.99** | **8.36** | **306,464** | **0.01** |
| 128 B | stateless | 15.34 | 53.65 | 59,714 | 18.3 |
| 128 B | reusable | **13.37** | **21.21** | **72,417** | **0.01** |
| 512 B | stateless | 70.87 | 153.47 | 13,132 | 22.3 |
| 512 B | reusable | **61.49** | **88.09** | **15,989** | **0.01** |

`bpe.Tokenizer` holds the five working slices across calls, so after one warm-up
request it allocates nothing: 0.01 allocations per call against 14-22 for the
stateless path. p50 improves 13-18% and throughput with it. The p99 column is
noisier than p50 on a shared box, so read p50 and the allocation count as the
claims and the tail as indicative.

`--mix` cycles several request sizes and `--goroutines N` runs N workers with one
tokenizer each. This box has a single CPU, so the four-worker rows measure
contention rather than scaling (throughput +4%, p50 unchanged); a multi-core run
is still owed and `docs/latency.md` says so instead of quoting a number that
would only measure the scheduler. Go's harness agrees:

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

- The splitter is GPT-2-shaped rather than GPT-2-identical: no contraction
  handling (`'s`, `'t`), no special-token reservation, and the piece classes are
  letter, digit, punctuation and whitespace. A production tokenizer also needs a
  normaliser in front of this, and there is none.
- No normalisation, no special tokens, no byte fallback policy beyond "every
  byte is already a token".
- Single-threaded. The latency numbers are one goroutine with no contention; GC
  pressure under many concurrent requests is not measured here.
- `Tokenizer` keeps its working buffers up to `bpe.MaxRetained` (64 KiB of
  input) and encodes anything longer through a scratch buffer it then drops, so
  a pooled tokenizer's floor is bounded by the cap rather than by the largest
  document it ever saw. The cap does not make a huge input cheap: a 1 MB request
  still allocates about 85 MB while it runs, mostly the candidate heap. See
  `docs/tokenization.md`.
- The benchmark is a throughput measurement on one machine, not a latency
  percentile study.

## Licence

MIT. See `LICENSE`.
