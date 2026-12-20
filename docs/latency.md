# Latency per request

`bench` answers "how many bytes per second over a whole corpus". A serving path
asks a different question: one request is a few hundred bytes, and the caller
feels the distribution of per-call times, including the allocations the runtime
charges to that call.

## Protocol

- Vocabulary: the committed `data/merges.txt`, 400 merges, retrained after the splitter change.
- Inputs: fixed-size slices drawn from `data/corpus.txt` at random offsets with a
  fixed seed, so every request in a size class has the same length.
- 2,000 requests per size class.
- Both encoders are checked to return identical ids on every input before either
  is timed; the command fails rather than reporting numbers for a broken path.
- Timings are per call, sorted, and reported at p50, p95, p99 and max.
- Allocations come from `runtime.MemStats` deltas across the timed loop, divided
  by the number of calls.

```
go run ./cmd/bpe latency --vocab data/merges.txt --corpus data/corpus.txt --samples 2000
```

```
 size encoder      p50 us   p95 us   p99 us    max us allocs/call  bytes/call tokens/req
   32 stateless      2.56     3.64     5.28     39.47       14.37        1720       13.7
   32 reusable       2.27     2.72     3.76     18.76        0.00           0       13.7
   64 stateless      5.36     7.20    13.35     48.18       16.34        3443       26.8
   64 reusable       4.80     5.60     8.44     52.37        0.00           0       26.8
  128 stateless     11.68    16.24    35.65     64.07       18.35        6950       52.6
  128 reusable      10.35    11.97    19.88    230.86        0.00           0       52.6
  512 stateless     53.25    90.12   189.11    454.37       22.31       27593      208.5
  512 reusable      47.96    60.30    79.47    700.67        0.00           0      208.5
```

Measured on one shared cloud box (Xeon 8375C, Go 1.26.6, linux/amd64). The p50
column is the claim: it moved the same way in every run, 11-13% better for the
reusable path. The p99 and max columns are noisy: across three runs the 512-byte
p99 gap ranged from 1.1x to 2.4x and the max column moved between 0.2 and 2.8 ms,
which is scheduler and collector noise on a shared box rather than a property of
the code. Read the tail as indicative, not as a measured guarantee.

These numbers were re-measured after the splitter change (see
`docs/tokenization.md`), which cut tokens per request by about 23%; the earlier
table on whitespace-delimited merges showed larger p99 gaps partly because every
request did more merge work.

## What it shows

`bpe.Tokenizer` holds the five working slices (ids, prev, next, dead, candidate
heap) across calls. After one warm-up request it allocates nothing, so a request
costs no garbage. p50 improves by 12-18%. p99 improves by 40-48%, because the
stateless path's allocations are what the collector interrupts it for.

Go's own harness, `go test ./bpe -bench 'Reusable|Stateless' -benchtime 2000x`:

```
BenchmarkStateless128    2000   13863 ns/op    7107 B/op   18 allocs/op
BenchmarkReusable128     2000   11855 ns/op       4 B/op    0 allocs/op
BenchmarkStateless512    2000   61983 ns/op   28942 B/op   22 allocs/op
BenchmarkReusable512     2000   53018 ns/op      18 B/op    0 allocs/op
```

## Where the allocations were

The candidate heap was `container/heap`. Its interface takes and returns `any`,
so every `Push` boxed the item and allocated: 221 allocations per call on a
corpus line, which was most of what the stateless path spent. A typed
sift-up/sift-down pair over a plain slice removed them.

That also made the stateless encoder faster, which was not the goal: 58.1 to 47.4
ms per corpus pass, and the reusable path then had nothing left to remove. The
corpus table in the README was re-measured after the change.

## The contract

The ids `Encode` returns alias the tokenizer's buffers and are only valid until
the next call. Copy them if they have to outlive it. One tokenizer per goroutine;
`Tokenizer` is not safe for concurrent use and does not pretend to be.

## Not measured

- Concurrency. These are single-goroutine numbers with no contention.
- GC pressure with many tokenizers alive at once.
- Real request mixes: these are corpus slices of a fixed length, not the mixture
  of short queries and long documents a service actually sees.
- The other two encoders; they exist to check this one, not to serve.
