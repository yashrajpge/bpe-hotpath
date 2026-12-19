# Latency per request

`bench` answers "how many bytes per second over a whole corpus". A serving path
asks a different question: one request is a few hundred bytes, and the caller
feels the distribution of per-call times, including the allocations the runtime
charges to that call.

## Protocol

- Vocabulary: the committed `data/merges.txt`, 400 merges.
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
   32 stateless      3.14     4.12     6.27     60.43       14.77        1781       17.8
   32 reusable       2.58     3.15     3.61     23.04        0.00           0       17.8
   64 stateless      6.46     8.86    12.16    113.58       16.81        3570       35.1
   64 reusable       5.43     6.30     8.12     26.21        0.00           0       35.1
  128 stateless     13.53    18.46    27.04    183.42       18.83        7141       69.2
  128 reusable      11.62    13.02    16.29    255.19        0.00           0       69.2
  512 stateless     60.01    72.83   117.83    128.77       22.93       28870      275.5
  512 reusable      52.87    58.02    61.42    244.57        0.00           0      275.5
```

Measured on one shared cloud box (Xeon 8375C, Go 1.26.6, linux/amd64). The p50
and p99 columns moved the same way across repeated runs; the max column did not,
which is why it is printed but not summarised.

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
