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
req    encoder     work   p50 us   p95 us   p99 us      req/s allocs/req bytes/req
32     stateless      1     3.63     5.92     8.94     247853      14.36      1713
64     stateless      1     7.36    10.87    16.99     123805      16.38      3480
128    stateless      1    15.34    20.89    53.65      59714      18.34      6932
512    stateless      1    70.87   110.94   153.47      13132      22.30     27509
32     reusable       1     2.99     3.84     8.36     306464       0.01         1
64     reusable       1     6.35     9.03    13.13     147991       0.01         2
128    reusable       1    13.37    17.13    21.21      72417       0.01         5
512    reusable       1    61.49    69.17    88.09      15989       0.01        17
```

The `0.01` in the allocation column is the one-time buffer allocation on the
first call, amortised over the run.

## What it shows

`bpe.Tokenizer` holds the five working slices (ids, prev, next, dead, candidate
heap) across calls. After one warm-up request it allocates nothing, so a request
costs no garbage. p50 improves by 13-18% at every size in this run, and the
throughput column moves with it: 306k requests a second against 248k at 32 bytes.

Go's own harness, `go test ./bpe -bench 'Reusable|Stateless' -benchtime 2000x`:

```
BenchmarkStateless128    2000   13863 ns/op    7107 B/op   18 allocs/op
BenchmarkReusable128     2000   11855 ns/op       4 B/op    0 allocs/op
BenchmarkStateless512    2000   61983 ns/op   28942 B/op   22 allocs/op
BenchmarkReusable512     2000   53018 ns/op      18 B/op    0 allocs/op
```

## Mixed requests and more than one worker

Two flags exist because a single size class and a single goroutine are not what a
server sees.

```
go run ./cmd/bpe latency --vocab data/merges.txt --corpus data/corpus.txt \
  --mix 32,128,512 --samples 9000 --goroutines 4
```

```
req    encoder     work   p50 us   p95 us   p99 us      req/s allocs/req bytes/req
mix    stateless      1    15.91    82.86   144.30      29580      18.34     12084
mix    stateless      4    15.83    79.98   130.03      30823      18.34     12085
mix    reusable       1    13.58    66.01    87.69      36003       0.00         5
mix    reusable       4    13.52    64.58    79.78      37701       0.02        17
```

`--mix` cycles the request sizes instead of running one size class at a time, so
p50 reflects a request distribution. `--goroutines N` runs N workers with one
tokenizer each (`Tokenizer.Clone` gives each its own buffers; the vocabulary is
shared and read-only).

What this box can and cannot show: it has **one CPU**, so four goroutines timeshare
a single core. Throughput rises 4% and p50 does not move, which is what
contention without parallelism looks like. It is not evidence that the tokenizer
fails to scale, and it is not evidence that it does. Running `--goroutines 16` here
would measure the scheduler, so the tool supports it and this file does not quote
it. A multi-core run is the measurement still owed, and it is tracked in the
repo's issues.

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

- Real parallelism. This box has one CPU; the concurrency rows measure contention,
  not scaling.
- GC pressure with many tokenizers alive at once.
- Real request mixes: these are corpus slices of a fixed length, not the mixture
  of short queries and long documents a service actually sees.
- The other two encoders; they exist to check this one, not to serve.
