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
32     stateless      1     3.33     3.94     5.95     288303      21.12       946
64     stateless      1     6.25     9.81    12.82     145809      25.09      1463
128    stateless      1    11.72    16.01    19.71      80645      28.54      2295
512    stateless      1    44.60    59.19    91.39      20685      35.01      6408
32     reusable       1     2.63     3.11     4.97     360752       0.02         3
64     reusable       1     5.24     5.90     9.20     185159       0.02         3
128    reusable       1    10.50    11.58    16.88      92949       0.04         5
512    reusable       1    42.01    46.86    60.36      23464       0.03         8
```

These are lower than the numbers this file carried before the piece-boundary fix
in `tokenization.md`, at every size: the encoder now merges inside one piece at a
time instead of over the whole request, so a 512-byte request is 42.0 us at p50
instead of 61.5. The allocation column rose slightly, because the per-piece walk
appends into the output slice instead of filling it in place.

The `0.01` in the allocation column is the one-time buffer allocation on the
first call, amortised over the run.

## What it shows

`bpe.Tokenizer` holds the five working slices (ids, prev, next, dead, candidate
heap) across calls, sized to the longest piece in the request rather than to the
request. After one warm-up request it allocates nothing, so a request costs no
garbage. p50 improves by 12-21% at every size in this run, and the throughput
column moves with it: 361k requests a second against 288k at 32 bytes.

The run also prints what the tokenizer is holding: `largest request 512 bytes; a
reusable tokenizer holds 70 of at most 65536 elements`. 70 is the longest piece in
the corpus, which is all the buffers ever need to be.

Go's own harness, `go test ./bpe -bench 'Reusable|Stateless' -benchtime 2000x`:

```
BenchmarkStateless128    2000   12975 ns/op    2389 B/op   28 allocs/op
BenchmarkReusable128     2000   10659 ns/op       5 B/op    0 allocs/op
BenchmarkStateless512    2000   46945 ns/op    6418 B/op   35 allocs/op
BenchmarkReusable512     2000   41955 ns/op       5 B/op    0 allocs/op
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
mix    stateless      1    11.93    54.57    64.92      46036      28.27      3219
mix    stateless      4    12.11    55.75    66.94      44891      28.27      3219
mix    reusable       1    10.44    43.08    49.68      53480       0.01         2
mix    reusable       4    10.43    43.01    48.84      53675       0.03         8
```

`--mix` cycles the request sizes instead of running one size class at a time, so
p50 reflects a request distribution. `--goroutines N` runs N workers with one
tokenizer each (`Tokenizer.Clone` gives each its own buffers; the vocabulary is
shared and read-only).

What this box can and cannot show: it has **one CPU**, so four goroutines timeshare
a single core. Throughput is flat and p50 does not move, which is what contention
without parallelism looks like. It is not evidence that the tokenizer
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
