# The splitter

`bpe.Split` decides what the trainer counts and what the encoder is asked to
encode. Before this change the answer was "whitespace-delimited words", which
made the space byte unmergeable and forced "the" and " the" to tokenize the same
way.

## Rules

Text is cut into pieces by walking it once:

1. A run of letters (Unicode letters and combining marks) is one piece.
2. A run of digits (Unicode digits and numbers) is one piece.
3. A run of anything else that is not whitespace is one piece: punctuation and
   symbols group together.
4. A run of whitespace is split so that its last character joins the piece that
   follows it. A whitespace run at the end of the input stays whole.
5. A byte that is not valid UTF-8 is its own piece, so nothing is dropped or
   rewritten.

Consequences worth knowing:

| input | pieces |
| --- | --- |
| `hello world` | `hello` / ` world` |
| `  hello` | ` ` / ` hello` |
| `a  b` | `a` / ` ` / ` b` |
| `123abc` | `123` / `abc` |
| `don't` | `don` / `'` / `t` |
| `3.14 is pi` | `3` / `.` / `14` / ` is` / ` pi` |
| `café 東京` | `café` / ` 東京` |
| `line\nbreak` | `line` / `\nbreak` |

The invariant that matters: the pieces concatenate back to the input exactly.
The test suite checks that over the whole 405,315-byte corpus, not on examples.

## How this differs from GPT-2

GPT-2 uses the regex `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`,
which handles English contractions as their own pieces and splits punctuation
more finely. This splitter does neither: `don't` becomes `don`, `'`, `t`, and a
punctuation run like `?!` stays together. It is the same shape, not the same
function, and the README says so rather than claiming GPT-2 compatibility.

## Measured effect

Same corpus, same 400 merges, retrained after the change:

| | before | after |
| --- | --- | --- |
| tokens per corpus pass | 209,868 | 160,730 |
| bytes per token | 1.89 | 2.47 |
| heap encoder, ms per pass | 47.4 | 42.6 |
| naive encoder, ms per pass | 237.6 | 46.4 |

The naive encoder's number changed because of the piece-boundary fix described
below, not because of the splitter: it now only ever merges inside a piece of at
most 70 bytes.

23% fewer tokens for the same bytes. The encoder also has less to do, because
more of the answer is already in the merge table, and the gap between the heap
encoder and the naive one widened from 5.0x to 5.8x as the per-merge bookkeeping
became a larger share of a shorter job.

`data/merges.txt` was regenerated. A fresh train on the committed corpus
reproduces it byte for byte, which CI checks.

## What a tokenizer holds between calls

`Tokenizer` reuses five working slices: the symbol ids, the linked-list links,
the dead-node flags, the candidate heap and the output. They used to grow to the
length of the largest input and stay there, so one 1 MB document raised the
memory floor of every tokenizer that handled it for the rest of the process.

They are now capped at `MaxRetained` = 64 KiB of input. A longer input goes
through a scratch buffer that the call drops, and the result of that call owns
its own array rather than aliasing the tokenizer. Measured with a fresh
tokenizer per row, on the committed corpus:

| input | allocated during the call | retained afterwards |
| --- | --- | --- |
| 4 KiB | 0.26 MB | 4,096 elements |
| 64 KiB | 5.1 MB | 65,536 elements |
| 1 MiB | 85.7 MB | 0 |

A tokenizer that encodes 2 KiB, then 1 MiB, then 2 KiB again retains 65,536
elements, not 1,048,576: the cap is what it keeps, not what it can do.

The allocation column is the honest part of this. Capping retention does not
make a 1 MB request cheap, because the candidate heap grows with the number of
positions that have a legal merge, which for a 1 MB document is most of them.
Trimming that needs a different encoder shape (bounded lookahead, or chunking the
input at word boundaries and merging across the seams), and it is not done here.
The cap only means a server's memory floor is predictable, and that a single
oversized request is garbage collected instead of becoming permanent.

`Tokenizer.Retained` reports the current capacity so a pool can log it, and the
`latency` command prints it next to the largest request in the run.

## The boundary the encoder ignored

The splitter's contract says the pieces are what the trainer counts and what the
encoder is expected to see. The trainer kept it: it counts pairs inside a piece,
so every merge in the table is a statement about one piece. The encoders did not.
They ran the merge loop over the whole text, so wherever the table happened to
contain a pair that spans two pieces, that pair merged.

Over the corpus that was 481 merges, 0.3% of the output: 164,018 tokens with
boundary-crossing merges against 164,499 with merges confined to pieces. Small,
but it is the difference between a tokenizer whose output for a word depends only
on the word and one whose output depends on the word before it.

All three encoders now walk the text with `pieceEnd`, the single implementation
of the splitter's rules that `Split` also uses, and merge inside one piece at a
time. The tests check that the encoders agree with a per-piece concatenation over
the whole corpus, and that the pieces `Split` returns still concatenate back to
the input byte for byte.

The working buffers followed: `Tokenizer` sizes them to the longest piece it sees,
not to the longest input. A 1 MiB document leaves it holding 70 elements on this
corpus, and `MaxRetained` now only binds on a piece that is not a word, such as a
megabyte of one letter or a base64 blob with no punctuation in it.
