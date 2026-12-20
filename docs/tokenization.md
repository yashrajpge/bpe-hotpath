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
| tokens per corpus pass | 209,868 | 160,613 |
| bytes per token | 1.89 | 2.52 |
| heap encoder, ms per pass | 47.4 | 40.0 |
| naive encoder, ms per pass | 237.6 | 232.8 |

23% fewer tokens for the same bytes. The encoder also has less to do, because
more of the answer is already in the merge table, and the gap between the heap
encoder and the naive one widened from 5.0x to 5.8x as the per-merge bookkeeping
became a larger share of a shorter job.

`data/merges.txt` was regenerated. A fresh train on the committed corpus
reproduces it byte for byte, which CI checks.
