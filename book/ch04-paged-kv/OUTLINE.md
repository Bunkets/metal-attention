# Chapter 4 outline (shared contract for all three part files)

Code commit: **1808ef2** (`git show 1808ef2:<path>`). Numbers ONLY from results/decode_paged.json (plus
decode_flash.json / bandwidth.json for recall). Figures: results/plots/m4_paging_overhead.svg,
m4_mixed_batch.svg. Listings via code-listing + numbered(start)[...] verbatim.
Code: src/metal_attention/kv_cache/paged.py (PagedKVCache: blocks, LIFO free list, refcounts, fork,
copy-on-write, _write/_copy_block storage hooks (added for M5), block_table, gather),
src/metal_attention/kernels/decode_paged.metal (v6 + block-table indirection, per-sequence lengths),
src/metal_attention/ops/paged.py, tests/test_paged_cache.py, tests/test_paged_attention.py,
bench/decode_paged.py (note: contiguous_to_paged lays blocks out in REVERSED pool order so the table is a
real indirection), bench/plot_m4.py. Ch. 3 taught v6 (split-K, GQA head chunks in one threadgroup, online
softmax/merge, compile-time loops); refer back, don't re-teach.
Note: results/decode_paged.json was produced by code at commit b7849cf; the kernel and the timed code paths
are byte-identical at 1808ef2 (only PagedKVCache gained the _write/_copy_block hooks). Say so once.

New terms: serving, request/sequence, internal vs external fragmentation, reservation waste, page, page
table, virtual vs physical address, block, block size, block table, free list (LIFO), reference count,
fork, prefix sharing (shared system prompt / parallel sampling / beam search), copy-on-write, indirection,
dependent load, padding waste in batched decode.

## part1.typ
= Learning objectives / = Prerequisites and where this fits
= Motivation (mixed batch of 8 sequences 256…8192 tokens: contiguous-padded 3408 µs vs paged 1124 µs on
  Llama-3-8B shape — and memory 2.4–3× less; numbers from mixed_batch rows)
= The memory problem in LLM serving (contiguous per-sequence buffers sized to max length; internal
  fragmentation (reserved but unused), external fragmentation (free memory in pieces); worked example by
  hand with a small pool; growing a sequence = reallocate + copy)
= Virtual memory in one page (pages, page table, address translation, the analogy table: OS ↔ KV cache;
  cetz diagram: logical token positions → block table → physical blocks in the pool)
= The PagedAttention idea (vLLM: Kwon et al., SOSP 2023, arXiv:2309.06180 — verify id; blocks of
  block_size tokens; per-sequence block table; worst-case waste < 1 block per sequence; worked number)

## part2.typ
= PagedKVCache, line by line (pool layout (NB, Hkv, BS, D) and why; LIFO free list and why; _alloc /
  _release / refcounts; new_sequence / append (slot arithmetic, block boundary, the loop for multi-token
  appends); storage hooks)
= Sharing prefixes: fork and copy-on-write (fork increments refcounts; COW only for a shared PARTIAL last
  block; full shared blocks never written again; cetz diagram before/after COW; worked example with
  block_size 4 from tests/test_paged_cache.py)
= Freeing and the invariants (refcount = number of sequences holding the block; free list = blocks with
  refcount 0; prove these invariants are maintained by every operation)
= Kernel inputs (block_table padding, lengths; gather for tests)

## part3.typ
= The paged decode kernel (decode_paged.metal vs decode_split_gqa_tg.metal: the ONLY differences — address
  computation via block table (dependent load), per-sequence length L = lengths[b], empty splits; chunk
  rounded to whole blocks in ops/paged.py; bitwise identity test and why it holds when splits align)
= Testing (bitwise identity, variable lengths, forks, scattered blocks)
= Results (overhead figure: +1…+10% vs contiguous with the same split count, little dependence on block size
  8…256 — report precisely per shape/L from JSON, note the negative values at Qwen L=1024 as noise/cache
  effects without inventing a cause; mixed-batch figure: time and memory vs padded contiguous (ours v6 and
  mx.fast SDPA); interpretation: what the indirection costs (one dependent 4-byte load per key per
  SIMD-group team, mostly cached) vs what paging saves)
= Bugs and lessons (M4 produced no kernel bugs in PROGRESS.md — say so honestly; lessons from design:
  bitwise-identity testing as a strong oracle, reversed block layout in the benchmark to avoid a fake
  indirection; cite PROGRESS log entries only if they exist)
= Summary
= Exercises (8–12: fragmentation by hand, block-size trade-off calculation, refcount invariant proof,
  COW scenarios, implement `truncate(seq, n)`, implement prefix-hash lookup for sharing (design), estimate
  indirection overhead, extend kernel to MLA/quantized (hint M5/M6); graded)
= Glossary
= Further reading (ONLY certain: Kwon et al. "Efficient Memory Management for Large Language Model Serving
  with PagedAttention", SOSP 2023, arXiv:2309.06180; a standard OS textbook chapter on paging, e.g.
  Arpaci-Dusseau & Arpaci-Dusseau, "Operating Systems: Three Easy Pieces" (free online book), chapters on
  paging; Bryant & O'Hallaron CS:APP ch. 9 Virtual Memory. Verify; omit doubt.)
#appendix[ = Solutions to exercises ]
