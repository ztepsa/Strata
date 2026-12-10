# Qwen4-35B-A3B on an M1 Pro (Metal, `q4_lite`): what was measured and changed

Machine: MacBook Pro M1 Pro (10-core CPU, 16-core GPU, MTLGPUFamilyApple7), 32 GB, macOS 27, Metal cap raised to
29,696 MiB (`sudo sysctl iogpu.wired_limit_mb=29696`). Model: ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF of Qwen4-35B-A3B
(shard 1 15.5 GB; shard 2 = the n-gram table), Strata's MTP draft layer (`Qwen4-35B-A3B-MTP.strata`, Dec 7 head),
`--spec 2`, 64K context, one slot, text only (pictures since: Memory 7). Base: release 0.2.29 / engine 0.1.77 (`c6957016d`).

Measured with a local benchmark harness (an xbench-style speed test: streaming wall clock, cold prompts) and, for single
changes, the engine's own `STRATA_METAL_PROFILE=1` mean GPU time per 2-token decode window.

## Results

| | Short decode | Decode at ~63K | Cold prefill (63K) | Needles |
|---|---:|---:|---:|---|
| released engine 0.1.77 (GSQ not offered; with the kernels below, streaming) | 30.0 tok/s | 29.2 | 253 tok/s | 3/3 |
| this branch, decode work only (2026-12-09) | 45.2 | 42.0 | 270 | 3/3 |
| **this branch** (2026-12-10; the profile adds `spec_min_p` 0.5, the Latin draft head and 4096-row prompt chunks, below) | **48.2** | **45.9** | **484** | 3/3 |
| llama.cpp `0a59041a3`, same file, MTP 2 drafts | 34.0 | 33.8 | 250 | 3/3 |

2-token decode window, GPU ms: 46.0 (released, streaming) -> 46 (resident) -> 36.5 (fp16 path) -> 35.4 (CTAB off) ->
32.1 (expert tiles 8,1,4 / 8,2,4).

## Changes (branch `mac-qwen4-gsq`)

1. **GSQ-RCO on Metal.** Its routed down experts are IQ2_XXS / IQ2_XS / IQ2_S in 6 of 40 layers (the rest IQ3_S /
   IQ3_XXS). `moe.metal` / `moe_mm.metal` had no down kernels for the IQ2 types (the decoders were there, for gate/up),
   the host's down-type table (`iq_host.cpp d_qk`) lacked IQ2_XXS / IQ2_XS / IQ3_XXS / IQ2_S (CUDA's `STRATA_D_FMTS`
   has them), `prompt_chain.inc dn_ok` refused them, and the launcher did not offer GSQ on `metal`.
2. **A resident window gives back the host code's device weight copies.** `stream_arena()` purges the copies the shared
   host code uploads for the CUDA-shaped kernels (expert cache, dense pool, head); a resident window kept them: 14.9 GB
   on this Mac, which then swapped. Now both do (`STRATA_METAL_KEEP_HOST_WEIGHTS=1` keeps them).
3. **Resident when it fits:** the resident rule's margin beside the model is 8 GiB (was 12, sized while the copies
   stayed), so GSQ-RCO (15.1 GB) stays resident on 32 GB: 7.1 GiB free at the lowest, no swap.
4. **M1 defaults** (`g_apple7`; every `STRATA_METAL_*` variable still decides when set):
   - the fp16 decode windows for a resident model with i-quant experts (before: only files named `-IQ3_S-` / `-Q2_0-`):
     46.0 -> 36.5 ms (half activations and products: less register and memory traffic);
   - `CTAB` off (the i-quant grids copied to threadgroup memory): 36.5 -> 35.4 ms;
   - i-quant expert tiles: gate/up `8,1,4` (32,1,4 34.99 ms; 16,1,4 32.84; 32,2,4 52.55; 8,2,4 52.00), down `8,2,4`.
5. **fp16 IQ3_S / IQ3_XXS experts** (`moe_gu16` / `moe_down16`), per kernel, opt-in `STRATA_METAL_F16_EXPERTS=1`:
   ~0.4 ms of 33 (the i-quant decode bounds these kernels, not the products).
6. **`qsa_attn_l`** (decode and prompt): the attention scores with 4 threads a cell instead of a 32-lane `simd_sum` per
   cell and head, the V sum reading the weights 4 cells at a time in `qsa_attn`'s order. `qsa_prompt_parity`
   (`QSA_ALT=qsa_attn_l`) PASS; T 2048: 45.7 -> 26.6 ms a layer at position 0, 92.3 -> 54.1 at 30K. Decode window
   32.15 -> 31.95 ms. `STRATA_PROMPT_QSA_L=0` / `STRATA_METAL_QSA_L=0`: `qsa_attn`.

## Prompt processing on the M1 (the prompt chain without the M5's matrix-unit layout: the v2 expert kernels)

A 2048-row chunk, `STRATA_PROMPT_KPROF`, at the start 6.5 s of GPU: the routed experts 55% (0.9 TFLOP/s: 16-row tiles
with a 16-deep K step, each expert's weights decoded ~4 times a chunk), the dense GEMMs 29% (~4.5 TFLOP/s, near the
GPU's peak), attention 7%, the DeltaNet scan 4%. Now 4.4 s, prefill at 63.5K 270 -> see Results.

1. **Expert tiles** (`b.m1t`: an M1 whose experts are all i-quants): TM 32, gate/up and down `32,32,64,4` (K 64 a step,
   4 simdgroups). `moe_mm_parity --bench --v2` (T 4096 / 512 experts = the 64 rows an expert of a 2K chunk of 256),
   gate/up + down a layer: IQ3_S 202 -> 105 ms, IQ3_XXS -> 100, IQ2_S -> 140, IQ2_XS -> 110, IQ2_XXS -> 99. Parity PASS.
   The no-decode probe (`MM_PROBE=1`) puts the matmul2d calls at ~60% of the gate/up time. `STRATA_PROMPT_M1_TILES=0`
   restores the old tiles; `STRATA_PROMPT_TM` / `STRATA_PROMPT_GU2[_<type>]` / `STRATA_PROMPT_DN2[_<type>]` screen others.
2. **`mm_gu2`'s output staging inside its weight tiles** (free after the K loop): 14 -> 10 KB a threadgroup, more
   threadgroups a core (an M1 core seems to hold ~32 KB): gate/up IQ3_S 67.0 -> 63.0 ms, IQ2_S 93.3 -> 72.3 (its grid
   table alone is 8.3 KB), IQ2_XS 71.3 -> 62.8.
3. **`qsa_score_mm`** on the M1 (the matrix indexer scoring; its non-M5 path passes `qsa_prompt_parity`): 33.8 -> 4.4 ms
   a layer at 30K. `qsa_attn_mm` / `qsa_flash` stay off (128 / 150 against 99 ms on the M1). `STRATA_PROMPT_SCORE_MM=0`.
4. **`gdn_scanr_4_8`** (bit-identical, the M4's pick): 277 -> 221 ms a chunk.
5. **The 260-wide HC GEMM on 128 x 32 tiles** (64 x 64 computes 320 columns): 247 -> 211 ms a chunk. The wide shapes
   keep 64 x 64 (128 x 64, 64 x 128, 128 x 128 x 8 were 15-25% slower). `STRATA_METAL_GEMM_T=N:K:TM:TN:SG,...` screens.
6. **The drafter's prompt rows only for the prompt's last draft window.** `mtp_prefill` ran the draft layer's K/V over
   every prompt row in groups of 8 (~0.32 s a chunk, beside the chain on the GPU: a chunk's wall 5022 against 4702 ms
   GPU); the draft layer attends to the 2051 cells up to its own, so rows before `pos0 + n - 2051 - 16` are skipped.
   `STRATA_METAL_MTP_PREFILL_ALL=1`: every row. `STRATA_METAL_PROMPT_TIMES=1` prints a chunk's host / wall / GPU times.

7. **Quad expert tiles** (`mm_gu2q` / `mm_down2q`, `STRATA_PROMPT_QUAD=0`: pairs): up to four 32-row tiles of an expert a
   threadgroup, one weight decode: IQ3_S gate/up 53.7 -> 50.2 ms a layer at 64 rows an expert, 95.4 -> 87.8 at 128; 63K
   prefill 465 -> 473 tok/s with 4096-row chunks. 64-row tiles (paired) were worse (1.23x padding against 1.12x).
   The dense GEMMs at 4096-row chunks: 64 x 64 still best (~4.7 TFLOP/s; 128 x 64 and 128 x 128 x 8 15-20% slower).
8. **The prompt's top-k on `qsa_topk2`** (the decode window's parallel radix select; `qsa_parity`: 0 of 6153 ids differ
   from the CPU's sort): a 22K prompt's top-k 1266 -> 227 ms, 63K prefill 473 -> 483 tok/s. `STRATA_PROMPT_TOPK2=0` / `=1`.
9. **`stage_w`'s decoded weights in 4-wide threadgroup stores** (the same halves; parity errors unchanged): IQ3_S gate/up
   87.8 -> 85.9 ms a layer at 128 rows an expert, down 41.6 -> 41.1; 63K prefill 484 tok/s (needles 490).
10. **`gr_norm_h` with the row in registers** (gr_norm2's way, the same arithmetic): the kernel ~10% faster, ~0.2% of a
    prompt.

4096-row chunks (`STRATA_METAL_PROMPT_CHUNK=4096`): no gain with the first tiles, +4-6% with the paired / constant-table expert
kernels (63K 447 -> 465, 111K 439 -> 465 tok/s; the chunk buffers ~2 GiB more); 6144 / 8192 no better. Measured and not taken
(prompt): TM 64 tiles (1.46x padding: slower), the M5's ragged
`mm_gu6` / `mm_down6` (they decode straight into the M5's register layout: wrong on an M1), the two-dispatch HC read
(`gr2.metal`, slower on the M1).

7. **Profile settings** (the benchmark harness's run config, not the engine): `sampling.strata_tune.spec_min_p` 0.5 (a draft the
   drafter is less sure of is not verified: a 1-token window, ~24.5 ms once warm, against ~33 ms for 2 tokens; decode
   41.3 / 52.2 / 46.1 -> 43.4 / 52.6 / 46.6 tok/s over 3 x 400 tokens, each server start's first 1-token windows included)
   and `STRATA_METAL_DRAFT_VOCAB=terminal/data/draft_vocab_latin.bin` (the draft head over 62K of 106K tokens: a draft
   round 2.82 -> 2.27 ms, +2%; `draft_vocab_en.bin` 2.00 ms, +2.5%; acceptance unchanged on English text).

## Memory, long contexts and batch slots (2026-12-10)

1. **No dead core K/V carve on Metal** (`qsa_set_kv_external`, core/layer.cpp; set by generate.cpp on Metal, not with
   `--loop-adapter`; `STRATA_METAL_CORE_KV=1`: as before). The window keeps every sequence's K/V and indexer rows and binds
   the sessions' QSA states to them, and `session_zero` notes the sessions' own device buffers are not read on Metal - yet
   `session_init` carved fp16 K/V pools and pooled rows at `--max-context` for every session (~22 KB a token and sequence;
   the measured growth was 35 KB a token with the window's own 11.8 KB). 64K: Metal at load 32.77 -> 31.45 GiB, peak
   35.74 -> 34.43; 4x64K peak 44.6 -> 37.9 GiB; 2x128K 46.6 -> 38.6. 256K fits now (2.5 GiB free at the lowest, no swap).
2. **Batch slots bound to their sets** (`slots_init`): a slot session's QSA states point at its set's buffers, as the main
   session's do, so a parked slot saves its real K/V. 3 conversations on 2 slots with `--conversation-cache-mib 1024`: each
   parks in ~30 ms and restores in ~15 ms, every second turn recalls its own code (first token after 0.5 s). Strata turns
   the conversation cache off by itself on this Mac ("not enough free RAM"): ask for it.
3. **`gdn_step`'s half plane at the row `tr`**: a batch window's rows (t = 0 there) all wrote row 0's. Bit-identical for one
   sequence.
4. **Batch windows on the fp16 path** (Apple7 default, `STRATA_METAL_F16_ROWS=0/1`): `gdn_step#rows` and `qsa_merge#rows`
   write the half planes. 2 greedy requests together answer exactly as each alone (the float rows drifted from the fp16
   single path); 4x64K: 15.3 tok/s each with 4 at once, 60.9 aggregate (was 12.3 / 48.3); 2x128K: 27-28 each (was ~22).
5. **`--prefill 2048` beside batch slots** (the serve layer's prompt piece): the other slots pause ~5.5 s between a long
   prompt's pieces (4096: ~10 s; 1024: ~3 s), the reader 289 -> 261 tok/s beside 3 decoding slots.

6. **The host weight copies given back at the end of the start** (`window_init` after the MTP layer; with `--batch`,
   `window_init_slots`), not at the first window: until then a resident Mac held them (~13.5-13.8 GB) beside the window's
   own. Without pictures the slot profiles just fit until their first request; with the picture reader (+1.15 GB) and the
   conversation cache 4x64K and 2x128K swapped 4-11 GB before it (the memory watchdog stopped one). Now 9.0 / 8.3 GiB
   free after the load. The lazy calls stay (a start that skips both).
7. **Pictures** (the benchmark harness writes the run config's "vision" section: this package's `strata-vision --gpu`, unsloth's
   `mmproj-F16.gguf`, max 1024 image tokens; the engine gets `--vision`). The reader is Strata's own Metal tower
   (qwen3vl_merger, 27 layers): 951 MiB of GPU memory, ~1.15 GB footprint, ready in ~5 s, a 768 x 512 picture (386 tokens)
   in ~2 s end to end; the first picture after a kernel change ~33 s (the M-RoPE shader variants compile once). Same token
   count and greedy answer as llama.cpp's mtmd on the same picture; a borderline colour (PIL orange) named orange in 13 / 20
   samples against llama.cpp's 18 / 20. Speed with the reader loaded: 64K 48.0 / 45.6 / 485, 128K 48.3 / 45.8 / 43.7 at 112K
   (prefill 484 / 488), 256K 48.5 / 44.6 / 41.3 at 212K (463 / 448), needles 3/3, 3.0-5.7 GiB free at the lowest.

Long contexts (one slot): decode 47.7 short, 45.0 at 63K, 42.9 at 111K, 41.6 at 212K; prefill 444 / 439 / 421 tok/s;
needles 3/3 at each size. Draft rows on Metal batch windows stay off (#5674): MTP drafts only while one slot decodes.

## Measured and not taken

- `--spec 3` (2 drafts): 31.8 / 49.7 / 35.4 tok/s prose / code / list against 39.9 / 49.1 / 43.2 for `--spec 2`
  (a 3-token window 46.3 ms against 33.3; two draft rounds 5.4 ms against 2.9).
- `STRATA_METAL_GEMV_NR=2` (no change), `STRATA_METAL_HCLD=1` (43.3 ms, worse, as on the M5 Max).
- M1 fp16 dense GEMV tiles (`STRATA_METAL_M1_GEMV=1`): each kernel class faster alone (IQ4_XS 2.27 -> 1.58 ms), no gain
  in a whole window (31.95 against 32.00 ms): the window is bound by its ~590 dependent barrier groups, not one kernel.
- Kernel fusion: `STRATA_METAL_NOBARRIER=1` (measurement) drops every barrier but those before index readers: a 2-token
  window 32.0 -> 30.3 ms GPU, the ceiling of what fusing could give (`gr_norm_comb` and the like: ~0.3-0.5 ms).
- `gdn_step8` (1024 threads a head): the step 1.24 -> 2.44 ms; constant-memory grids in decode (`STRATA_METAL_CTAB` per
  type): every expert class 11-101% slower (the prompt kernels gain: item 2 above); a one-pass `qsa_score` over the
  window's tokens: 0.79 -> 0.86 ms at 63K; the HC down kernel's tiles (`STRATA_METAL_GRD`): within 3%; the fused GDN input
  GEMM in the prompt (`STRATA_METAL_GDN_FUSE=1`): no change.
- Prompt attention by traffic (the split kernel moves ~7.7 GB a layer and 2K chunk at depth: K/V, q per chunk, partials,
  merge): a flash-style `qsa_flash_l` (one threadgroup a token and kv head, online softmax, the gated fp16 out, no merge;
  parity better than qsa_flash's) 34.6 / 69.7 ms against 30.9 / 61.7 for `qsa_attn_l` + merge at pos 0 / 30K; blocks of
  2 / 4 / 8 chunks a threadgroup (fewer q loads and partials) 28.0 / 27.4 / 27.2 against 26.6 ms. The split kernel's
  parallelism wins: not traffic-bound. Also no gain: the HC up GEMM's tiles, the fp16 experts' wider tiles.
- Decode expert tiles with 8 simdgroups (`STRATA_METAL_MOE_GU=8,1,8`, one table copy for 32 rows): each class alone 11% faster
  (gate/up 5.99 -> 5.35 ms in KPROF), the whole 2-token window unchanged (31.49 -> 31.53 ms over 573 windows, twice).
  As with the dense GEMV tiles: a class's time alone does not bound the window; finding what does needs the GPU's
  counters (Metal System Trace), not another tile.
- The wait after a window (`run_graph`: spin 20 ms, then block): a predicted sleep-then-spin was worse (a 2-token window's
  wall 32.7 -> 34.4 ms: a sleeping core slows the GPU's completion and the next encode), spinning the whole window
  (`STRATA_METAL_SPIN_MS=60`) 32.75 -> 32.45 ms (+0.5%, a core busy all the time): the default stays 20 ms. The ~1.3 ms of
  wall over GPU a window is the submit and the completion, not the wake.
- `presence_penalty`: the server's model-card 1.5 applies only to a request that names no sampling at all (xbench names
  temperature / top_p / top_k, so the speed numbers run without it); an agent runtime that names none pays it in drafts.
- At 63K a decode window costs ~2 ms more than a short one, all in QSA: `qsa_score` 0.79, `qsa_topk` 0.63, `qsa_attn_l`
  +0.49, `qsa_merge` +0.14 ms.
- `gr_downr` (`STRATA_METAL_GRDR=2`, R rows a threadgroup share the xn loads, bit-identical): -7% on the HC down, within
  the noise of a window; 3-4 rows spill registers.
- Prompt attention with both kv groups a threadgroup (`qsa_attn_l2`: the 64 cell ids loaded once, a cell's two K / V rows
  side by side, q as half; parity PASS): 33.7 / 67.1 ms against 26.6 / 54.1 for `qsa_attn_l` at pos 0 / 30K. Fewer,
  heavier threadgroups lose again, as the chunk blocks did.
- `mm_gu2*`'s SwiGLU output in half4 stores: 85.8 against 85.9 ms (no change). `gemm_hc_up` is already one kernel (GEMM
  into threadgroup memory, the sigmoid mix as its epilogue): nothing redundant to drop.
- What is left: no measured lever for the last ~4% of decode or ~3% of prefill at 63K. The next step would be the GPU's
  counters (Instruments' Metal System Trace with counters, a 2-token window and a prompt chunk) and kernels designed from them.

## Where a 2-token window goes now (`STRATA_METAL_KPROF=2`, 32.3 ms, 954 dispatches in 593 barrier groups)

Experts ~8.9 ms (IQ3_S gate/up 2.4, IQ3_S down 2.6, the IQ2 / IQ1_M layers ~3.5), dense GEMVs ~7.5 ms, the
hyper-connection projections (`gr_down_q8` / `gr_up_q8`) ~5.0 ms, the output head 2.7 ms (Q6_K, 398 MiB: ~150 GB/s,
near the peak), `gdn_step` 2.2 ms, the shared expert 1.4 ms, the router ~1 ms (its `ffn_gate_inp` is F32).
The window reads 2.32 GB (~76 GB/s of the ~200 the M1 Pro has): the floor is ~12 ms. What is left is in the
i-quant expert decode (~64 GB/s), the hyper-connections (~73 GB/s) and ~4 µs per dispatch (fusion).

## Building it

```sh
cmake -S engine/metal -B engine/build-metal-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMETAL_CPP_DIR=$PWD/engine/third_party/metal-cpp -DSTRATA_GEOMETRY=q4_lite   # metal-cpp_26, pinned in setup_mac.py
ninja -C engine/build-metal-q4 strata
```

The package used (`pkg-mac-q4/0.1.77-gsq-macos-arm64-metal`) is the installed 0.1.77 component's layout with this
binary and the changed `metal/kernels/*.metal`; a run config names it by path (`"exe"`).
