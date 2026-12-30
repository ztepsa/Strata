# Qwen4-35B-A3B on an M1 (Metal, `q4_lite`): what this branch adds to upstream

This branch is upstream Strata plus what an M1 needs to run ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF of Qwen4-35B-A3B (and SC117's abliterated
copy) well. Machine: MacBook Pro M1 Pro (16-core GPU, `MTLGPUFamilyApple7`), 32 GB. Everything under "M1 only" is chosen by the
GPU family (`g_apple7`, or the device name for the prompt tiles): other Macs run upstream's kernels.

Upstream has the rest: since 0.2.37 the IQ2_XXS / IQ2_XS / IQ2_S down experts (#9297), the resident window's give-back (#9299) and #9260's
M1-M4 decode and prompt kernels; since 0.2.41 `GEMV_DECODE_ONCE` (#10989) and the FP16 pooled keys (#10751); since 0.2.45 the lookup window's
guard (#10985), the drafter's prompt rows, the resident window's size and fp16 decode for a resident IQ3_XXS file by its name.

## Results

M1 Pro, the uncensored IQ3_XXS file through the lab's 64K launch config, `--spec 2`, greedy, one evening (2026-12-30), kernels compiled.

| | this fork on 0.2.38 (aee6b98a1) | this branch (0.2.46) | upstream 0.2.46 as it is |
|---|---:|---:|---:|
| short decode, two replies, tok/s | 46.9 / 55.6 | 46.8 / 54.6 | 42.8 / 48.5 |
| 11.6K prompt, tok/s | 453-455 (2026-12-22) | 455-461 | 303 |
| decode after it, tok/s | 49.9 | 48.8 | 41.5 |
| 5 codes in that prompt | 5/5 | 5/5 | 5/5 |
| a short request right after it | answers | answers | the engine ends (#12336) |
| engine's footprint, GiB | 7.6 | 7.6 | 7.8 |

The short greedy answers are byte-identical to this fork's on 0.2.38; after a long prompt they differ (0.2.45's prompt kernels).

## Changes

**Fixes, any Mac**

1. A side request beside a long live chat (0.2.45, `STRATA_SIDE_REQ_INPLACE`) starts from the decode window's own reset. Upstream clears the
   session's device buffers, which a Mac doesn't run on: the engine ends with "zeroing prefix K/V for side request failed" (#12336), and
   without that error the long chat's state would shape the side request's answer. Now byte-identical to a fresh engine's.
2. The fp16 IQ3_S / IQ3_XXS decoders read a grid row from a table of halves (`Tab16`, units.metal): two table reads and two XORs, the
   same bits. IQ3_S gate/up 2.32 -> 2.04 ms, down 1.44 -> 1.35 ms a 2-token window.

**M1 only, decode** (GPU ms of a 2-token window; 46.0 before any of it)

1. The fp16 path for a resident pack with i-quant experts, whatever the file's name: 46.0 -> 36.5.
2. The i-quant grids in threadgroup memory (`STRATA_METAL_CTAB`): 36.5 -> 35.4.
3. Expert tiles of 8 lanes a row (gate/up 8,1,4, down 8,2,4): 35.4 -> 32.1.
4. fp16 IQ3 experts (`STRATA_METAL_F16_EXPERTS=0`: off): 31.94 -> 31.48.
5. `qsa_attn_l`, the attention scores with 4 threads a cell (`STRATA_METAL_QSA_L=0`: off): 32.15 -> 31.95.
6. Batch windows of one row a sequence on the fp16 path (`STRATA_METAL_F16_ROWS=0`: off), so requests together answer as each alone.
7. `STRATA_KQP_METAL` stays off unless set: 1 GiB more for no speed, one request or four, and the greedy answers move.

**M1 only, prompt**

1. The i-quant experts on 32-row tiles, up to four of an expert a threadgroup with one weight decode (`mm_gu2q` / `mm_down2q`;
   `STRATA_PROMPT_M1_TILES=0`: upstream's, whose newer M1-M4 kernels have no i-quants). The prompts of several requests read in one
   chunk (`pc_chunk_multi`, with `STRATA_KQP_METAL=1`) take them too. A layer's gate/up at 64 rows an expert: IQ3_S 67 -> 50 ms, at 128 rows 95 -> 88.
2. `gdn_scanr_4_8` on every M1 (277 -> 221 ms a 2K-row chunk) and the 260-wide hyper-connection GEMM on 128 x 32 tiles (247 -> 211).

## Settings that help (the run config, not the engine)

- `spec_min_p` 0.5: a draft the drafter is less sure of is not verified (+1-5% decode).
- `STRATA_METAL_DRAFT_VOCAB=.../draft_vocab_latin.bin`: the draft head over 62K of 248K tokens (+2%).
- `STRATA_METAL_PROMPT_CHUNK=4096` with `--prefill 4096`: +4-6% on long prompts, ~2 GiB more.

## Measured and not taken

- 2 drafts (`--spec 3`): slower on prose (a 3-token window 46 ms against 33).
- fp16 dense GEMV tiles, 8-simdgroup expert tiles, wider hyper-connection tiles: faster alone, no gain in a window (it is bound by ~590
  dependent barrier groups; dropping every barrier would give 1.7 ms of 32).
- 64-row expert tiles in the prompt (more padding), a flash-style prompt attention, larger attention blocks: slower.
- `gdn_step8`, the fused GDN input GEMM, constant-memory grids in decode, spinning longer on the command buffer: no gain or slower.

## Checking it

```sh
cmake -S engine/metal -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=<metal-cpp> -DSTRATA_GEOMETRY=q4_lite && ninja -C build
cd build
for dn in IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S; do
  ./moe_mm_parity --quad --gu IQ3_XXS --dn $dn                                        # the prompt's quad tiles
  ./expert_parity --gu IQ3_XXS --dn $dn --ntok 2 --gucfg 8,1,4 --dncfg 8,2,4          # the decode tiles
done
GEMV_F16=1 ./gemv_parity                       # the fp16 decoders
./qsa_select_bench --pos 30000 --T 256         # qsa_score_t against qsa_score, bitwise
STRATA_METAL_KPROF=2 STRATA_METAL_PROFILE=1    # (the engine's environment) a 2-token window by kernel, and the mean times
```
