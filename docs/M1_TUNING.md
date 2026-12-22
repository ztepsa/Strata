# Qwen4-35B-A3B on an M1 (Metal, `q4_lite`): what this branch adds to upstream

This branch is upstream Strata plus what an M1 needs to run ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF of Qwen4-35B-A3B (and SC117's abliterated
copy) well. Machine: MacBook Pro M1 Pro (16-core GPU, `MTLGPUFamilyApple7`), 32 GB. Everything under "M1 only" is chosen by the
GPU family (`g_apple7`, or the device name for the prompt tiles): other Macs run upstream's kernels.

Upstream has the rest since 0.2.37: the IQ2_XXS / IQ2_XS / IQ2_S down experts (#9297), the resident window's give-back (#9299), and
#9260's M1-M4 decode and prompt kernels.

## Results

M1 Pro, the uncensored IQ3_XXS file, 64K context, `--spec 2`, greedy (2026-12-22). "Before" is this fork on 0.2.35.

| | before (0.2.35) | this branch (0.2.38) | upstream 0.2.38's kernels for the changed parts |
|---|---:|---:|---|
| short decode, tok/s | 45.9-46.5 | 46.6-47.2 | 42.7-43.2 without `GEMV_DECODE_ONCE` |
| 12K prompt, tok/s | 453 | 455 | |
| decode after it, tok/s | 52.6 | 53.1 | |
| 5 codes in a 12K prompt | 5/5 | 5/5 | 0/5 reported past 2,051 tokens (#10834) |
| 4 requests at once, tok/s each | 16.0-17.3 | 15.9-17.3 | |
| engine's footprint, GiB | 9.5 | 7.5 | 8.5 with `STRATA_KQP_METAL=1` |

The greedy answers are byte-identical to "before", alone and four at once.

## Changes

**Fixes, any Mac**

1. `qsa_score_t` read the FP16 pooled keys as FP32: wrong cells, so wrong answers, past 2,051 tokens (upstream PRs #10751, #10834).
2. The 12-token lookup window became the default on Metal with `STRATA_KQP_METAL`, but the default build holds 8 rows
   (`STRATA_WINDOW_MAX_T`): the engine ended on the first request with "window size out of range". Metal keeps lookup windows off by
   default, and `--lookup-max-t` is clamped to the build's rows.
3. The core carved K/V pools and pooled rows at `--max-context` for every session, and nothing reads them: the window keeps its own and
   binds the sessions to them. `qsa_set_kv_external` carves neither (~22 KB a token and sequence; 64K: 1.3 GiB).
   `STRATA_METAL_CORE_KV=1` carves them. The batch slots' states are bound too, so a parked slot saves its real K/V.
4. The drafter's prompt rows only for the prompt's last draft window (its layer attends to 2,051 cells).
   `STRATA_METAL_MTP_PREFILL_ALL=1`: every row.
5. The fp16 IQ3_S / IQ3_XXS decoders read a grid row from a table of halves (`Tab16`, units.metal): two table reads and two XORs, the
   same bits. IQ3_S gate/up 2.32 -> 2.04 ms, down 1.44 -> 1.35 ms a 2-token window.
6. A model stays resident with 8 GiB beside it (was 12, sized before the give-back).

**M1 only, decode** (GPU ms of a 2-token window; 46.0 before any of it)

1. The fp16 path for a resident pack with i-quant experts, whatever the file's name: 46.0 -> 36.5.
2. The i-quant grids in threadgroup memory (`STRATA_METAL_CTAB`): 36.5 -> 35.4.
3. Expert tiles of 8 lanes a row (gate/up 8,1,4, down 8,2,4): 35.4 -> 32.1.
4. fp16 IQ3 experts (`STRATA_METAL_F16_EXPERTS=0`: off): 31.94 -> 31.48.
5. `qsa_attn_l`, the attention scores with 4 threads a cell (`STRATA_METAL_QSA_L=0`: off): 32.15 -> 31.95.
6. `GEMV_DECODE_ONCE`: a window of 2+ tokens decodes a dense weight unit once. Upstream's per-token forms (0.2.37) cost an M1 3.5 ms a
   2-token window (31.8 -> 35.4) and doubled the 4-token windows short prompts run in (64 -> 117).
7. Batch windows of one row a sequence on the fp16 path (`STRATA_METAL_F16_ROWS=0`: off), so requests together answer as each alone.
8. `STRATA_KQP_METAL` stays off unless set: 1 GiB more for no speed, one request or four, and the greedy answers move.

**M1 only, prompt**

1. The i-quant experts on 32-row tiles, up to four of an expert a threadgroup with one weight decode (`mm_gu2q` / `mm_down2q`;
   `STRATA_PROMPT_M1_TILES=0`: upstream's). A layer's gate/up at 64 rows an expert: IQ3_S 67 -> 50 ms, at 128 rows 95 -> 88.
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
