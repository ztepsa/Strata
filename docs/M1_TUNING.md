# Qwen4-35B-A3B on an M1 Pro (Metal, `q4_lite`): what was measured and changed

Machine: MacBook Pro M1 Pro (10-core CPU, 16-core GPU, MTLGPUFamilyApple7), 32 GB, macOS 27, Metal cap raised to
29,696 MiB (`sudo sysctl iogpu.wired_limit_mb=29696`). Model: ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF of Qwen4-35B-A3B
(shard 1 15.5 GB; shard 2 = the n-gram table), Strata's MTP draft layer (`Qwen4-35B-A3B-MTP.strata`, Dec 7 head),
`--spec 2`, 64K context, one slot, text only. Base: release 0.2.29 / engine 0.1.77 (`c6957016d`).

Measured with a local benchmark harness (an xbench-style speed test: streaming wall clock, cold prompts) and, for single
changes, the engine's own `STRATA_METAL_PROFILE=1` mean GPU time per 2-token decode window.

## Results

| | Short decode | Decode at ~63K | Cold prefill (63K) | Needles |
|---|---:|---:|---:|---|
| released engine 0.1.77 (GSQ not offered; with the kernels below, streaming) | 30.0 tok/s | 29.2 | 253 tok/s | 3/3 |
| **this branch** | **45.2** | **42.0** | **270** | 3/3 |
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
     46.0 -> 36.5 ms; M1 GPUs do half arithmetic at twice the float rate;
   - `CTAB` off (the i-quant grids copied to threadgroup memory): 36.5 -> 35.4 ms;
   - i-quant expert tiles: gate/up `8,1,4` (32,1,4 34.99 ms; 16,1,4 32.84; 32,2,4 52.55; 8,2,4 52.00), down `8,2,4`.
5. **fp16 IQ3_S / IQ3_XXS experts** (`moe_gu16` / `moe_down16`), per kernel, opt-in `STRATA_METAL_F16_EXPERTS=1`:
   ~0.4 ms of 33 (the i-quant decode bounds these kernels, not the products).

## Measured and not taken

- `--spec 3` (2 drafts): 31.8 / 49.7 / 35.4 tok/s prose / code / list against 39.9 / 49.1 / 43.2 for `--spec 2`
  (a 3-token window 46.3 ms against 33.3; two draft rounds 5.4 ms against 2.9).
- `STRATA_METAL_GEMV_NR=2` (no change), `STRATA_METAL_HCLD=1` (43.3 ms, worse, as on the M5 Max).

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
