# What's new around llama.cpp

Collected every morning by [inbox.py](../master/.github/inbox/inbox.py), and sorted by an agent, for our GTX 1070 Tis and Tesla M60s.
A "skip" says nothing about the work, only that it does nothing for these cards.

## Not sorted yet (54)

- [fork:zgiles/llama.cpp](https://github.com/zgiles/llama.cpp) `moe cache: one batched part per layer for each kind of output` (new commits; moe), 1 commit
- [fork:zcomputerwiz/llama.cpp](https://github.com/zcomputerwiz/llama.cpp) `solokv: prepack CUDA tiled score queries once` (new commits; cuda, tensor split), 5 commits
- [fork:unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) `cuda : the pinned copy of a chat comes before the checks for a pinned CPU span` (new commits; cuda), 5 commits
- [fork:tonyw/llama.cpp](https://github.com/tonyw/llama.cpp) `qwen4exp: improve DFlash2 handoff and context tuning` (new commits; drafts), 2 commits
- [fork:tc-mb/llama.cpp](https://github.com/tc-mb/llama.cpp) `bench : check full standard GGUF with and without the upstream expert cache` (new commits; moe), 2 commits
- [fork:sonicrules1234/llama.cpp](https://github.com/sonicrules1234/llama.cpp) `cuda : vectorize gated delta net backward inner loops` (new commits; cuda), 1 commit
- [fork:neurall/Sparky](https://github.com/neurall/Sparky) `Revert "Dense models: say that llama.cpp ran without a draft model, its speeds with one in the history"` (new commits; drafts, moe), 3 commits
- [fork:mvermeulen/llama.cpp](https://github.com/mvermeulen/llama.cpp) `scripts : add the Inkling-2-Mini DFlash2 draft tip to the Ryzen AI build scripts` (new commits; drafts), 1 commit
- [fork:matsutitech3/llama.cpp](https://github.com/matsutitech3/llama.cpp) `a64fx: queue the last accuracy tests (a025, a026), the Mistral launcher with cards (p113), fetch the DFlash-2 drafter` (new commits; drafts, low quants), 13 commits
- [fork:leinad-sch/llama.cpp](https://github.com/leinad-sch/llama.cpp) `ggml-cuda : run sm70 chunk kernel only on float source` (new commits; cuda), 1 commit
- [fork:ganzuul/llama.cpp](https://github.com/ganzuul/llama.cpp) `fitq : integrate FITQ quantization, moe-cache, and mmap GGUF export` (new commits; moe), 1 commit
- [fork:gabepsilva/llama.cpp](https://github.com/gabepsilva/llama.cpp) `dflash2: fuse grouped causal conv into GGML_OP_DFLASH2_CONV` (new commits; drafts), 2 commits
- [fork:fletto2/llama.cpp-classifier](https://github.com/fletto2/llama.cpp-classifier) `README: context compaction, training profiler, LoRA-train limits, trellis CUDA switches, Kepler/Pascal switches, P100 fusion, K80 build scripts` (new commits; cuda, drafts, low quants, old cards), 3 commits
- [fork:deadtrickster/llama.cpp](https://github.com/deadtrickster/llama.cpp) `tests: the checkpoint registry test names the eviction before the retained-count precondition` (new commits; chat cache), 2 commits
- [fork:dashline/llama.cpp](https://github.com/dashline/llama.cpp) `HIP: declare MMVQ grid stall pad before MoE launch` (new commits; moe), 1 commit
- [fork:cyneck/llama.cpp](https://github.com/cyneck/llama.cpp) `moe: add opt-in Qwen4 cache telemetry, host cost selection and SATA experiments [skip ci]` (new commits; moe), 1 commit
- [fork:cwh6795/llama.cpp-m1max](https://github.com/cwh6795/llama.cpp-m1max) `server: clear idle slots of a full KV cache in the order used for new requests` (new commits; chat cache), 2 commits
- [fork:centlakestefan/llama.cpp-mi50](https://github.com/centlakestefan/llama.cpp-mi50) `HIP: use the tile FA kernel for a quantized KV cache with a high GQA ratio at decode` (new commits; chat cache), 1 commit
- [fork:avivsinai/llama.cpp](https://github.com/avivsinai/llama.cpp) `server: optionally spread checkpoints across a fixed slot budget (#7)` (new commits; chat cache), 1 commit
- [fork:ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `axera(qwen36): add NP=16 (batch16/16x4/16x8), 8x8 DFlash2 tiering, /dev/nvme_cmm cold-start opt, and prompt_load safety` (new commits; drafts, moe), 6 commits
- [fork:TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp) `draft graphs : restore the rows of a Hadamard-latent token table` (new commits; chat cache, drafts), 3 commits
- [fork:Max9403/llama.cpp](https://github.com/Max9403/llama.cpp) `moe : improve CPU and CUDA expert cache sharing (#1)` (new commits; cuda, moe), 1 commit
- [fork:Lbnf-creator/llama.cpp-gfx906](https://github.com/Lbnf-creator/llama.cpp-gfx906) `docs : measurements for the expert selection and gate/up kernels` (new commits; cuda, moe, old cards), 5 commits
- [fork:KyleAnthonyShepherd/llama.cpp](https://github.com/KyleAnthonyShepherd/llama.cpp) `llama : size the expert hot store by the card's free VRAM, settle the buffers at load` (new commits; chat cache, cuda, moe), 6 commits
- [fork:Johnyyd/llama.cpp](https://github.com/Johnyyd/llama.cpp) `add: rpc connection between multi Android devices, run a small LLM (upto 12GB RAM)` (new commits; rpc), 1 commit
- [fork:HeXis-YS/llama.cpp](https://github.com/HeXis-YS/llama.cpp) `cuda : step row pointers directly in Pascal Q8_0 MMQ tile loader` (new commits; cuda, old cards), 2 commits
- [fork:AlexSkellington/llama.cpp-pascal](https://github.com/AlexSkellington/llama.cpp-pascal) `Remove local zero buffer and stream fragments in Pascal LPT attention` (new commits; low quants, old cards), 16 commits
- [fork:AMD-Ecosystem/llama.cpp](https://github.com/AMD-Ecosystem/llama.cpp) `server: opt in to single-image mixed prefill on Qwen3.5 MoE and Gemma 3` (new commits; moe), 1 commit
- [pr:33479](https://github.com/ggml-org/llama.cpp/pull/33479) `llama : support MoE cache with tensor parallelism` (closed; we carry it)
- [pr:36325](https://github.com/ggml-org/llama.cpp/pull/36325) `[FIX CI] CUDA: avoid F16 overflow of the flash attention accumulators` (new; cuda)
- [pr:36265](https://github.com/ggml-org/llama.cpp/pull/36265) `cuda : use a sliding window in the fused SSM convolution` (new; cuda)
- [pr:36378](https://github.com/ggml-org/llama.cpp/pull/36378) `kv-cache : add --cache-type-k-indexer (-ctki) for sparse attention indexers` (new; chat cache)
- [issue:36376](https://github.com/ggml-org/llama.cpp/issues/36376) `GPT-OSS midnight prompt-cache problem` (new; chat cache)
- [pr:36375](https://github.com/ggml-org/llama.cpp/pull/36375) `server : keep one context checkpoint per min-step span` (new; chat cache)
- [pr:36336](https://github.com/ggml-org/llama.cpp/pull/36336) `common : leave RAM for the prompt cache when fitting a MoE cache on integrated GPUs` (new; moe, chat cache)
- [issue:36351](https://github.com/ggml-org/llama.cpp/issues/36351) `Misc. bug: server erases all context checkpoints between the oldest one and the last checkpoint-min-step tokens` (new; chat cache)
- [pr:36372](https://github.com/ggml-org/llama.cpp/pull/36372) `dflash : pick DFlash2 candidates on the CPU when the lm_head is split` (new; tensor split, drafts)
- [issue:28777](https://github.com/ggml-org/llama.cpp/issues/28777) `DFlash2 + --split-mode tensor: GGML_ASSERT crash in ggml-backend-meta.cpp (works fine with --split-mode layer)` (older, changed; tensor split, drafts)
- [pr:36363](https://github.com/ggml-org/llama.cpp/pull/36363) `CUDA: vectorize moe_weighted_reduction with 16-byte loads and stores` (new; cuda)
- [pr:36354](https://github.com/ggml-org/llama.cpp/pull/36354) `CUDA : speed up IQ2/IQ3 matrix-vector multiplication` (new; low quants, cuda)
- [pr:36345](https://github.com/ggml-org/llama.cpp/pull/36345) `speculative: allow DFly2 with a quantized KV cache and an mmproj` (new; drafts, chat cache)
- [pr:36369](https://github.com/ggml-org/llama.cpp/pull/36369) `CUDA: multiply the Q8_1 tile scales in FP32 without MMA` (new; old cards, cuda)
- [pr:36355](https://github.com/ggml-org/llama.cpp/pull/36355) `llama,ggml: add PQ2_0M/PQ1_0/PTQ1_G quant types for small MoE models` (new; moe)
- [issue:34117](https://github.com/ggml-org/llama.cpp/issues/34117) `Qwen4's embedded MTP drafter is silently discarded on builds before b13077 — no indication a ~56% decode gain is in the file` (older, changed; old cards, drafts)
- [pr:36341](https://github.com/ggml-org/llama.cpp/pull/36341) `CUDA : avoid CPU fallback for non-contiguous I16 CPY` (new; cuda)
- [pr:36346](https://github.com/ggml-org/llama.cpp/pull/36346) `cuda : fail configure when libcudart does not match the CUDA Toolkit version` (new; cuda)
- [issue:36342](https://github.com/ggml-org/llama.cpp/issues/36342) `Misc. bug: MoE cache timing reveals which known reply is sent` (new; moe)
- [pr:36282](https://github.com/ggml-org/llama.cpp/pull/36282) `nemochonk : add opt-in early MoE routing for in-graph cache fill overlap` (new; moe)
- [pr:36337](https://github.com/ggml-org/llama.cpp/pull/36337) `CUDA: add FP32/FP16/BF16 support to MMQ` (new; old cards, cuda)
- [pr:36299](https://github.com/ggml-org/llama.cpp/pull/36299) `llama : restore the scheduler reservation after media embedding batches` (new; tensor split)
- [pr:36335](https://github.com/ggml-org/llama.cpp/pull/36335) `ggml-hip: correct free VRAM on Windows using adapter-wide resident bytes` (new; cuda)
- [pr:36331](https://github.com/ggml-org/llama.cpp/pull/36331) `CUDA: few-row MMQ for IQ2_XXS, IQ2_XS, IQ2_S, and IQ3_XXS` (new; low quants, cuda)
- [issue:24055](https://github.com/ggml-org/llama.cpp/issues/24055) `Misc. bug: Context checkpoints always invalidated on hybrid/recurrent models` (older, changed; old cards, tensor split, chat cache)
- [pr:36327](https://github.com/ggml-org/llama.cpp/pull/36327) `CUDA: MXFP6_E2M3 support with a matrix-vector kernel for decode` (new; old cards, cuda)

## To try (0)


## Watched (0)


## Skipped in the last two weeks
