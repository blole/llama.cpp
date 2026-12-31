# What's new around llama.cpp

Collected every morning by [inbox.py](../master/.github/inbox/inbox.py), and sorted by an agent, for our GTX 1070 Tis and Tesla M60s.
A "skip" says nothing about the work, only that it does nothing for these cards.

## Not sorted yet (1)

- [fork:tc-mb/llama.cpp](https://github.com/tc-mb/llama.cpp) `bench : isolate one folded expert layer and check legacy tensor bindings` (new commits; moe), 1 commit

## To try (2)

- [pr:36375](https://github.com/ggml-org/llama.cpp/pull/36375) `server : keep one context checkpoint per min-step span` (new; chat cache)
  **try**: kept checkpoints matter for chats with side branches, ticket 57
- [pr:36363](https://github.com/ggml-org/llama.cpp/pull/36363) `CUDA: vectorize moe_weighted_reduction with 16-byte loads and stores` (new; cuda)
  **try**: reading prompts of mixture-of-experts models, ticket 58

## Watched (18)

- [fork:zgiles/llama.cpp](https://github.com/zgiles/llama.cpp) `moe cache: one batched part per layer for each kind of output` (new commits; moe), 1 commit
  **watch**: keeps graphs of the expert cache allocated, still being written
- [fork:zcomputerwiz/llama.cpp](https://github.com/zcomputerwiz/llama.cpp) `solokv: prepack CUDA tiled score queries once` (new commits; cuda, tensor split), 5 commits
  **watch**: its own sparse chat cache, with a fix for split mode tensor in it
- [fork:unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) `cuda : the pinned copy of a chat comes before the checks for a pinned CPU span` (new commits; cuda), 5 commits
  **watch**: saving and restoring chats through a small pinned buffer, may speed up our chats on disk
- [fork:fletto2/llama.cpp-classifier](https://github.com/fletto2/llama.cpp-classifier) `README: context compaction, training profiler, LoRA-train limits, trellis CUDA switches, Kepler/Pascal switches, P100 fusion, K80 build scripts` (new commits; cuda, drafts, low quants, old cards), 3 commits
  **watch**: dense models' prompts through MMQ below sm_61, behind a switch and without numbers for Maxwell yet
- [fork:centlakestefan/llama.cpp-mi50](https://github.com/centlakestefan/llama.cpp-mi50) `HIP: use the tile FA kernel for a quantized KV cache with a high GQA ratio at decode` (new commits; chat cache), 1 commit
  **watch**: quantized chat cache on Radeons, compare with ours if a card like it comes
- [fork:avivsinai/llama.cpp](https://github.com/avivsinai/llama.cpp) `server: optionally spread checkpoints across a fixed slot budget (#7)` (new commits; chat cache), 1 commit
  **watch**: spreads checkpoints over a fixed number, an alternative to 36375
- [fork:TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp) `draft graphs : restore the rows of a Hadamard-latent token table` (new commits; chat cache, drafts), 3 commits
  **watch**: checkpoints of models with a sliding window
- [fork:Max9403/llama.cpp](https://github.com/Max9403/llama.cpp) `moe : improve CPU and CUDA expert cache sharing (#1)` (new commits; cuda, moe), 1 commit
  **watch**: overlaps the CPU's experts with cache fills, in one commit of over 1000 lines
- [fork:Lbnf-creator/llama.cpp-gfx906](https://github.com/Lbnf-creator/llama.cpp-gfx906) `docs : measurements for the expert selection and gate/up kernels` (new commits; cuda, moe, old cards), 5 commits
  **watch**: faster expert selection for older Radeons, the MI25's kind
- [fork:KyleAnthonyShepherd/llama.cpp](https://github.com/KyleAnthonyShepherd/llama.cpp) `llama : size the expert hot store by the card's free VRAM, settle the buffers at load` (new commits; chat cache, cuda, moe), 6 commits
  **watch**: Qwen4 with its chat cache in RAM, reading only the picked rows over the bus: longer chats on fewer cards, on top of a large rewrite of its own
- [fork:HeXis-YS/llama.cpp](https://github.com/HeXis-YS/llama.cpp) `cuda : step row pointers directly in Pascal Q8_0 MMQ tile loader` (new commits; cuda, old cards), 2 commits
  **watch**: 1 % for Q8_0 and 5 to 7 % for bf16 chat caches with heads of 512 on Pascal; we use neither
- [fork:AlexSkellington/llama.cpp-pascal](https://github.com/AlexSkellington/llama.cpp-pascal) `Remove local zero buffer and stream fragments in Pascal LPT attention` (new commits; low quants, old cards), 16 commits
  **watch**: many small changes to Pascal kernels, partly reverted again and without speeds
- [pr:36325](https://github.com/ggml-org/llama.cpp/pull/36325) `[FIX CI] CUDA: avoid F16 overflow of the flash attention accumulators` (new; cuda)
  **watch**: overflow of the fp16 sums in flash attention; our 1070 Ti kernels are their own, so check when it is merged
- [pr:36265](https://github.com/ggml-org/llama.cpp/pull/36265) `cuda : use a sliding window in the fused SSM convolution` (new; cuda)
  **watch**: faster short convolutions for recurrent layers, measured only on an H800
- [pr:36378](https://github.com/ggml-org/llama.cpp/pull/36378) `kv-cache : add --cache-type-k-indexer (-ctki) for sparse attention indexers` (new; chat cache)
  **watch**: a smaller cache for the indexer of sparse attention, of use if it comes to Qwen4
- [pr:36354](https://github.com/ggml-org/llama.cpp/pull/36354) `CUDA : speed up IQ2/IQ3 matrix-vector multiplication` (new; low quants, cuda)
  **watch**: faster IQ2 and IQ3 at one token by plain arithmetic, may help Pascal too; none of our models use these now
- [pr:36282](https://github.com/ggml-org/llama.cpp/pull/36282) `nemochonk : add opt-in early MoE routing for in-graph cache fill overlap` (new; moe)
  **watch**: NemoChonk routes its experts earlier so that the cache fills meanwhile; measured once per setup so far
- [pr:36337](https://github.com/ggml-org/llama.cpp/pull/36337) `CUDA: add FP32/FP16/BF16 support to MMQ` (new; old cards, cuda)
  **watch**: a base for faster fp16 and bf16 experts, still being tuned

## Skipped in the last two weeks

### 2026-12-31

- [pr:36327](https://github.com/ggml-org/llama.cpp/pull/36327) `CUDA: MXFP6_E2M3 support with a matrix-vector kernel for decode` (new; old cards, cuda)
  **skip**: a new quant that none of our models have
- [issue:24055](https://github.com/ggml-org/llama.cpp/issues/24055) `Misc. bug: Context checkpoints always invalidated on hybrid/recurrent models` (older, changed; old cards, tensor split, chat cache)
  **skip**: an old report about one build
- [pr:36331](https://github.com/ggml-org/llama.cpp/pull/36331) `CUDA: few-row MMQ for IQ2_XXS, IQ2_XS, IQ2_S, and IQ3_XXS` (new; low quants, cuda)
  **skip**: needs tensor cores
- [pr:36335](https://github.com/ggml-org/llama.cpp/pull/36335) `ggml-hip: correct free VRAM on Windows using adapter-wide resident bytes` (new; cuda)
  **skip**: Windows and Radeon
- [pr:36299](https://github.com/ggml-org/llama.cpp/pull/36299) `llama : restore the scheduler reservation after media embedding batches` (new; tensor split)
  **skip**: only after an image in split mode tensor, and none of our models take images
- [issue:36342](https://github.com/ggml-org/llama.cpp/issues/36342) `Misc. bug: MoE cache timing reveals which known reply is sent` (new; moe)
  **skip**: about listening in on the network, ours is at home
- [pr:36346](https://github.com/ggml-org/llama.cpp/pull/36346) `cuda : fail configure when libcudart does not match the CUDA Toolkit version` (new; cuda)
  **skip**: a check at build time
- [pr:36341](https://github.com/ggml-org/llama.cpp/pull/36341) `CUDA : avoid CPU fallback for non-contiguous I16 CPY` (new; cuda)
  **skip**: an op that our models don't use
- [issue:34117](https://github.com/ggml-org/llama.cpp/issues/34117) `Qwen4's embedded MTP drafter is silently discarded on builds before b13077 — no indication a ~56% decode gain is in the file` (older, changed; old cards, drafts)
  **skip**: about builds without draft-mtp, ours has it
- [pr:36355](https://github.com/ggml-org/llama.cpp/pull/36355) `llama,ggml: add PQ2_0M/PQ1_0/PTQ1_G quant types for small MoE models` (new; moe)
  **skip**: for CPUs
- [pr:36369](https://github.com/ggml-org/llama.cpp/pull/36369) `CUDA: multiply the Q8_1 tile scales in FP32 without MMA` (new; old cards, cuda)
  **skip**: a K-quant precision fix for cards with fast fp16 but no tensor cores; ours already multiply in fp32
- [pr:36345](https://github.com/ggml-org/llama.cpp/pull/36345) `speculative: allow DFly2 with a quantized KV cache and an mmproj` (new; drafts, chat cache)
  **skip**: another kind of draft
- [issue:28777](https://github.com/ggml-org/llama.cpp/issues/28777) `DFlash2 + --split-mode tensor: GGML_ASSERT crash in ggml-backend-meta.cpp (works fine with --split-mode layer)` (older, changed; tensor split, drafts)
  **skip**: solved for us by 35579, which we carry
- [pr:36372](https://github.com/ggml-org/llama.cpp/pull/36372) `dflash : pick DFlash2 candidates on the CPU when the lm_head is split` (new; tensor split, drafts)
  **skip**: we carry the general solution, 35579
- [issue:36351](https://github.com/ggml-org/llama.cpp/issues/36351) `Misc. bug: server erases all context checkpoints between the oldest one and the last checkpoint-min-step tokens` (new; chat cache)
  **skip**: the pull request that fixes it is on the list
- [pr:36336](https://github.com/ggml-org/llama.cpp/pull/36336) `common : leave RAM for the prompt cache when fitting a MoE cache on integrated GPUs` (new; moe, chat cache)
  **skip**: integrated GPUs
- [issue:36376](https://github.com/ggml-org/llama.cpp/issues/36376) `GPT-OSS midnight prompt-cache problem` (new; chat cache)
  **skip**: the date in a chat template
- [pr:33479](https://github.com/ggml-org/llama.cpp/pull/33479) `llama : support MoE cache with tensor parallelism` (closed; we carry it)
  **skip**: closed; our own version stays
- [fork:AMD-Ecosystem/llama.cpp](https://github.com/AMD-Ecosystem/llama.cpp) `server: opt in to single-image mixed prefill on Qwen3.5 MoE and Gemma 3` (new commits; moe), 1 commit
  **skip**: pictures
- [fork:Johnyyd/llama.cpp](https://github.com/Johnyyd/llama.cpp) `add: rpc connection between multi Android devices, run a small LLM (upto 12GB RAM)` (new commits; rpc), 1 commit
  **mute**: RPC between Android phones
- [fork:ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `axera(qwen36): add NP=16 (batch16/16x4/16x8), 8x8 DFlash2 tiering, /dev/nvme_cmm cold-start opt, and prompt_load safety` (new commits; drafts, moe), 6 commits
  **mute**: another make of accelerator
- [fork:cwh6795/llama.cpp-m1max](https://github.com/cwh6795/llama.cpp-m1max) `server: clear idle slots of a full KV cache in the order used for new requests` (new commits; chat cache), 2 commits
  **skip**: idle slots with pictures, on Apple
- [fork:cyneck/llama.cpp](https://github.com/cyneck/llama.cpp) `moe: add opt-in Qwen4 cache telemetry, host cost selection and SATA experiments [skip ci]` (new commits; moe), 1 commit
  **skip**: experiments with SATA disks
- [fork:dashline/llama.cpp](https://github.com/dashline/llama.cpp) `HIP: declare MMVQ grid stall pad before MoE launch` (new commits; moe), 1 commit
  **skip**: Radeon only
- [fork:deadtrickster/llama.cpp](https://github.com/deadtrickster/llama.cpp) `tests: the checkpoint registry test names the eviction before the retained-count precondition` (new commits; chat cache), 2 commits
  **skip**: tests only
- [fork:gabepsilva/llama.cpp](https://github.com/gabepsilva/llama.cpp) `dflash2: fuse grouped causal conv into GGML_OP_DFLASH2_CONV` (new commits; drafts), 2 commits
  **skip**: faster DFlash2 drafts, which none of our models use
- [fork:ganzuul/llama.cpp](https://github.com/ganzuul/llama.cpp) `fitq : integrate FITQ quantization, moe-cache, and mmap GGUF export` (new commits; moe), 1 commit
  **skip**: its own quant format
- [fork:leinad-sch/llama.cpp](https://github.com/leinad-sch/llama.cpp) `ggml-cuda : run sm70 chunk kernel only on float source` (new commits; cuda), 1 commit
  **skip**: Volta only
- [fork:matsutitech3/llama.cpp](https://github.com/matsutitech3/llama.cpp) `a64fx: queue the last accuracy tests (a025, a026), the Mistral launcher with cards (p113), fetch the DFlash-2 drafter` (new commits; drafts, low quants), 13 commits
  **mute**: A64FX processors
- [fork:mvermeulen/llama.cpp](https://github.com/mvermeulen/llama.cpp) `scripts : add the Inkling-2-Mini DFlash2 draft tip to the Ryzen AI build scripts` (new commits; drafts), 1 commit
  **skip**: build scripts
- [fork:neurall/Sparky](https://github.com/neurall/Sparky) `Revert "Dense models: say that llama.cpp ran without a draft model, its speeds with one in the history"` (new commits; drafts, moe), 3 commits
  **skip**: an app around llama.cpp
- [fork:sonicrules1234/llama.cpp](https://github.com/sonicrules1234/llama.cpp) `cuda : vectorize gated delta net backward inner loops` (new commits; cuda), 1 commit
  **skip**: a training loop
- [fork:tc-mb/llama.cpp](https://github.com/tc-mb/llama.cpp) `bench : check full standard GGUF with and without the upstream expert cache` (new commits; moe), 2 commits
  **skip**: its own expert format
- [fork:tonyw/llama.cpp](https://github.com/tonyw/llama.cpp) `qwen4exp: improve DFlash2 handoff and context tuning` (new commits; drafts), 2 commits
  **skip**: DFlash2 for Qwen4, which we run with n-gram drafts
