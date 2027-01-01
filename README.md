# What's new around llama.cpp

Collected every morning by [inbox.py](../master/.github/inbox/inbox.py), and sorted by an agent, for our GTX 1070 Tis and Tesla M60s.
A "skip" says nothing about the work, only that it does nothing for these cards.

## Not sorted yet (65)

- [fork:zcomputerwiz/llama.cpp](https://github.com/zcomputerwiz/llama.cpp) `solokv: select race-free CUDA verifier rotary preparation` (new commits; cuda, tensor split), 8 commits
- [fork:wispoffates/llama.cpp](https://github.com/wispoffates/llama.cpp) `docs: README & SETTINGS note p100-series-v5.76 (b13810, GGML_CUDA_AR_WIRE=3, Nano LP ub>=256; full gate G76)` (new commits; cuda, old cards, tensor split), 4 commits
- [fork:willtejeda/llama.cpp](https://github.com/willtejeda/llama.cpp) `cuda: map a warp to each row of stacked Pascal MLA projections` (new commits; cuda, old cards), 1 commit
- [fork:vladimir-voinea/llama.cpp](https://github.com/vladimir-voinea/llama.cpp) `ggml-cuda: 15G suspended UMA floor + 48K pfx cap + explicit scratch release hook` (new commits; chat cache, cuda, drafts, moe), 47 commits
- [fork:unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) `cuda : the package for GTX 900 and GTX 10 cards builds with the raw tensor copies of the 8-bit product` (new commits; chat cache, cuda, drafts, moe, old cards, rpc), 39 commits
- [fork:thelittlefireman/llama.cpp](https://github.com/thelittlefireman/llama.cpp) `hip: pack Q2_K scales and prescale weights in GCN MMVQ` (new commits; low quants, tensor split), 3 commits
- [fork:theg4sh/llama.cpp](https://github.com/theg4sh/llama.cpp) `cuda: prevent q8_1/mmq_few scratch overlap when n_tokens in (MMVQ_MAX_BATCH_SIZE, 24]` (new commits; cuda, drafts, moe), 3 commits
- [fork:tetherto/qvac-fabric](https://github.com/tetherto/qvac-fabric) `ggml : validate recurrent CPU indices and enforce local-only RPC operations` (new commits; cuda, moe, rpc), 3 commits
- [fork:tc-mb/llama.cpp](https://github.com/tc-mb/llama.cpp) `llama : account for skipped MTP experts stored in LES carriers` (new commits; drafts, moe), 15 commits
- [fork:t-nasu-ai/llama.cpp-igpu](https://github.com/t-nasu-ai/llama.cpp-igpu) `docs: MTP host time per step on Meteor Lake` (new commits; drafts), 5 commits
- [fork:steve71/llama.cpp](https://github.com/steve71/llama.cpp) `ggml-cuda : keep Q8_0 off few-row MMQ on RDNA4` (new commits; cuda), 1 commit
- [fork:rhodium-org/llama.cpp](https://github.com/rhodium-org/llama.cpp) `test-attn-blocks-cuda : the engine's own rounding with a Q8_0 memory; time whole tokens on the card (llama-fork TEST-0020, TEST-0023)` (new commits; cuda), 5 commits
- [fork:neurall/Sparky](https://github.com/neurall/Sparky) `README: the zip has the CUDA files for Linux and Windows` (new commits; cuda, drafts, moe), 12 commits
- [fork:moonsoul38/llama.cpp](https://github.com/moonsoul38/llama.cpp) `ci: sync with upstream, keep snapdragon/release workflows, add CUDA 13.0 build+release [no release]` (new commits; cuda), 1 commit
- [fork:mhndayesh/octaquanta-llama.cpp](https://github.com/mhndayesh/octaquanta-llama.cpp) `fix(cuda): compare physical device id when restoring device in odce8 invalidate_range` (new commits; cuda, low quants), 5 commits
- [fork:mattjax16/llama.cpp](https://github.com/mattjax16/llama.cpp) `llama : optional sliding window for the full-attention layers of a DFlash draft` (new commits; drafts), 1 commit
- [fork:lifeiteng/llama.cpp](https://github.com/lifeiteng/llama.cpp) `fix(cuda): avoid linear conversion fallback when non-contiguous converter is unavailable` (new commits; cuda, moe), 11 commits
- [fork:karachisa/llama.cpp](https://github.com/karachisa/llama.cpp) `mtp: support variable-length step-0 in unified multi-slot M1 unroll (P1-A)` (new commits; drafts), 5 commits
- [fork:jacobslomp-ops/llama.cpp-jetson-moe](https://github.com/jacobslomp-ops/llama.cpp-jetson-moe) `Let experts use the chat memory that is not filled yet` (new commits; moe), 2 commits
- [fork:ilmmatias/llama.cpp](https://github.com/ilmmatias/llama.cpp) `znq: group duplicate RDNA2 MoE routes, vectorize pad/glu, widen CPU MMID to 8` (new commits; moe), 3 commits
- [fork:gozdal/llama.cpp](https://github.com/gozdal/llama.cpp) `server : optionally retain the system prompt checkpoint` (new commits; chat cache), 1 commit
- [fork:galaxy-gateway/llama.cpp](https://github.com/galaxy-gateway/llama.cpp) `llama-fleet: profile-driven multi-shard serving across the Vega rig` (new commits; old cards), 3 commits
- [fork:fletto2/llama.cpp-classifier](https://github.com/fletto2/llama.cpp-classifier) `RMS_NORM backward: contiguous F32 inputs for RMS_NORM_BACK (a permuted gradient aborted the CPU kernel on Gemma 4 LoRA training); CUDA declines a non-contiguous` (new commits; cuda), 4 commits
- [fork:deeplunarexe/llama.cpp-](https://github.com/deeplunarexe/llama.cpp-) `Normalize MoEfied top-k expert weights to sum to n_expert_used` (new commits; moe), 1 commit
- [fork:deadtrickster/llama.cpp](https://github.com/deadtrickster/llama.cpp) `spec: the draft writes its own h rows, so both draft rounds read a device row` (new commits; chat cache, cuda, drafts, moe, tensor split), 49 commits
- [fork:dc740/llama.cpp](https://github.com/dc740/llama.cpp) `cuda: add kvbits attention fallback switch` (new commits; chat cache, cuda, old cards), 15 commits
- [fork:dandm1/llama.cpp](https://github.com/dandm1/llama.cpp) `quant-advisor: single-load calibrate, pooled byte-cap, async MoE prefetch, and clean progress logs` (new commits; cuda, moe), 2 commits
- [fork:cyneck/llama.cpp](https://github.com/cyneck/llama.cpp) `q4lab: add phase I/O metrics and opt-in MoE window admission and hint budgets (P7–P12) [skip ci]` (new commits; moe), 1 commit
- [fork:brasalabs1/llama.cpp](https://github.com/brasalabs1/llama.cpp) `X7: speculative: opt-in bounded recurrent rollback for ngram-simple` (new commits; cuda, drafts), 3 commits
- [fork:anantshri/llama.cpp](https://github.com/anantshri/llama.cpp) `fixup: restore kernel_sigmoid_mul_f32's closing brace (lost in the #36289 MoE-cache union — caught by the brace-balance scan)` (new commits; low quants, moe), 3 commits
- [fork:ThiagoRibas-dev/llama.cpp](https://github.com/ThiagoRibas-dev/llama.cpp) `docs: design server lookahead speculative decoding` (new commits; drafts), 1 commit
- [fork:TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) `docs: clarify optional cache rotation and CUDA FA types` (new commits; chat cache, cuda, drafts, moe, tensor split), 21 commits
- [fork:TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp) `llama : experts that stay in the file load, with scales too (draft)` (new commits; drafts, moe), 1 commit
- [fork:Taotern/llama.cpp](https://github.com/Taotern/llama.cpp) `feat(cuda,tea): FP16 GDN recurrent state + unified TEA scaling (35B: 245.3 tok/s @ B=1, 3,132 tok/s @ B=80, 3,246 tok/s @ B=112)` (new commits; cuda, drafts), 2 commits
- [fork:MikeSim1/llamuse](https://github.com/MikeSim1/llamuse) `muse : guard mmvq.cuh include and cast dst_d for iq1m dispatch` (new commits; cuda, low quants), 5 commits
- [fork:Max9403/llama.cpp](https://github.com/Max9403/llama.cpp) `llama : reuse graph arenas across speculative batch shapes (#2)` (new commits; drafts), 1 commit
- [fork:Lbnf-creator/llama.cpp-gfx906](https://github.com/Lbnf-creator/llama.cpp-gfx906) `docs : iq2_s / iq3_s expert kernels, Qwen4 IQ3_XXS on one card` (new commits; low quants, moe, old cards), 2 commits
- [fork:Largog10/xeonllama.cpp](https://github.com/Largog10/xeonllama.cpp) `xeon-e5 v0.4 : lossless IQ3_XXS/IQ3_S nibble-LUT repack, Q8_0/MXFP4 ncol_f32b, gemm4xN opt` (new commits; low quants), 1 commit
- [fork:HeXis-YS/llama.cpp](https://github.com/HeXis-YS/llama.cpp) `cuda : add Pascal FP32 D=72 F16/F16 flash attention kernel` (new commits; cuda, old cards, tensor split), 3 commits
- [fork:FredrikAV/llama.cpp](https://github.com/FredrikAV/llama.cpp) `server : add --checkpoint-gen-max` (new commits; chat cache), 1 commit
- [fork:CambrianTech/sage](https://github.com/CambrianTech/sage) `Quote restore extents and grow short checkpoint sources into writable persona storage (#253)` (new commits; chat cache), 1 commit
- [fork:Bigshooter/llama.cpp](https://github.com/Bigshooter/llama.cpp) `nemochonk: sm_61 sparse tile attention, layer device map, GDN vectorization, relu_sqr fusion` (new commits; old cards), 1 commit
- [fork:AaronWangTT/llama.cpp](https://github.com/AaronWangTT/llama.cpp) `server : halve checkpoint steps in the final partial prompt block` (new commits; chat cache, moe), 6 commits
- [fork:AMD-Ecosystem/llama.cpp](https://github.com/AMD-Ecosystem/llama.cpp) `server: do not go back to a checkpoint while the prompt is shorter than the sliding window` (new commits; chat cache, cuda), 11 commits
- [fork:708-145/llama.cpp](https://github.com/708-145/llama.cpp) `feat: add support for down ladder formats with Q5_K and IQ1_S types in llama_dna_params` (new commits; low quants), 1 commit
- [fork:1919cc/llama.cpp](https://github.com/1919cc/llama.cpp) `ggml-cpu : optimize ARMv8.7 i8mm/DOTPROD IQ1_S and IQ1_M matmul kernels` (new commits; low quants), 6 commits
- [pr:36325](https://github.com/ggml-org/llama.cpp/pull/36325) `[FIX CI] CUDA: avoid F16 overflow of the flash attention accumulators` (merged; cuda)
- [pr:36363](https://github.com/ggml-org/llama.cpp/pull/36363) `CUDA: vectorize moe_weighted_reduction with 16-byte loads and stores` (new version, 0784e272a, 1 new comment; cuda)
- [pr:36354](https://github.com/ggml-org/llama.cpp/pull/36354) `CUDA : speed up IQ2/IQ3 matrix-vector multiplication` (2 new comments; low quants, cuda)
- [pr:36388](https://github.com/ggml-org/llama.cpp/pull/36388) `cuda : use explicit .shared.b16 addressing for ldmatrix in mma.cuh` (new; cuda)
- [pr:34584](https://github.com/ggml-org/llama.cpp/pull/34584) `HIP: P2P mailbox and peer pull kernel AllReduce` (older, changed; tensor split, cuda)
- [pr:36448](https://github.com/ggml-org/llama.cpp/pull/36448) `ggml : add the Magnitude Elastic types EQ1 to EQ8 (CPU and CUDA)` (new; tensor split, cuda)
- [pr:31156](https://github.com/ggml-org/llama.cpp/pull/31156) `llama : graph arenas per topology, with schedulers that share the compute buffers` (older, changed; tensor split)
- [pr:36387](https://github.com/ggml-org/llama.cpp/pull/36387) `ggml-cuda : use cuBLAS instead of MMQ for large ne11 on sm_86` (new; cuda)
- [pr:35821](https://github.com/ggml-org/llama.cpp/pull/35821) `cuda: add opt-in 2-GPU one-shot BAR1 P2P BF16 AllReduce and configurable NCCL BF16 threshold` (older, changed; tensor split, cuda)
- [pr:36433](https://github.com/ggml-org/llama.cpp/pull/36433) `ggml : add an optional free callback to backend registries` (new; cuda)
- [pr:36431](https://github.com/ggml-org/llama.cpp/pull/36431) `cuda: fix 32-bit overflow of expert offsets in MMVQ and MMQ mul_mat_id` (new; moe, cuda)
- [pr:36409](https://github.com/ggml-org/llama.cpp/pull/36409) `ggml-cuda: avoid sm_89 ldmatrix stale-address race in fattn-mma f16 <128,128,8,8> (ptxas 12.9/13.0 -O3) via -Xptxas -O1 on the instance TU` (new; cuda)
- [issue:36295](https://github.com/ggml-org/llama.cpp/issues/36295) `Misc. bug: Server doesn't detect manually downloaded dspark draft model` (new; drafts)
- [pr:36293](https://github.com/ggml-org/llama.cpp/pull/36293) `ggml-hip : use generic RDNA targets for Windows releases` (new; cuda)
- [pr:36394](https://github.com/ggml-org/llama.cpp/pull/36394) `cuda : add fused single-block radix TOP_K kernel` (new; cuda)
- [pr:36404](https://github.com/ggml-org/llama.cpp/pull/36404) `spec : fall back to JSON-escaped prompt n-grams in tool calls` (new; drafts)
- [pr:36399](https://github.com/ggml-org/llama.cpp/pull/36399) `common : hide standalone draft models from cached model list` (new; drafts)
- [pr:36391](https://github.com/ggml-org/llama.cpp/pull/36391) `common : add --logit-bias-file` (new; old cards)
- [pr:36389](https://github.com/ggml-org/llama.cpp/pull/36389) `CUDA: fix SOFT_MAX for more than 65535 matrices` (new; cuda)

## To try (1)

- [pr:36375](https://github.com/ggml-org/llama.cpp/pull/36375) `server : keep one context checkpoint per min-step span` (new; chat cache)
  **try**: kept checkpoints matter for chats with side branches, ticket 57

## Watched (9)

- [fork:zgiles/llama.cpp](https://github.com/zgiles/llama.cpp) `moe cache: one batched part per layer for each kind of output` (new commits; moe), 1 commit
  **watch**: keeps graphs of the expert cache allocated, still being written
- [fork:centlakestefan/llama.cpp-mi50](https://github.com/centlakestefan/llama.cpp-mi50) `HIP: use the tile FA kernel for a quantized KV cache with a high GQA ratio at decode` (new commits; chat cache), 1 commit
  **watch**: quantized chat cache on Radeons, compare with ours if a card like it comes
- [fork:avivsinai/llama.cpp](https://github.com/avivsinai/llama.cpp) `server: optionally spread checkpoints across a fixed slot budget (#7)` (new commits; chat cache), 1 commit
  **watch**: spreads checkpoints over a fixed number, an alternative to 36375
- [fork:KyleAnthonyShepherd/llama.cpp](https://github.com/KyleAnthonyShepherd/llama.cpp) `llama : size the expert hot store by the card's free VRAM, settle the buffers at load` (new commits; chat cache, cuda, moe), 6 commits
  **watch**: Qwen4 with its chat cache in RAM, reading only the picked rows over the bus: longer chats on fewer cards, on top of a large rewrite of its own
- [fork:AlexSkellington/llama.cpp-pascal](https://github.com/AlexSkellington/llama.cpp-pascal) `Remove local zero buffer and stream fragments in Pascal LPT attention` (new commits; low quants, old cards), 16 commits
  **watch**: many small changes to Pascal kernels, partly reverted again and without speeds
- [pr:36265](https://github.com/ggml-org/llama.cpp/pull/36265) `cuda : use a sliding window in the fused SSM convolution` (new; cuda)
  **watch**: faster short convolutions for recurrent layers, measured only on an H800
- [pr:36378](https://github.com/ggml-org/llama.cpp/pull/36378) `kv-cache : add --cache-type-k-indexer (-ctki) for sparse attention indexers` (new; chat cache)
  **watch**: a smaller cache for the indexer of sparse attention, of use if it comes to Qwen4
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
