# What's new around llama.cpp

Collected every morning by [inbox.py](../master/.github/inbox/inbox.py), and sorted by an agent, for our GTX 1070 Tis and Tesla M60s.
A "skip" says nothing about the work, only that it does nothing for these cards.

## Not sorted yet (0)


## To try (4)

- [fork:HeXis-YS/llama.cpp](https://github.com/HeXis-YS/llama.cpp) `cuda : add Pascal FP32 D=72 F16/F16 flash attention kernel` (new commits; cuda, old cards, tensor split), 3 commits
  **try**: copies both ways at once in the sums between two Pascal cards, ticket 76
- [pr:36375](https://github.com/ggml-org/llama.cpp/pull/36375) `server : keep one context checkpoint per min-step span` (new; chat cache)
  **try**: kept checkpoints matter for chats with side branches, ticket 57
- [pr:36363](https://github.com/ggml-org/llama.cpp/pull/36363) `CUDA: vectorize moe_weighted_reduction with 16-byte loads and stores` (new version, 0784e272a, 1 new comment; cuda)
  **try**: still to be measured, ticket 58; the new version changes nothing about why
- [pr:36354](https://github.com/ggml-org/llama.cpp/pull/36354) `CUDA : speed up IQ2/IQ3 matrix-vector multiplication` (2 new comments; low quants, cuda)
  **try**: cheaper signs for IQ2 and IQ3 with the same result, and NemoChonk is IQ2_XS, ticket 77

## Watched (25)

- [fork:wispoffates/llama.cpp](https://github.com/wispoffates/llama.cpp) `docs: README & SETTINGS note p100-series-v5.76 (b13810, GGML_CUDA_AR_WIRE=3, Nano LP ub>=256; full gate G76)` (new commits; cuda, old cards, tensor split), 4 commits
  **watch**: sums in 8 bits between two P100s, with a scale that fits outliers better than ours may; off by default, no speeds in the commit
- [fork:willtejeda/llama.cpp](https://github.com/willtejeda/llama.cpp) `cuda: map a warp to each row of stacked Pascal MLA projections` (new commits; cuda, old cards), 1 commit
  **watch**: faster small products on Pascal for attention like DeepSeek's, measured only as a part of a step
- [fork:thelittlefireman/llama.cpp](https://github.com/thelittlefireman/llama.cpp) `hip: pack Q2_K scales and prescale weights in GCN MMVQ` (new commits; low quants, tensor split), 3 commits
  **watch**: picks the next word on the cards in split mode tensor too, which could save time between steps; the rest is for Radeon
- [fork:jacobslomp-ops/llama.cpp-jetson-moe](https://github.com/jacobslomp-ops/llama.cpp-jetson-moe) `Let experts use the chat memory that is not filled yet` (new commits; moe), 2 commits
  **watch**: experts from an SSD, and in the chat cache's memory while that is empty; of use for models larger than our RAM
- [fork:gozdal/llama.cpp](https://github.com/gozdal/llama.cpp) `server : optionally retain the system prompt checkpoint` (new commits; chat cache), 1 commit
  **watch**: keeps the checkpoint after the system prompt, so a new chat needn't read that again; noted in ticket 57
- [fork:dc740/llama.cpp](https://github.com/dc740/llama.cpp) `cuda: add kvbits attention fallback switch` (new commits; chat cache, cuda, old cards), 15 commits
  **watch**: attention on a chat cache of a few bits, with a kernel for Pascal; needs a part trained for each model
- [fork:brasalabs1/llama.cpp](https://github.com/brasalabs1/llama.cpp) `X7: speculative: opt-in bounded recurrent rollback for ngram-simple` (new commits; cuda, drafts), 3 commits
  **watch**: takes back a wrong copied draft without going back to a checkpoint, which costs Qwen4 a step now; for another way of drafting, and not run yet
- [fork:Bigshooter/llama.cpp](https://github.com/Bigshooter/llama.cpp) `nemochonk: sm_61 sparse tile attention, layer device map, GDN vectorization, relu_sqr fusion` (new commits; old cards), 1 commit
  **watch**: NemoChonk on Pascal reading only the picked parts of a long chat, and faster recurrent layers; only with a chat cache in fp16, and no speeds yet
- [fork:AaronWangTT/llama.cpp](https://github.com/AaronWangTT/llama.cpp) `server : halve checkpoint steps in the final partial prompt block` (new commits; chat cache, moe), 6 commits
  **watch**: finer checkpoints near the end of a prompt, which could save reading in Qwen4's chats; the rest is for Radeon
- [pr:31156](https://github.com/ggml-org/llama.cpp/pull/31156) `llama : graph arenas per topology, with schedulers that share the compute buffers` (older, changed; tensor split)
  **watch**: keeps the graphs of several batch shapes, 2 to 15 % faster with drafts on fast cards; not in split mode tensor, and approved, so it will probably come by itself
- [fork:zgiles/llama.cpp](https://github.com/zgiles/llama.cpp) `moe cache: one batched part per layer for each kind of output` (new commits; moe), 1 commit
  **watch**: keeps graphs of the expert cache allocated, still being written
- [fork:zcomputerwiz/llama.cpp](https://github.com/zcomputerwiz/llama.cpp) `solokv: select race-free CUDA verifier rotary preparation` (new commits; cuda, tensor split), 8 commits
  **watch**: its own sparse chat cache, now also in split mode tensor
- [fork:unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) `cuda : the package for GTX 900 and GTX 10 cards builds with the raw tensor copies of the 8-bit product` (new commits; chat cache, cuda, drafts, moe, old cards, rpc), 39 commits
  **watch**: checkpoints spread over a long chat, noted in ticket 57, and an rpc-server that goes away no longer ends the client
- [fork:tc-mb/llama.cpp](https://github.com/tc-mb/llama.cpp) `llama : account for skipped MTP experts stored in LES carriers` (new commits; drafts, moe), 15 commits
  **watch**: a cache of experts from disk, compared with upstream at the same size; of use for models larger than our RAM
- [fork:deadtrickster/llama.cpp](https://github.com/deadtrickster/llama.cpp) `spec: the draft writes its own h rows, so both draft rounds read a device row` (new commits; chat cache, cuda, drafts, moe, tensor split), 49 commits
  **watch**: many small savings for Qwen4, such as 126 fewer kernels per step, made and measured on Radeon
- [fork:centlakestefan/llama.cpp-mi50](https://github.com/centlakestefan/llama.cpp-mi50) `HIP: use the tile FA kernel for a quantized KV cache with a high GQA ratio at decode` (new commits; chat cache), 1 commit
  **watch**: quantized chat cache on Radeons, compare with ours if a card like it comes
- [fork:avivsinai/llama.cpp](https://github.com/avivsinai/llama.cpp) `server: optionally spread checkpoints across a fixed slot budget (#7)` (new commits; chat cache), 1 commit
  **watch**: spreads checkpoints over a fixed number, an alternative to 36375
- [fork:TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp) `llama : experts that stay in the file load, with scales too (draft)` (new commits; drafts, moe), 1 commit
  **watch**: experts that stay in the file while the model runs, still a draft; of use for models larger than our RAM
- [fork:Lbnf-creator/llama.cpp-gfx906](https://github.com/Lbnf-creator/llama.cpp-gfx906) `docs : iq2_s / iq3_s expert kernels, Qwen4 IQ3_XXS on one card` (new commits; low quants, moe, old cards), 2 commits
  **watch**: faster experts on older Radeons, the MI25's kind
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

### 2027-01-01

- [pr:36389](https://github.com/ggml-org/llama.cpp/pull/36389) `CUDA: fix SOFT_MAX for more than 65535 matrices` (new; cuda)
  **skip**: a softmax over more than 65535 matrices, which none of our models does
- [pr:36391](https://github.com/ggml-org/llama.cpp/pull/36391) `common : add --logit-bias-file` (new; old cards)
  **skip**: a list of banned words from a file; we ban none
- [pr:36399](https://github.com/ggml-org/llama.cpp/pull/36399) `common : hide standalone draft models from cached model list` (new; drafts)
  **skip**: hides draft models from a list that we don't use
- [pr:36404](https://github.com/ggml-org/llama.cpp/pull/36404) `spec : fall back to JSON-escaped prompt n-grams in tool calls` (new; drafts)
  **skip**: copies text into tool calls written as JSON; our models that draft this way write theirs as plain text between tags
- [pr:36394](https://github.com/ggml-org/llama.cpp/pull/36394) `cuda : add fused single-block radix TOP_K kernel` (new; cuda)
  **skip**: a faster pick of the highest values, measured only on RTX cards; a small part of a step on ours
- [pr:36293](https://github.com/ggml-org/llama.cpp/pull/36293) `ggml-hip : use generic RDNA targets for Windows releases` (new; cuda)
  **skip**: builds for Radeon on Windows
- [issue:36295](https://github.com/ggml-org/llama.cpp/issues/36295) `Misc. bug: Server doesn't detect manually downloaded dspark draft model` (new; drafts)
  **skip**: finding a draft model by its file name; we name ours
- [pr:36409](https://github.com/ggml-org/llama.cpp/pull/36409) `ggml-cuda: avoid sm_89 ldmatrix stale-address race in fattn-mma f16 <128,128,8,8> (ptxas 12.9/13.0 -O3) via -Xptxas -O1 on the instance TU` (new; cuda)
  **skip**: a crash of RTX 40 cards
- [pr:36431](https://github.com/ggml-org/llama.cpp/pull/36431) `cuda: fix 32-bit overflow of expert offsets in MMVQ and MMQ mul_mat_id` (new; moe, cuda)
  **skip**: an overflow with thousands of large experts in one tensor; ours stay far below that
- [pr:36433](https://github.com/ggml-org/llama.cpp/pull/36433) `ggml : add an optional free callback to backend registries` (new; cuda)
  **skip**: cleaning up when the program ends, for other kinds of processor
- [pr:35821](https://github.com/ggml-org/llama.cpp/pull/35821) `cuda: add opt-in 2-GPU one-shot BAR1 P2P BF16 AllReduce and configurable NCCL BF16 threshold` (older, changed; tensor split, cuda)
  **skip**: direct sums between two cards that reach each other's memory; ours inside an M60 already go that way, and the 1070 Tis can't
- [pr:36387](https://github.com/ggml-org/llama.cpp/pull/36387) `ggml-cuda : use cuBLAS instead of MMQ for large ne11 on sm_86` (new; cuda)
  **skip**: only for RTX 30 cards
- [pr:36448](https://github.com/ggml-org/llama.cpp/pull/36448) `ggml : add the Magnitude Elastic types EQ1 to EQ8 (CPU and CUDA)` (new; tensor split, cuda)
  **skip**: a new kind of weights at 2 bits, without a tool to make them; our 30B fits at 4 bits
- [pr:34584](https://github.com/ggml-org/llama.cpp/pull/34584) `HIP: P2P mailbox and peer pull kernel AllReduce` (older, changed; tensor split, cuda)
  **skip**: sums between two Radeons
- [pr:36388](https://github.com/ggml-org/llama.cpp/pull/36388) `cuda : use explicit .shared.b16 addressing for ldmatrix in mma.cuh` (new; cuda)
  **skip**: crashes of RTX 40 cards
- [pr:36325](https://github.com/ggml-org/llama.cpp/pull/36325) `[FIX CI] CUDA: avoid F16 overflow of the flash attention accumulators` (merged; cuda)
  **skip**: merged, so it comes with upstream's master; it is about sums in fp16, which our cards don't use in attention
- [fork:1919cc/llama.cpp](https://github.com/1919cc/llama.cpp) `ggml-cpu : optimize ARMv8.7 i8mm/DOTPROD IQ1_S and IQ1_M matmul kernels` (new commits; low quants), 6 commits
  **mute**: only for ARM processors
- [fork:708-145/llama.cpp](https://github.com/708-145/llama.cpp) `feat: add support for down ladder formats with Q5_K and IQ1_S types in llama_dna_params` (new commits; low quants), 1 commit
  **skip**: mixes of quants for making files
- [fork:AMD-Ecosystem/llama.cpp](https://github.com/AMD-Ecosystem/llama.cpp) `server: do not go back to a checkpoint while the prompt is shorter than the sliding window` (new commits; chat cache, cuda), 11 commits
  **skip**: almost all for one kind of Radeon
- [fork:CambrianTech/sage](https://github.com/CambrianTech/sage) `Quote restore extents and grow short checkpoint sources into writable persona storage (#253)` (new commits; chat cache), 1 commit
  **mute**: a program of its own around llama.cpp
- [fork:FredrikAV/llama.cpp](https://github.com/FredrikAV/llama.cpp) `server : add --checkpoint-gen-max` (new commits; chat cache), 1 commit
  **skip**: a limit for checkpoints made while writing; we keep only three anyway
- [fork:Largog10/xeonllama.cpp](https://github.com/Largog10/xeonllama.cpp) `xeon-e5 v0.4 : lossless IQ3_XXS/IQ3_S nibble-LUT repack, Q8_0/MXFP4 ncol_f32b, gemm4xN opt` (new commits; low quants), 1 commit
  **mute**: only for old Xeon processors
- [fork:Max9403/llama.cpp](https://github.com/Max9403/llama.cpp) `llama : reuse graph arenas across speculative batch shapes (#2)` (new commits; drafts), 1 commit
  **skip**: a copy of upstream 31156, which is watched itself
- [fork:MikeSim1/llamuse](https://github.com/MikeSim1/llamuse) `muse : guard mmvq.cuh include and cast dst_d for iq1m dispatch` (new commits; cuda, low quants), 5 commits
  **skip**: fixes for building its own kernels for RTX cards
- [fork:Taotern/llama.cpp](https://github.com/Taotern/llama.cpp) `feat(cuda,tea): FP16 GDN recurrent state + unified TEA scaling (35B: 245.3 tok/s @ B=1, 3,132 tok/s @ B=80, 3,246 tok/s @ B=112)` (new commits; cuda, drafts), 2 commits
  **skip**: its own kind of attention, for its own model
- [fork:TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) `docs: clarify optional cache rotation and CUDA FA types` (new commits; chat cache, cuda, drafts, moe, tensor split), 21 commits
  **skip**: repairs of its own compressed chat cache after a merge
- [fork:ThiagoRibas-dev/llama.cpp](https://github.com/ThiagoRibas-dev/llama.cpp) `docs: design server lookahead speculative decoding` (new commits; drafts), 1 commit
  **skip**: a design without code
- [fork:anantshri/llama.cpp](https://github.com/anantshri/llama.cpp) `fixup: restore kernel_sigmoid_mul_f32's closing brace (lost in the #36289 MoE-cache union — caught by the brace-balance scan)` (new commits; low quants, moe), 3 commits
  **skip**: for processors with AVX-512, which ours don't have
- [fork:cyneck/llama.cpp](https://github.com/cyneck/llama.cpp) `q4lab: add phase I/O metrics and opt-in MoE window admission and hint budgets (P7–P12) [skip ci]` (new commits; moe), 1 commit
  **skip**: experiments with reading experts from disk, without results
- [fork:dandm1/llama.cpp](https://github.com/dandm1/llama.cpp) `quant-advisor: single-load calibrate, pooled byte-cap, async MoE prefetch, and clean progress logs` (new commits; cuda, moe), 2 commits
  **skip**: a tool that picks quants, and a large mix of fixes without a case that we have
- [fork:deeplunarexe/llama.cpp-](https://github.com/deeplunarexe/llama.cpp-) `Normalize MoEfied top-k expert weights to sum to n_expert_used` (new commits; moe), 1 commit
  **skip**: for dense models turned into mixtures of experts
- [fork:fletto2/llama.cpp-classifier](https://github.com/fletto2/llama.cpp-classifier) `RMS_NORM backward: contiguous F32 inputs for RMS_NORM_BACK (a permuted gradient aborted the CPU kernel on Gemma 4 LoRA training); CUDA declines a non-contiguous` (new commits; cuda), 4 commits
  **skip**: only for training this time
- [fork:galaxy-gateway/llama.cpp](https://github.com/galaxy-gateway/llama.cpp) `llama-fleet: profile-driven multi-shard serving across the Vega rig` (new commits; old cards), 3 commits
  **skip**: scripts for somebody's own Radeons
- [fork:ilmmatias/llama.cpp](https://github.com/ilmmatias/llama.cpp) `znq: group duplicate RDNA2 MoE routes, vectorize pad/glu, widen CPU MMID to 8` (new commits; moe), 3 commits
  **skip**: its own quant, for Radeon RX 6000
- [fork:karachisa/llama.cpp](https://github.com/karachisa/llama.cpp) `mtp: support variable-length step-0 in unified multi-slot M1 unroll (P1-A)` (new commits; drafts), 5 commits
  **skip**: several MTP drafts in one pass; one draft is the fastest for us
- [fork:lifeiteng/llama.cpp](https://github.com/lifeiteng/llama.cpp) `fix(cuda): avoid linear conversion fallback when non-contiguous converter is unavailable` (new commits; cuda, moe), 11 commits
  **skip**: its own kind of weights
- [fork:mattjax16/llama.cpp](https://github.com/mattjax16/llama.cpp) `llama : optional sliding window for the full-attention layers of a DFlash draft` (new commits; drafts), 1 commit
  **skip**: less memory for a DFlash draft, and we run none
- [fork:mhndayesh/octaquanta-llama.cpp](https://github.com/mhndayesh/octaquanta-llama.cpp) `fix(cuda): compare physical device id when restoring device in odce8 invalidate_range` (new commits; cuda, low quants), 5 commits
  **skip**: its own quant, for RTX cards
- [fork:moonsoul38/llama.cpp](https://github.com/moonsoul38/llama.cpp) `ci: sync with upstream, keep snapdragon/release workflows, add CUDA 13.0 build+release [no release]` (new commits; cuda), 1 commit
  **skip**: only its own builds
- [fork:neurall/Sparky](https://github.com/neurall/Sparky) `README: the zip has the CUDA files for Linux and Windows` (new commits; cuda, drafts, moe), 12 commits
  **skip**: mostly for a model that makes media
- [fork:rhodium-org/llama.cpp](https://github.com/rhodium-org/llama.cpp) `test-attn-blocks-cuda : the engine's own rounding with a Q8_0 memory; time whole tokens on the card (llama-fork TEST-0020, TEST-0023)` (new commits; cuda), 5 commits
  **skip**: a test bench for attention, not run on a card yet
- [fork:steve71/llama.cpp](https://github.com/steve71/llama.cpp) `ggml-cuda : keep Q8_0 off few-row MMQ on RDNA4` (new commits; cuda), 1 commit
  **skip**: only for Radeon RX 9000
- [fork:t-nasu-ai/llama.cpp-igpu](https://github.com/t-nasu-ai/llama.cpp-igpu) `docs: MTP host time per step on Meteor Lake` (new commits; drafts), 5 commits
  **mute**: only for graphics inside Intel processors
- [fork:tetherto/qvac-fabric](https://github.com/tetherto/qvac-fabric) `ggml : validate recurrent CPU indices and enforce local-only RPC operations` (new commits; cuda, moe, rpc), 3 commits
  **skip**: checks of inputs, and its own models
- [fork:theg4sh/llama.cpp](https://github.com/theg4sh/llama.cpp) `cuda: prevent q8_1/mmq_few scratch overlap when n_tokens in (MMVQ_MAX_BATCH_SIZE, 24]` (new commits; cuda, drafts, moe), 3 commits
  **skip**: repairs of its own merged kernels for RTX 40
- [fork:vladimir-voinea/llama.cpp](https://github.com/vladimir-voinea/llama.cpp) `ggml-cuda: 15G suspended UMA floor + 48K pfx cap + explicit scratch release hook` (new commits; chat cache, cuda, drafts, moe), 47 commits
  **skip**: tuned for one machine with 128 GB of shared memory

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
