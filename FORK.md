# What this fork adds

`master` is [upstream's](https://github.com/ggml-org/llama.cpp) plus the changes below, and it is what our machines run ([blole/thicket](https://github.com/blole/thicket) pins a commit of it).
Its history is never rewritten.

## Changes

| What | Pull request here | Upstream | Turn it on with |
|---|---|---|---|
| Internal AllReduce on Pascal and Maxwell, and on any number of cards | [1](https://github.com/blole/llama.cpp/pull/1), [3](https://github.com/blole/llama.cpp/pull/3), [14](https://github.com/blole/llama.cpp/pull/14) | not offered | `GGML_CUDA_ALLREDUCE=internal`; by itself where NCCL can't start |
| Sums inside a Tesla M60 (two GPUs on one board) go through its own switch | [39](https://github.com/blole/llama.cpp/pull/39) | not offered | by itself with the internal AllReduce, if the IOMMU is off; `GGML_CUDA_AR_BOARDS=0` turns it off |
| Leapfrog: two pieces of a prompt at once in split mode tensor, the cards compute one while they exchange the results of the other | [70](https://github.com/blole/llama.cpp/pull/70), [75](https://github.com/blole/llama.cpp/pull/75) | not offered | `LLAMA_LEAPFROG=1`; NVIDIA cards, also with some behind one rpc-server |
| Leapfrog: 8-bit sums for a card on a slow link, such as PCIe 2.0 x1 | [72](https://github.com/blole/llama.cpp/pull/72) | not offered | `GGML_CUDA_AR_SLOW_Q8=1` with `LLAMA_LEAPFROG=1`; slightly less exact |
| MoE cache in split mode tensor | [2](https://github.com/blole/llama.cpp/pull/2) | ideas from [33479](https://github.com/ggml-org/llama.cpp/pull/33479) | `--moe-cache-mib`, `--split-mode tensor` |
| Split mode tensor: long prompts read the experts from the disk with direct I/O | [92](https://github.com/blole/llama.cpp/pull/92) | not offered | by itself when the experts don't fit in RAM; `LLAMA_MOE_CACHE_DIRECT_IO` |
| Split mode tensor: a graph of several splits, as with experts in host memory, is built and sent to RPC servers only once | [85](https://github.com/blole/llama.cpp/pull/85) | not offered | always on |
| Split mode tensor over cards of different kinds: the first one selects the experts for all | [104](https://github.com/blole/llama.cpp/pull/104) | not offered | by itself when local cards differ; `GGML_META_SYNC_EXPERTS=0` turns it off, `=1` always on |
| A CPU thread per card to launch its work in split mode tensor | [38](https://github.com/blole/llama.cpp/pull/38) | not offered | `GGML_META_SUBMIT_THREADS=1`; local cards only |
| Split mode tensor: no stack overflow on graphs of thousands of nodes | [94](https://github.com/blole/llama.cpp/pull/94) | not offered | always on |
| Missing experts on the CPU beside the cards in split mode tensor | [30](https://github.com/blole/llama.cpp/pull/30) | not offered | `--moe-cache-cpu-share`, `--split-mode tensor` |
| Cards behind a network keep whole experts in split mode tensor, so none is copied to them | [86](https://github.com/blole/llama.cpp/pull/86) | not offered | `--moe-resident-mib`, `--moe-resident-trace` |
| Split mode tensor: the cards compute the experts of long prompts too when some are behind a network, and only those with a part of them get them | [93](https://github.com/blole/llama.cpp/pull/93) | not offered | always on |
| Split mode tensor: the host looks up the MoE cache while the cards run, when it reads experts from the disk or some cards keep whole ones | [88](https://github.com/blole/llama.cpp/pull/88) | not offered | `--moe-cache-host-mib` with `--split-mode tensor` and a physical batch of up to 8 (`-ub 8`); NVIDIA cards, off with `LLAMA_MOE_CACHE_IN_GRAPH=0` |
| Split mode tensor: while an expert is still being read from the disk, the cards wait for it only once they need it | [PRNUM](https://github.com/blole/llama.cpp/pull/PRNUM) | not offered | on where the host looks up the cache as above, off with `LLAMA_MOE_CACHE_LATE=0` |
| Split mode tensor: an expert that leaves the cards takes the place of the new one in the RAM cache, so that RAM has few that the cards have too | [PRNUM](https://github.com/blole/llama.cpp/pull/PRNUM) | not offered | `LLAMA_MOE_CACHE_SWAP=1`, where the host looks up the cache as above |
| OpenTelemetry traces in llama-server | [4](https://github.com/blole/llama.cpp/pull/4) | not offered | `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` |
| Buffer type in the RPC `supports_op` cache key | [5](https://github.com/blole/llama.cpp/pull/5) | ours, open: [35679](https://github.com/ggml-org/llama.cpp/pull/35679) | always on |
| RPC: subgraph boundaries, lockstep cache, protocol v13 | [6](https://github.com/blole/llama.cpp/pull/6) | [35331](https://github.com/ggml-org/llama.cpp/pull/35331) at 4e365a481 | always on; both ends must be the same build |
| No pipeline parallelism for an MTP draft | [7](https://github.com/blole/llama.cpp/pull/7) | [33767](https://github.com/ggml-org/llama.cpp/pull/33767) at c7d814559 | always on |
| Skip the empty part of each expert's tokens | [33](https://github.com/blole/llama.cpp/pull/33) | [35995](https://github.com/ggml-org/llama.cpp/pull/35995) at 64e69021e | always on |
| Upload the next layer's experts ahead; uneven MoE cache | [8](https://github.com/blole/llama.cpp/pull/8) | [32066](https://github.com/ggml-org/llama.cpp/pull/32066), [33283](https://github.com/ggml-org/llama.cpp/pull/33283), adapted | `LLAMA_MOE_STAGE`, `--moe-cache-split` |
| MoE cache without side streams on Pascal and Maxwell | [28](https://github.com/blole/llama.cpp/pull/28) | not offered | always on; `GGML_CUDA_CACHE_SIDE_STREAMS=1` turns it off |
| One pass of an MTP head per round instead of two | [54](https://github.com/blole/llama.cpp/pull/54) | not offered | always on with `--spec-type draft-mtp`, for models with a single head of their own |
| DFlash2 drafts in split mode tensor | [9](https://github.com/blole/llama.cpp/pull/9) | [35579](https://github.com/ggml-org/llama.cpp/pull/35579), adapted | `--spec-type draft-dflash2` |
| NemoChonk in split mode tensor, its recurrent layers too | [34](https://github.com/blole/llama.cpp/pull/34), [37](https://github.com/blole/llama.cpp/pull/37), [47](https://github.com/blole/llama.cpp/pull/47) | [35165](https://github.com/ggml-org/llama.cpp/pull/35165) at c6e14b69a, and our own part for the recurrent layers | `--split-mode tensor`, also with a draft |
| NemoChonk: one sum over the cards for a layer's attention and experts | [52](https://github.com/blole/llama.cpp/pull/52) | not offered | always on in `--split-mode tensor` |
| Busy slots' prompts kept on shutdown | [12](https://github.com/blole/llama.cpp/pull/12) | not offered | `--cache-disk` |
| Mixture-of-experts prompts through MMQ on Maxwell | [29](https://github.com/blole/llama.cpp/pull/29) | not offered | always on |
| Faster 8-bit dot products on Maxwell | [48](https://github.com/blole/llama.cpp/pull/48) | from `avivsinai/llama.cpp` aafff7bc | always on |
| Sums between local cards and an rpc-server's | [13](https://github.com/blole/llama.cpp/pull/13), [18](https://github.com/blole/llama.cpp/pull/18), [74](https://github.com/blole/llama.cpp/pull/74) | not offered | always on; `GGML_RPC_NO_COMM=1`, `GGML_RPC_NO_HUB=1` turn it off |
| The same with large sums in 8 bits, for a slow network | [74](https://github.com/blole/llama.cpp/pull/74) | not offered | `GGML_RPC_WIRE=q8-all` in the client; slightly less exact |
| Draft only while few chats write at once | [53](https://github.com/blole/llama.cpp/pull/53) | not offered | `--spec-draft-max-slots` |
| Any two chats share a batch with a cache per chat, not only those in neighbouring slots | [98](https://github.com/blole/llama.cpp/pull/98) | not offered | always on |
| With a cache per chat, a new chat gets the slot that is computed in one batch with the busy ones | [101](https://github.com/blole/llama.cpp/pull/101) | not offered | always on |
| Faster writing with a quantized chat cache | [31](https://github.com/blole/llama.cpp/pull/31) | [35868](https://github.com/ggml-org/llama.cpp/pull/35868) at a1d25191b | always on |
| Qwen4: read only the picked parts of a long chat | [15](https://github.com/blole/llama.cpp/pull/15) | not offered | always on without an RTX card or over RPC |
| Faster Q4_K times a few vectors on Maxwell | [17](https://github.com/blole/llama.cpp/pull/17) | not offered | always on |
| K-quants times one vector in fp32 on Maxwell | [49](https://github.com/blole/llama.cpp/pull/49), [69](https://github.com/blole/llama.cpp/pull/69) | from `miminashi/llama.cpp-m10`, in part | always on; `GGML_CUDA_MMV_FP32=0` turns it off, and 2 to 4 is for so many vectors at once |
| No abort on K-quant, NVFP4 and BF16 matrices on Maxwell | [46](https://github.com/blole/llama.cpp/pull/46) | converters from `tomeksmieci-lang/llama-QuadroM6000` 47b0764f | always on |
| Attention in whole numbers on Pascal, also with a quantized cache | [27](https://github.com/blole/llama.cpp/pull/27) | [34201](https://github.com/ggml-org/llama.cpp/pull/34201) at 9053495dd, and our own part for the quantized cache | always on |
| Faster writing in long chats on Pascal, for heads of 256 | [50](https://github.com/blole/llama.cpp/pull/50) | from `s1mply-parad0x1cal/llama-cpp-sm61-optimizations` v4, in part | always on |
| RPC: check a tensor before summing into it | [22](https://github.com/blole/llama.cpp/pull/22) | [33996](https://github.com/ggml-org/llama.cpp/pull/33996) at 9266e11ff | always on |
| Faster Q4_K times one vector on Pascal | [25](https://github.com/blole/llama.cpp/pull/25) | [35228](https://github.com/ggml-org/llama.cpp/pull/35228) at c22839c64 | always on |
| Faster Q4_K and Q5_K times a vector on Pascal | [36](https://github.com/blole/llama.cpp/pull/36) | [35227](https://github.com/ggml-org/llama.cpp/pull/35227) at 85f3fb272 | always on |

## Rules

- **A change is one commit**, through a pull request against `master`, with its row in the table above.
  Squash or rebase it, whichever.
- **Dropping one** is a revert of its commit, and of its row.
- **An upstream pull request that we take in** gets a branch `upstream-<number>`, a pull request here that says at which commit it was read, and its author as the commit's author.
  Read it before anything runs: it comes from strangers.
  It has to help our cards measurably, or fix a bug that we have, since every change here can conflict with upstream's.
- **When upstream merges its own version**, ours goes: take upstream's side of the conflict, and remove the row.
- **What we offer upstream** gets a branch of its own from upstream's `master`, never from this one.
  Don't delete that branch, nor merge a pull request of it here, which deletes it: GitHub then closes the pull request upstream.
  For now that is `rpc-supports-op-buft`.
- **Upstream's `master` is merged in every day** by [upstream.yml](.github/workflows/upstream.yml).
  When that conflicts, `master` stays as it was until somebody solves it, as [upstream.py](.github/upstream/upstream.py) says.
- **Every commit of `master` is built** for our cards by [cuda.yml](.github/workflows/cuda.yml), as are pull requests from branches of this repository; `master-built` is the newest that compiled.
  What a build compiled is kept in the release `compiled` for all later ones, and a big build is spread over a dozen machines ([66](https://github.com/blole/llama.cpp/issues/66)).
- **The speeds at the top of the README** are measured, never estimated, and each links to its measurement, in a ticket here.
  A pull request that makes one of them faster changes its row too.
  Every day an agent looks for newer measurements, and for rows that have become old.
- **What's new elsewhere**, in upstream's pull requests and issues and in all of its forks, is collected every day on the branch [inbox](https://github.com/blole/llama.cpp/tree/inbox) by [inbox.yml](.github/workflows/inbox.yml), for an agent to sort.
