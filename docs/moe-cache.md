# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs by `--moe-cache-split`, `--tensor-split`, or free memory (default: 0, disabled) |
| `--moe-cache-split N0,N1,...` | proportion of the cache allocated on each GPU, independent of `--tensor-split` (default: follow `--tensor-split` or free memory) |
| `--moe-cache-host-mib N` | host RAM tier in MiB between the cache and the model files, split among the GPUs like the cache (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. The tier takes its RAM from the page cache: direct I/O (see below) is used when the experts do not fit in the RAM that the tier leaves. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts.

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. This is not used with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

With `--split-mode tensor`, the GPUs share one cache and each holds its slice of every cached expert, split like the weights of the model. A miss uploads to each GPU only its slice, and so do the large batches. `--moe-cache-mib` is the total for all the GPUs. In this mode the cache does not use the compute buffers, mmap'd experts are read with direct I/O (see below) only into the host tier, by the lookup within the graph, the CPU share uses the lookup on the host, and `--moe-cache-fit` is not supported. Expert biases (gpt-oss) stay on the GPUs, and the cache then needs `min(32*n_expert_used, n_expert)` slots in each group of layers, or the context creation fails.

When the GPUs cannot look up the cache themselves, because the host reads experts from the model files into the tier (`--moe-cache-host-mib`) or some GPUs only have whole experts (see below), the host does it from within the graph, for batches of up to 8 tokens: each GPU gives it the selected experts, waits for the lookup, and copies its slice of the missing experts from pinned memory. All the GPUs then get the work of a token at once, instead of stopping at every MoE layer for the thread that computes the graph. This needs the CUDA backend for the GPUs that share the cache, a tier that could be pinned (or experts in pinned memory), and no CPU share. `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off too.

## GPUs behind a slow link

With `--split-mode tensor`, a GPU of an RPC server gets its slice of every missing expert over the network, which takes longer than computing it. `--moe-resident-mib N0,N1,...` lets such GPUs keep whole experts instead, each expert on one of them, for as long as the model is loaded. They have no part of the other experts, so none is ever copied to them. The GPUs with 0 share the other experts as above, and the cache (`--moe-cache-mib`) then only holds experts that no GPU keeps. The results are added up by the sum over the GPUs that ends a MoE layer anyway. Large batches upload the other experts to the GPUs with 0 only, and are computed on the GPUs; without `--moe-resident-mib`, a tensor split with a GPU of an RPC server computes them on the CPU.

```bash
# the first two GPUs are local, the other two are on a server: each keeps 5 GiB of experts
build/bin/llama-server -m model.gguf --rpc host:50052 --split-mode tensor -cmoe --moe-cache-mib 4096 --moe-resident-mib 0,0,5120,5120
```

| Argument | |
|---|---|
| `--moe-resident-mib N0,N1,...` | MiB of experts that each GPU keeps, 0 for the GPUs that compute the others, at least one. Every GPU that keeps experts gets the same number, for the smallest size that is not 0 |
| `--moe-resident-trace FILE` | keep the experts that this trace uses most, and spread those of each layer evenly over the GPUs (default: the same number of each layer) |

An earlier run with `--moe-cache-mib` and the variable `LLAMA_MOE_CACHE_TRACE=FILE` writes the trace. It should have text like that of later use, as other experts are used for other text. The log tells what share of the experts in the trace is kept.

This is only for experts in host memory (`-cmoe`, `-ncmoe`, `-ot`), without biases or scales of their own, and not with LoRA adapters.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| macOS and iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count. On an integrated GPU, where the experts and the cache share the RAM: `mmap`, when the host weights and 4 GiB more do not fit in the available RAM, or when loading them leaves less than 512 MiB, or less than a given `--moe-cache-mib`, for the cache |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-host-mib` | Fit picks a host tier only for unlocked mmap (including `-lm auto` when it uses mmap) on GPUs with their own memory (not on integrated GPUs or Apple Silicon) when the host weights and buffers leave less than 4 GiB free. The tier gets the RAM left after the other host weights, host buffers, a 4 GiB reserve and, in `llama-server` and `llama-cli`, the prompt cache limit (`--cache-ram`, 8 GiB by default). A given size is kept and counts against the device cache budget on an integrated GPU or Apple Silicon. The log says when the experts are pinned or the RAM is short for the tier |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. On an integrated GPU also minus the host weights and buffers, but not the experts that stay in an unlocked mapping (`mmap`), as the page cache can drop them; with the CUDA backend 4 GiB of them count, so that some RAM stays free. With several devices the cache splits its size among them like the layers, by `--tensor-split` if it is given and by their free memory otherwise: the size is the largest that leaves the margin on each of them |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: do not fill the cache with whole layers, front to back, when the context is created |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `GGML_CUDA_CACHE_SIDE_STREAMS` | off on Pascal and Maxwell, on with newer cards | `0`, `1`: with the lookup within the graph, whether the copies run next to the other nodes on streams of their own, which makes the older cards launch every kernel slower |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size and the RAM that the host tier leaves, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
