# llama.cpp

> **This is a fork** of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), with faster multi-GPU and better support for older NVIDIA cards (Pascal, Maxwell). [See what it adds](FORK.md).

## What it runs, and how fast

A 95B model at 38 tokens/s, on one GTX 1070 Ti (2017) and two Tesla M60s (2015).
Everything in the table runs with `--split-mode tensor`, in short chats; long chats are slower.

<table>
  <tr><th rowspan="2">Model</th><th rowspan="2">Cards</th><th colspan="2">Writing, tokens/s</th><th rowspan="2">Reading,<br>tokens/s</th><th rowspan="2">Measured</th></tr>
  <tr><th>1 chat</th><th>4 chats, total</th></tr>
  <tr><td><b>CodeSmith-DeepSeek-V4.1-Flash-280B-A16B</b><br>IQ1_M, 64 GB</td><td>3×&nbsp;1070&nbsp;Ti&nbsp;+&nbsp;2×&nbsp;M60,<br>in two machines</td><td align="right">7–9</td><td align="right">10</td><td align="right">6–9</td><td><a href="https://github.com/blole/llama.cpp/issues/82">2027‑01‑01</a></td></tr>
  <tr><td><b>NemoChonk-Nano-95B-A7B</b><br>IQ2_XS, 31 GB</td><td>1070&nbsp;Ti&nbsp;+&nbsp;2×&nbsp;M60</td><td align="right"><b>38</b></td><td align="right"><b>57</b></td><td align="right">155</td><td><a href="https://github.com/blole/llama.cpp/issues/51">2026‑12‑31</a></td></tr>
  <tr><td rowspan="2"><b>Muse-Glimmer-1.5-30B</b> (dense)<br>UD-Q4_K_XL, 16 GB</td><td>2×&nbsp;1070&nbsp;Ti</td><td align="right">20</td><td align="right">48</td><td align="right">253</td><td><a href="https://github.com/blole/llama.cpp/issues/62">2027‑01‑01</a></td></tr>
  <tr><td>2×&nbsp;M60</td><td align="right">21</td><td align="right">43</td><td align="right">147</td><td><a href="https://github.com/blole/llama.cpp/issues/62">2027‑01‑01</a></td></tr>
  <tr><td><b>Qwen4-35B-A3B</b><br>UD-Q4_K_XL, 36 GB</td><td>2×&nbsp;M60</td><td align="right">29</td><td align="right">70</td><td align="right"></td><td><a href="https://github.com/blole/llama.cpp/issues/40">2026‑12‑28</a></td></tr>
  <tr><td><b>gpt-oss-20b</b><br>Q4_K_M</td><td>2×&nbsp;M60</td><td align="right">64</td><td align="right">130</td><td align="right"></td><td><a href="https://github.com/blole/llama.cpp/issues/40">2026‑12‑28</a></td></tr>
  <tr><td><b>Qwen3.5-9B</b><br>Q4_K_M</td><td>2×&nbsp;M60</td><td align="right">49</td><td align="right">110</td><td align="right">673</td><td><a href="https://github.com/blole/llama.cpp/issues/62">2026‑12‑31</a></td></tr>
</table>

Reading is one prompt at a time.
A 1070 Ti has 8 GB, and an M60 is two GPUs of 8 GB each.
CodeSmith is larger than the cards, so part of its experts is in RAM and on an SSD, and the two machines are joined by a 10 Gbit/s cable.
[How each was measured](https://github.com/blole/llama.cpp/issues/62), with the flags.

For comparison, NemoChonk with the usual `--split-mode layer`, and without a draft model, wrote 16 tokens/s in 1 chat and 33 in 4, on the same kinds of cards.

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
