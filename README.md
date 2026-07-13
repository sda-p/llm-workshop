# llm-workshop

Tools for testing and validating local LLMs.

- Load a model directory with either **llama.cpp** or **transformers**
- Multimodal chat using the model's own Jinja chat template — or one you override by hand
- Inspect the **raw context** the model actually sees, with format tags left un-filtered
- Inspect **token IDs** for any turn
- Export chats as ChatML

The UI is a plain web app (FastAPI backend + a real frontend). No Gradio.

## Install

```bash
git clone --recurse-submodules <this repo>
cd llm-workshop
scripts/install.sh
```

That creates `.venv/`, installs the inference stack into it, and builds the
vendored llama.cpp into `.llama/`. Then:

```bash
source .venv/bin/activate
llm-workshop doctor      # verify torch, GPUs, transformers, llama.cpp
```

If you cloned without `--recurse-submodules`, the install script will fetch the
submodule for you.

### Options

| Flag | Effect |
| --- | --- |
| `--cpu` | CPU-only torch wheels, and a llama.cpp build without CUDA |
| `--with-audio` / `--with-video` | Extra deps for speech-in / video-in models |
| `--all-extras` | Audio, video, and bitsandbytes |
| `--skip-llama` | transformers backend only |
| `--skip-python` | Rebuild llama.cpp without touching the venv |
| `--clean-llama` | Wipe the llama.cpp build tree first |

The CUDA build is auto-detected. Because each CUDA release only accepts host
compilers up to a given GCC major (CUDA 12.0 caps out at GCC 12, while Ubuntu
24.04 defaults to GCC 13), `scripts/build-llama.sh` probes the installed GCCs
and passes nvcc the newest one it actually accepts. It also targets only the
compute capabilities the driver reports, so the build doesn't compile kernels
for architectures you don't own.

PyTorch is unaffected by any of this: its PyPI wheels ship their own CUDA
runtime, so only the driver version matters.

## Layout

```
scripts/install.sh        setup entry point (venv + deps + llama.cpp)
scripts/build-llama.sh    llama.cpp build only; re-runnable
src/llm_workshop/         python package (CLI today, backend next)
vendor/llama.cpp/         submodule, pinned
.llama/bin/               built llama.cpp binaries (gitignored)
models/                   local checkpoints and GGUFs (gitignored)
```

Set `LLM_WORKSHOP_MODELS_DIR` to point the model browser at an existing library
instead of `models/`.

## Why llama-server, not python bindings

We drive llama.cpp through the `llama-server` binary over HTTP rather than
through `llama-cpp-python`. The bindings lag upstream, and the server is where
multimodal (`--mmproj`) and the `/tokenize`, `/detokenize`, and `/completions`
endpoints live — and those endpoints are exactly what the raw-context and
token-ID inspectors are built on. Chat templates are rendered on our side and
submitted as a raw prompt string, so what you see in the inspector is precisely
what the model is fed.

## Updating llama.cpp

```bash
git -C vendor/llama.cpp fetch --depth 1 origin master
git -C vendor/llama.cpp checkout FETCH_HEAD
scripts/build-llama.sh --clean
git add vendor/llama.cpp && git commit -m "Bump llama.cpp"
```
