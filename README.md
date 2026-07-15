# llm-workshop

Tools for testing and validating local LLMs.

- Load a model directory with either **llama.cpp** or **transformers**
- Multimodal chat (image + audio + video) using the model's own Jinja chat template — or one you override by hand
- Inspect the **raw context** the model actually sees, with format tags left un-filtered
- Inspect **token IDs** for any turn
- Export chats as ChatML

The UI is a plain web app — FastAPI + React over Vite. No Gradio.

## Install

```bash
git clone --recurse-submodules <this repo>
cd llm-workshop
scripts/install.sh
```

That creates `.venv/`, installs the inference stack into it, builds the vendored
llama.cpp into `.llama/`, and builds the web UI. Then:

```bash
source .venv/bin/activate
llm-workshop doctor      # verify torch, GPUs, transformers, llama.cpp
llm-workshop serve       # http://127.0.0.1:8000
```

## The workbench

Three panes: pick a model, load it, compose a conversation, and watch what the
model actually gets — then generate from exactly that.

**Load** makes a model resident (one at a time; VRAM doesn't multiplex, and
loading a second model would just OOM). **Send** streams a reply into the
conversation, where it becomes an ordinary editable message — so the inspector
immediately re-renders the *full* context, reply included. **Stop** cuts a
generation short.

The prompt that gets generated from is produced by the same render path the
inspector displays, and the stream's first event carries it back. What you were
shown and what the model was fed are the same string, and there's a test that
asserts it byte for byte.

- **Raw context** — the rendered prompt, verbatim, with format tags marked. Real
  special tokens are green; tags the vocabulary has never heard of are orange.
  Turn on token boundaries and each token is boxed over the same text, so a
  shredded tag stops being one box and visibly becomes six.
- **Tokens** — every id, piece and offset. Hovering lines up with the context.
- **Template** — the model's own Jinja template, editable. Apply and the context
  re-renders under it; a broken template shows the failing line. Nothing is
  written back to the model.
- **Metadata** — the GGUF key/value block or `config.json`, searchable.

Messages can be plain text, multimodal content parts, or raw JSON — because
templates branch on keys (`tool_calls`, `reasoning_content`, anything), and the
point is to see what *your* message does to *this* template. Export the
conversation as ChatML at any time.

### Reasoning models: the knobs are in the template

A reasoning model is configured by its chat template, not its weights. Gemma-4 and
Qwen-3.5 both take an `enable_thinking` variable that decides whether the
generation prompt leaves a scratchpad **open** for the model to think in, or
pre-closes an empty one and forces a direct answer:

```
enable_thinking unset/false →  …<|turn>model\n<|channel>thought\n<channel|>   (shut)
enable_thinking true        →  …<|turn>model\n                               (open)
```

Miss it and you only ever see half the model, silently — it answers correctly, so
nothing looks wrong.

Rather than hardcode a list of blessed names, the **template knobs** panel reads
them off the template's own syntax tree: anything it loads but never assigns, and
that isn't part of the standard calling convention, is a knob you can turn. So a
model that invents a new one next month shows up without a code change. Booleans
get a tri-state — *unset* is a third state, distinct from false, because these
templates guard with `is defined`.

Macros get the same treatment. Gemma-4's `strip_thinking()` scrubs scratchpads out
of assistant history and **no variable gates it**, so the only way to ask "what
does this model do with its own reasoning left in?" is to neutralize the macro:
tick it and its body is replaced (on the AST, not by mangling source text) with a
passthrough of its first argument. That's the model's intended use vs. an
out-of-distribution stress test, one checkbox apart.

### Attachments: images, audio and video

Add an **image**, **audio** or **video** part to a message and attach a file. Audio
and video get an inline player, so you can check what you're about to feed the
model.

Two things a processor will not do for you, and both fail *quietly*:

- **Audio** is downmixed to mono and resampled to whatever rate the encoder was
  trained at (16 kHz, always, in practice). Hand an encoder a 48 kHz stereo MP3
  unchanged and it doesn't complain — it hears your file at the wrong speed and
  describes *that*. WAV, FLAC, OGG and MP3 all read.
- **Video** is decoded with the real frame timing attached. Given pre-sampled frames
  and no metadata, transformers *guesses 24 fps* and builds the timestamps it shows
  the model out of the guess — a 60 fps clip then reads as running at less than half
  speed. It also samples a fixed number of frames (32, for Gemma) and **errors** on a
  clip with fewer, so short clips are stretched rather than refused. Long ones are
  strided: a 30-second clip is 900 frames of raw RGB and the model looks at 32.

The two backends genuinely need different things, so the renderer produces
different text for each — and shows you which:

- **llama.cpp** wants its own `<__media__>` marker where the attachment goes, with
  the bytes passed alongside; mtmd works out from the bytes whether it's looking at
  a picture or a sound. (llama.cpp *randomises* that marker per process to stop
  untrusted text forging a media slot. We pin it with `LLAMA_MEDIA_MARKER`, because
  the marker has to be known at render time — the inspector shows it.)
- **transformers** wants the template's own placeholder (`[IMG]`, `<|audio|>`, …)
  *and* the payloads split by kind, because `images=` and `audio=` are different
  arguments to the processor. So the kind survives the whole trip; a bare
  `list[bytes]` couldn't do it.

Either way the placeholder is marked and the token count is flagged as an
*understatement*: the encoder replaces it with far more than it looks (256 tokens
per image; 25 per second of audio), and those characters are never tokenized as
text. Payloads never enter the prompt — only the placeholder does.

Attaching audio to a model that cannot hear (or video to one that cannot watch) is
refused, with a reason. It would otherwise produce a placeholder nothing ever fills,
and an answer invented out of nothing.

## Loading: where a model goes, and in what precision

Open **options** in the load bar to pick GPUs, dtype, and (for GGUF) context size
and GPU layers. The device chips show what's *free* on each card right now, which
is what actually decides whether a model fits.

### Per-GPU memory limits, and why the default was broken

`device_map="auto"` in accelerate means **balanced**: it spreads the *weights*
evenly and knows nothing about the KV cache — which then has to live on the same
cards. On unequal GPUs that is exactly wrong. Measured on a 3090 + 3060 with a 24 GB
model:

| | 3060 after load | max context |
| --- | --- | --- |
| `device_map="auto"` (balanced) | **0.2 GB free**, plus 8 module groups on *disk* | ~2k tokens |
| `sequential` + a reserved share | **5.2 GB free**, nothing spilled | **8k tokens** |

So the loader uses `device_map="sequential"`, which honours per-GPU budgets
literally, and holds back a *share* of each card (not a fixed number of bytes —
the KV cache a card needs is proportional to the layers it holds, so reserving the
same fraction everywhere keeps the leftovers in proportion instead of starving the
small card).

The **limits** row in the load options overrides that per GPU: cap a card in GB and
it will hold proportionally fewer layers. After loading, the bar reports free VRAM
per card — that's the number the context has to live in, and the only honest way to
tune a limit is to watch it move.

### Why placement is a performance bug, not a preference

Both backends spread a model across every GPU they can see by default. For a model
that fits on one card that is strictly a loss — every forward pass then pays PCIe
for the privilege. Measured on a 3090 + 3060:

| | across both GPUs | on one GPU |
| --- | --- | --- |
| Apriel-1.6 15B Q4_K_M (llama.cpp, 8.8 GB) | 53.1 tok/s | **74.9 tok/s** |
| Falcon-H1R (transformers, 15.2 GB) | 6.6 tok/s | **10.3 tok/s** |

So `devices: auto` (the default) puts a model on **one** card when one card will
do, and only spreads when it genuinely must — a 24 GB Gemma still lands on both.
The runtime reports where the weights ended up and why. An explicit selection is
always honoured, including a deliberately bad one: setting up the slow case on
purpose is a thing you might well want to measure.

Under the hood these are different levers. llama.cpp layer-splits across whatever
it can see, so it gets `CUDA_VISIBLE_DEVICES`; transformers needs
`device_map={"": index}` — "auto" with a hint won't do it.

### The dtype trap

**A checkpoint's declared dtype is not always one it survives.** Gemma ships
`"dtype": "float16"` and is trained in bfloat16; in float16 it overflows to NaN —
in the *vision tower first*, so text-only generation looks perfectly healthy and
only images break. Pick `bfloat16` in the load options.

If logits do go non-finite we refuse *before* sampling rather than after:
`torch.multinomial` answers NaN with a device-side assert, which doesn't raise so
much as poison the CUDA context for the rest of the process — including the call
that would have freed the VRAM.

### Other generation notes

- A GGUF model runs under `llama-server` with `--no-jinja`. We never use its chat
  endpoints (we template ourselves and POST a raw prompt to `/completion`), and
  leaving jinja on only creates a way to fail: llama.cpp compiles the model's
  template at startup and **refuses to boot** if its parser chokes. Apriel-1.6 is
  exactly such a model, and it runs fine here.
- When weights still don't fit, accelerate quietly spills layers to CPU rather than
  failing — and then runs ~20x slower. The runtime says so instead of leaving you
  to wonder.
- Unloading actually returns the VRAM, and a llama-server child is killed if the
  backend dies (`PR_SET_PDEATHSIG`), so a crash can't strand your GPU.

### LoRA adapters

Drop a PEFT/LoRA adapter in `loras/` (or point `LLM_WORKSHOP_LORAS_DIR` at a
collection you already have), and the **lora** row in the load options offers it
on top of a transformers checkpoint. Adapters whose declared base is the model
you're loading are grouped under *trained on this model*; the rest are offered too,
for the odd case you want to measure, but flagged.

A LoRA is applied at load time with `PeftModel.from_pretrained`, wrapping the base
so its low-rank deltas join every forward pass. Two things are worth knowing:

- **It changes weights, not the prompt.** The template and token IDs the inspector
  shows come from the *base* checkpoint, which is correct as long as the fine-tune
  didn't change them — the common case, and the one to reach for the tool to
  confirm. If the adapter ships a chat template that *differs* from the base's, or
  saved its own embeddings, the runtime says so in the load banner rather than
  quietly showing a prompt the adapter was never trained on.
- **It's transformers-only.** llama.cpp takes a GGUF-converted adapter over a GGUF
  model, which is a different artifact; a PEFT adapter over a checkpoint is what
  this handles, so the row doesn't appear for a GGUF model.

The placement, dtype and per-GPU limits above all still apply: the adapter rides
whatever split the base landed on. (A 12B base in bf16 spreads across both cards
here; the ~0.5 GB adapter is noise next to the 24 GB of weights.)

### Working on the UI

```bash
llm-workshop serve                  # backend on :8000
npm --prefix frontend run dev       # UI on :5173, proxies /api, hot reloads
npm --prefix frontend test          # segmentation logic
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

## Models

Drop models in `models/`, or point the scanner at libraries you already have.
`LLM_WORKSHOP_MODELS_DIR` takes a PATH-style list:

```bash
export LLM_WORKSHOP_MODELS_DIR=~/models:/mnt/big/gguf
llm-workshop models      # what the picker will show
llm-workshop serve       # http://127.0.0.1:8000
```

The scanner recognises GGUF files and Hugging Face checkpoint directories, and
handles the things a plain glob gets wrong:

- **Sharded GGUFs** (`model-00001-of-00003.gguf`) collapse into one model; only
  the first shard carries metadata.
- **Projectors** (`mmproj-*.gguf`) are the vision/audio encoder half of a VLM,
  not something you can chat with. They're identified by architecture, not
  filename, and attached to the model they belong to.
- **Checkpoint directories** need weights, not just a `config.json` — otherwise
  every tokenizer-only repo shows up as a model.
- **Chat templates** are read from `chat_template.jinja` first, falling back to
  `tokenizer_config.json`. As of transformers v5 the standalone file is often the
  only copy.

Parameter counts, quantisation and context length are read straight off disk —
from GGUF headers and safetensors headers — so nothing is loaded into memory to
list a model.

LoRA adapters are scanned the same way, from `loras/` or `LLM_WORKSHOP_LORAS_DIR`
(also a PATH-style list). A directory with an `adapter_config.json` is an adapter,
never a model to load on its own — see [LoRA adapters](#lora-adapters) above.

## Chat templates

`POST /api/models/{id}/render` turns a conversation into **the exact string the
model is fed** — format tags un-filtered, nothing cleaned up for display. Pass
`template` to render with a hand-edited template instead of the model's own; a
template that fails to compile comes back as a 422 with the line number, because
when you're editing a template by hand that's a normal event, not a server fault.

We render Jinja ourselves rather than calling `apply_chat_template`, for two
reasons: a GGUF model has no transformers tokenizer to call it on, and both
backends must go through the same renderer or the inspector would show you one
thing while the model is fed another. The environment is a deliberate replica of
transformers' own (sandboxed, `trim_blocks`, `lstrip_blocks`, the overridden
`tojson`, `raise_exception`, `strftime_now`, loopcontrols). `tests/test_template_parity.py`
compiles the same templates both ways and demands identical output, so the two
can't drift apart quietly.

### Tags the model doesn't actually know

The response marks every format tag in the rendered context as either `special`
(a real token in this model's vocabulary) or `unknown` (it *looks* like a control
tag, but the vocabulary has no such token — so it will be silently split into
several ordinary tokens).

This is not hypothetical. Apriel-1.6-15b's own chat template emits
`<|begin_system|>`, `<|begin_user|>` and `<|begin_assistant|>` on every single
turn, and **none of the three exist in its vocabulary** — while `<|end|>` and
`[BEGIN FINAL RESPONSE]`, in the same prompt, are real tokens. Finding that sort
of thing is what this tool is for, so it gets flagged rather than hidden.

## Token IDs

Pass `"tokenize": true` to `/render` (or POST text to `/tokenize`) and every
token comes back with its id, its piece, its byte offsets into the rendered text,
and whether the vocabulary considers it special. Because tags and tokens share an
offset space, each tag is annotated with what it *actually costs*:

```
[special] '<s>'                    = 1 token
[special] '[BEGIN FINAL RESPONSE]' = 1 token
[unknown] '<|begin_system|>'       = 6 tokens   <-- ' <' '|' 'begin' '_system' '|' '>'
[unknown] '<|begin_user|>'         = 6 tokens
[unknown] '<|begin_assistant|>'    = 7 tokens
```

A `special` tag should cost 1. Anything more means the model is reading your
format markers as prose.

GGUF models tokenize through `llama-tokenize`, which loads the model
`vocab_only` — 0.9 s and 360 MB even on an 8.8 GB checkpoint, because the weights
are never touched. It's the same tokenizer the model will actually run with, which
is the entire point; reimplementing BPE/SPM in Python to avoid the subprocess
would just be a new way to be wrong. transformers checkpoints use their own fast
tokenizer, with `add_special_tokens=False` — the template has already placed every
special token, and letting the tokenizer add its own on top is how prompts end up
with two BOS tokens.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | version, llama.cpp build status, model roots |
| `GET /api/models` | discovered models (summary) |
| `POST /api/models/refresh` | re-scan after dropping in a new model |
| `GET /api/models/{id}` | full detail: chat template, projector, raw metadata |
| `GET /api/models/{id}/chat-template` | the template verbatim, as `text/plain` |
| `GET /api/models/{id}/tokenizer` | special tokens, and the full control-token set |
| `POST /api/models/{id}/render` | conversation → raw prompt, tag spans, optional tokens |
| `POST /api/models/{id}/tokenize` | arbitrary text → token ids, pieces, offsets |
| `GET /api/devices` | the GPUs, and what is free on them right now |
| `GET /api/adapters` | discovered LoRA adapters, and which model each was trained on |
| `POST /api/models/{id}/load` | make a model resident (devices, dtype, ctx, lora; evicts the previous one) |
| `POST /api/models/{id}/chat` | generate, streaming tokens over SSE |
| `GET /api/runtime` | what's loaded, and whether it's generating |
| `POST /api/runtime/unload` · `/runtime/stop` | free the VRAM · cut a generation short |

Models are addressed by an opaque id that is looked up in the last scan, so a
path that was never discovered can't be addressed — path traversal is off the
table by construction.

Interactive docs at `/docs` while the server is running.

## Layout

```
scripts/install.sh        setup entry point (venv + deps + llama.cpp + UI)
scripts/build-llama.sh    llama.cpp build only; re-runnable
scripts/build-ui.sh       web UI build only
src/llm_workshop/
  gguf_header.py          fast GGUF header parser (see below)
  hf_meta.py              HF checkpoint metadata, without loading weights
  discovery.py            scanning, shard grouping, projector pairing
  registry.py             cached scan
  templating.py           the Jinja environment, tag detection
  tokenizer_info.py       special tokens, for both formats
  tokenization.py         token ids, pieces, offsets
  chat.py                 render + tokenize a conversation
  app.py                  FastAPI backend
  cli.py                  doctor / models / serve
frontend/                 React + Vite UI; built into frontend/dist
vendor/llama.cpp/         submodule, pinned
.llama/bin/               built llama.cpp binaries (gitignored)
models/                   local checkpoints and GGUFs (gitignored)
```

### Why a hand-rolled GGUF parser

`gguf.GGUFReader` materialises every metadata array as numpy objects, and one of
those arrays is the tokenizer vocabulary. On a 15B model that's 131k strings, and
reading one header costs **~5.5 seconds** — warm, from page cache. Scanning a
model directory with it is hopeless.

`gguf_header.py` mmaps the file and *skips* the array payloads it doesn't need
instead of building objects from them. Same file, same metadata, **37 ms** — about
150x faster. We still take the quantisation enums from the `gguf` package, since
those gain new members over time.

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
