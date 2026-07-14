"""llm-workshop command line entry point."""

from __future__ import annotations

import argparse
import importlib.metadata
import subprocess
import sys

from . import paths

OK = "\033[1;32m✓\033[0m"
BAD = "\033[1;31m✗\033[0m"
MEH = "\033[1;33m!\033[0m"


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_python(failures: list[str]) -> None:
    v = sys.version_info
    mark = OK if v >= (3, 10) else BAD
    if v < (3, 10):
        failures.append("Python 3.10+ required")
    print(f"  {mark} python {v.major}.{v.minor}.{v.micro}  ({sys.executable})")


def _check_torch(failures: list[str]) -> None:
    try:
        import torch
    except ImportError:
        failures.append("torch is not installed — run scripts/install.sh")
        print(f"  {BAD} torch not installed")
        return

    print(f"  {OK} torch {torch.__version__}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram = props.total_memory / 1024**3
            print(f"  {OK} cuda:{i} {props.name}  {vram:.1f} GiB  sm_{props.major}{props.minor}")
    else:
        # Not fatal: the transformers backend still runs on CPU, just slowly.
        print(f"  {MEH} cuda unavailable — transformers will run on CPU")


def _check_python_stack(failures: list[str]) -> None:
    # soundfile and soxr are core: a model that can hear is no use if the tool
    # cannot read a WAV, or hands the encoder the wrong sample rate.
    for pkg in (
        "transformers",
        "tokenizers",
        "accelerate",
        "jinja2",
        "fastapi",
        "pillow",
        "soundfile",
        "soxr",
    ):
        version = _pkg_version(pkg)
        if version is None:
            failures.append(f"{pkg} is not installed — run scripts/install.sh")
            print(f"  {BAD} {pkg} not installed")
        else:
            print(f"  {OK} {pkg} {version}")

    for pkg, why in (("av", "video input"),):
        version = _pkg_version(pkg)
        if version is None:
            print(f"  {MEH} {pkg} not installed — {why} disabled")
        else:
            print(f"  {OK} {pkg} {version}")


def _check_llama(failures: list[str]) -> None:
    if not paths.LLAMA_SRC.joinpath("CMakeLists.txt").is_file():
        failures.append("vendor/llama.cpp is empty — run: git submodule update --init")
        print(f"  {BAD} llama.cpp source missing")
        return

    missing = [n for n in paths.LLAMA_BINARIES if not paths.llama_binary(n).is_file()]
    if missing:
        failures.append(f"llama.cpp not built ({', '.join(missing)}) — run scripts/build-llama.sh")
        print(f"  {BAD} llama.cpp not built: missing {', '.join(missing)}")
        return

    server = paths.llama_binary("llama-server")
    proc = subprocess.run([str(server), "--version"], capture_output=True, text=True, timeout=30)
    # llama-server prints its version banner on stderr.
    banner = (proc.stderr or proc.stdout).strip().splitlines()
    print(f"  {OK} llama.cpp {banner[0] if banner else 'unknown version'}")
    for line in banner[1:]:
        print(f"      {line.strip()}")
    print(f"  {OK} binaries in {paths.LLAMA_BIN}")

    # A CPU-only llama.cpp build is easy to end up with by accident (nvcc missing
    # at build time) and otherwise looks identical to a working one until it is
    # slow. Ask it what devices it can actually offload to.
    devices = subprocess.run(
        [str(paths.llama_binary("llama-cli")), "--list-devices"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    gpus = [
        line.strip()
        for line in devices.stdout.splitlines()
        if line.startswith(("  CUDA", "  Vulkan", "  ROCm", "  SYCL", "  Metal"))
    ]
    if gpus:
        for gpu in gpus:
            print(f"  {OK} offload device {gpu}")
    else:
        print(f"  {MEH} no GPU offload devices — llama.cpp was built CPU-only")


def _check_models() -> None:
    from .discovery import scan

    roots = paths.model_roots()
    for root in roots:
        if root.is_dir():
            print(f"  {OK} root {root}")
        else:
            print(f"  {MEH} root {root} does not exist yet")

    models = scan(roots)
    if models:
        broken = [m for m in models if m.error]
        print(f"  {OK} {len(models)} model(s) discovered")
        for m in broken:
            print(f"  {MEH} {m.path.name}: {m.error}")
    else:
        print(f"  {MEH} no models found — set LLM_WORKSHOP_MODELS_DIR to your model library")


def cmd_doctor(_args: argparse.Namespace) -> int:
    failures: list[str] = []

    print("\nenvironment")
    _check_python(failures)
    _check_torch(failures)

    print("\npython stack")
    _check_python_stack(failures)

    print("\nllama.cpp")
    _check_llama(failures)

    print("\nmodels")
    _check_models()

    print()
    if failures:
        print(f"{BAD} {len(failures)} problem(s):")
        for f in failures:
            print(f"    - {f}")
        return 1

    print(f"{OK} all good")
    return 0


def cmd_models(_args: argparse.Namespace) -> int:
    """List discovered models -- the CLI view of what the model picker will show."""
    from .registry import registry

    models = registry.all()
    roots = ", ".join(str(r) for r in registry.roots)
    if not models:
        print(f"No models found under: {roots}")
        print("Set LLM_WORKSHOP_MODELS_DIR to point at your model library.")
        return 0

    print(f"{len(models)} model(s) under {roots}\n")
    for m in models:
        size = f"{m.size_bytes / 1e9:.1f} GB"
        params = f"{m.parameters / 1e9:.1f}B" if m.parameters else "?"
        tags = [m.backend, m.quantization or "?", f"{params} params", size]
        if m.multimodal:
            tags.append("multimodal:" + "+".join(m.modalities))
        if m.error:
            tags.append(f"ERROR: {m.error}")
        print(f"  {m.id}  {m.name}")
        print(f"{'':14}{'  '.join(t for t in tags if t)}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "llm_workshop.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-workshop", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="verify the local install")
    doctor.set_defaults(func=cmd_doctor)

    models = sub.add_parser("models", help="list discovered models")
    models.set_defaults(func=cmd_models)

    serve = sub.add_parser("serve", help="run the web backend")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="reload on code changes")
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
