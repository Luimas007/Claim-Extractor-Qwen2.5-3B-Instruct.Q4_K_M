"""
Claim & Keyword Extractor — GPU-accelerated local inference.

Preflight checks → GPU validation → inference → stats.
"""

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time


# ──────────────────────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────────────────────

HERE = os.path.dirname(os.path.abspath(__file__))

REQUIRED_FILES = {
    "model":   ("*.gguf",     "GGUF model file"),
    "prompt":  ("prompt.txt", "Prompt template"),
    "grammar": ("claim.gbnf", "GBNF grammar file"),
}


# ──────────────────────────────────────────────────────────────
#  Preflight checks
# ──────────────────────────────────────────────────────────────

def log_ok(msg: str) -> None:
    print(f"  [OK]    {msg}")


def log_warn(msg: str) -> None:
    print(f"  [WARN]  {msg}")


def log_fail(msg: str) -> None:
    print(f"  [FAIL]  {msg}")


def preflight() -> list[str]:
    """
    Run all preflight checks. Returns a list of fatal error strings.
    Non-fatal issues are printed as warnings.
    """
    errors: list[str] = []

    print("=" * 60)
    print("PREFLIGHT CHECKS")
    print("=" * 60)

    # -- Python version --
    py = platform.python_version()
    if sys.version_info >= (3, 9):
        log_ok(f"Python {py}")
    else:
        log_fail(f"Python {py} — need >= 3.9")
        errors.append(f"Python >= 3.9 required (found {py})")

    # -- llama-cpp-python --
    try:
        import llama_cpp  # noqa: F401
        log_ok(f"llama-cpp-python {llama_cpp.__version__}")

        # Check if CUDA support is compiled in
        try:
            from llama_cpp import llama_supports_gpu_offload
            if llama_supports_gpu_offload():
                log_ok("CUDA support compiled into llama-cpp-python")
            else:
                log_warn(
                    "llama-cpp-python built WITHOUT CUDA — will run on CPU only.\n"
                    "           Reinstall with: set CMAKE_ARGS=-DGGML_CUDA=on && pip install llama-cpp-python --force-reinstall"
                )
        except (ImportError, AttributeError):
            log_warn("Could not verify CUDA support in llama-cpp-python")

    except ImportError:
        log_fail("llama-cpp-python is NOT installed")
        errors.append(
            "llama-cpp-python not found. Install with:\n"
            "  set CMAKE_ARGS=-DGGML_CUDA=on\n"
            "  pip install llama-cpp-python"
        )

    # -- CUDA toolkit (nvcc) --
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            ver = subprocess.check_output(
                ["nvcc", "--version"],
                stderr=subprocess.STDOUT,
                text=True,
            )
            cuda_ver = [
                l for l in ver.splitlines() if "release" in l.lower()
            ]
            log_ok(f"CUDA toolkit found — {cuda_ver[0].strip() if cuda_ver else 'version unknown'}")
        except Exception:
            log_ok("CUDA toolkit found (version check skipped)")
    else:
        log_warn("nvcc not on PATH — CUDA toolkit may not be installed")

    # -- nvidia-smi (driver / GPU visibility) --
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            smi = subprocess.check_output(
                ["nvidia-smi",
                 "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                stderr=subprocess.STDOUT,
                text=True,
            ).strip()
            for line in smi.splitlines():
                log_ok(f"GPU detected: {line.strip()}")
        except Exception:
            log_warn("nvidia-smi present but query failed")
    else:
        log_warn("nvidia-smi not found — cannot verify GPU driver")

    # -- Required project files --
    for key, (pattern, label) in REQUIRED_FILES.items():
        if "*" in pattern:
            matches = glob.glob(os.path.join(HERE, pattern)) or glob.glob(os.path.join(HERE, "models", pattern))
            if matches:
                log_ok(f"{label}: {os.path.basename(matches[0])}")
            else:
                log_fail(f"{label}: no {pattern} found in {HERE} or models/")
                errors.append(f"Missing {label} ({pattern})")
        else:
            path = os.path.join(HERE, pattern)
            if os.path.isfile(path):
                log_ok(f"{label}: {pattern}")
            else:
                log_fail(f"{label}: {pattern} not found")
                errors.append(f"Missing {label} ({pattern})")

    print("=" * 60)
    return errors


# ──────────────────────────────────────────────────────────────
#  GPU verification (post-model-load)
# ──────────────────────────────────────────────────────────────

def verify_gpu(llm, n_gpu_layers: int) -> None:
    """Print GPU-offload status and abort if GPU was requested but unavailable."""
    from llama_cpp import llama_supports_gpu_offload

    print()
    print("GPU STATUS")
    print("-" * 60)

    gpu_compiled = llama_supports_gpu_offload()
    gpu_requested = (n_gpu_layers != 0)

    print(f"  Requested GPU layers : {n_gpu_layers}")
    print(f"  CUDA compiled in     : {'Yes' if gpu_compiled else 'No'}")

    if gpu_requested and gpu_compiled:
        print("  Backend              : GPU  [YES]")
    elif not gpu_requested:
        print("  Backend              : CPU (GPU explicitly disabled via --n_gpu_layers 0)")
    else:
        print("  Backend              : CPU  [FAIL]  (GPU offload failed!)")
        print()
        print("  !! llama-cpp-python was built WITHOUT CUDA support.")
        print("  !! Reinstall with:")
        print("       set CMAKE_ARGS=-DGGML_CUDA=on")
        print("       pip install llama-cpp-python --force-reinstall --no-cache-dir")
        print()
        print("  Or use a prebuilt wheel (faster):")
        print("       pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu122")
        sys.exit(1)

    print("-" * 60)


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────

def main() -> None:

    ap = argparse.ArgumentParser(
        description="Claim & Keyword Extractor — GPU-accelerated inference"
    )
    ap.add_argument("--text", help="Inline text to analyse")
    ap.add_argument("--file", help="Path to a text file to analyse")
    ap.add_argument(
        "--n_gpu_layers", type=int, default=-1,
        help="GPU layers to offload (-1 = all, 0 = CPU only)"
    )
    ap.add_argument(
        "--skip-preflight", action="store_true",
        help="Skip preflight checks"
    )

    args = ap.parse_args()

    # ── Preflight ─────────────────────────────────────────────
    if not args.skip_preflight:
        errors = preflight()
        if errors:
            print()
            print("FATAL — cannot continue:")
            for e in errors:
                print(f"  • {e}")
            sys.exit(1)
        print()
    
    # ── Lazy imports (after preflight so missing-package error is clear) ──
    from llama_cpp import Llama, LlamaGrammar  # noqa: E402

    # ── Resolve files ─────────────────────────────────────────
    gguf_path = (glob.glob(os.path.join(HERE, "*.gguf")) or glob.glob(os.path.join(HERE, "models", "*.gguf")) or [None])[0]
    if gguf_path is None:
        print("[FAIL] No GGUF model found in", HERE, "or under models/")
        sys.exit(1)

    prompt_text = open(
        os.path.join(HERE, "prompt.txt"), encoding="utf-8"
    ).read()

    grammar = LlamaGrammar.from_string(
        open(os.path.join(HERE, "claim.gbnf"), encoding="utf-8").read()
    )

    # ── Input text ────────────────────────────────────────────
    if args.file:
        input_source = os.path.abspath(args.file)
        text = open(args.file, encoding="utf-8").read()
    elif args.text:
        input_source = "<inline --text>"
        text = args.text
    else:
        input_source = "<stdin>"
        text = sys.stdin.read()

    # Combine prompt + article (cap at 4000 chars of article)
    full_input = prompt_text + text[:4000]

    # ── Load model ────────────────────────────────────────────
    print("LOADING MODEL")
    print("-" * 60)
    print(f"  Model file : {os.path.basename(gguf_path)}")
    print(f"  Input from : {input_source}")
    print(f"  GPU layers : {args.n_gpu_layers}")
    print("-" * 60)

    llm = Llama(
        model_path=gguf_path,
        n_ctx=4096,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )

    # ── GPU check ─────────────────────────────────────────────
    verify_gpu(llm, args.n_gpu_layers)

    # ── Tokenise input ────────────────────────────────────────
    input_tokens = len(llm.tokenize(full_input.encode("utf-8")))

    print()
    print("INFERENCE")
    print("-" * 60)
    print(f"  Input tokens (prompt + article) : {input_tokens}")
    print("  Generating...")

    # ── Inference ─────────────────────────────────────────────
    t_start = time.perf_counter()

    result = llm.create_chat_completion(
        messages=[{"role": "user", "content": full_input}],
        grammar=grammar,
        max_tokens=2048,
        temperature=0.0,
    )

    t_end = time.perf_counter()

    output_text = result["choices"][0]["message"]["content"]

    # ── Stats ─────────────────────────────────────────────────
    output_tokens = len(llm.tokenize(output_text.encode("utf-8")))
    elapsed = t_end - t_start
    tok_per_sec = output_tokens / elapsed if elapsed > 0 else 0.0

    print()
    print("INFERENCE STATS")
    print("-" * 60)
    print(f"  Input tokens  : {input_tokens}")
    print(f"  Output tokens : {output_tokens}")
    print(f"  Time          : {elapsed:.2f} s")
    print(f"  Speed         : {tok_per_sec:.2f} tokens/sec")
    print("-" * 60)

    # ── Pretty-print JSON output ──────────────────────────────
    print()
    print("JSON OUTPUT")
    print("=" * 60)
    print(json.dumps(json.loads(output_text), indent=2, ensure_ascii=False))
    print("=" * 60)


if __name__ == "__main__":
    main()