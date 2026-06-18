# Claim Extractor — Local Inference

Extracts claims, keywords, and contradictions from news text as JSON using Qwen2.5-3B (GGUF).

## Setup

```bat
conda create -n claims python=3.10 -y
conda activate claims
```

**GPU (NVIDIA):**
```bat
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu122
```
> Replace `cu122` with your CUDA version (`nvcc --version` to check).

**CPU only:**
```bat
pip install llama-cpp-python
```

**Download Model:**
```bat
curl --create-dirs -L -o models\Qwen2.5-3B-Instruct.Q4_K_M.gguf https://huggingface.co/Luimas/claim-extractor-detective-qwen3b/resolve/main/Qwen2.5-3B-Instruct.Q4_K_M.gguf
```

## Run

```bat
python inference.py --file news.txt
```

CPU fallback:
```bat
python inference.py --file news.txt --n_gpu_layers 0
```

Inline text:
```bat
python inference.py --text "Your text here."
```
