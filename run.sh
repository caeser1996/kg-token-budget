#!/usr/bin/env bash
# Reproduce everything from the repository root. CPU only; embedding takes roughly an hour on 4 cores.
set -euo pipefail
HF=https://huggingface.co
mkdir -p data work/emb work/bge work/gguf results
if [ ! -d data/hippo ]; then
  git clone https://github.com/OSU-NLP-Group/HippoRAG data/hippo
  git -C data/hippo checkout d5c8329422e0a0b834a15874545cb6a74b4f9b26
fi
get() { [ -s "$1" ] || curl -fL -o "$1" "$2"; }
get work/bge/model.onnx       $HF/BAAI/bge-small-en-v1.5/resolve/main/onnx/model.onnx
get work/bge/tokenizer.json   $HF/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json
get work/gguf/tokenizer.json  $HF/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/tokenizer.json
get work/gguf/qwen1.5b.gguf   $HF/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
for d in musique 2wikimultihopqa hotpotqa; do
  python code/units.py $d
  for u in query passage sentence; do python code/embed.py $d $u; done
done
for u in triple_gpt triple_llama; do python code/embed.py musique $u; done
python code/lossy.py | tee results/fidelity_musique.txt
for d in musique 2wikimultihopqa hotpotqa; do python code/main.py $d | tee results/retrieval_$d.txt; done
python code/stats.py musique 2wikimultihopqa hotpotqa | tee results/contrasts.txt
