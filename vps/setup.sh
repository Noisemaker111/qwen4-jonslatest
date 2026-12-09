#!/bin/bash
# One-time setup of the qwen4 login on the VPS (CPU work only; Colab is for GPU work): Python venv for gguf_splice.py
# and the hf CLI. job_scan.sh then fetches the models and builds llama.cpp itself.
set -e
cd /srv/qwen4
mkdir -p logs models
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip -q install -U pip numpy psutil "huggingface_hub[hf_xet]" > logs/pip.log 2>&1
venv/bin/hf version