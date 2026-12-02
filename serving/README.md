# Model server

The experiments used SGLang v0.5.20 serving `nvidia/Qwen3.6-35B-A3B-NVFP4` at revision `1355db6a`
(`engine.json`) with the launch flags in `flags.txt`, on one NVIDIA RTX PRO 4500 Blackwell (32 GB),
served as `cs2680-model` behind an OpenAI-compatible API. The flags file is the course's format (one or
more flags per line, `#` comments); the model path, served name, host, port and API key were set by the
course launcher. A plain equivalent:

```bash
python -m sglang.launch_server --model-path nvidia/Qwen3.6-35B-A3B-NVFP4 --revision 1355db6a052410cfd62085d94b58866fd0f2c3c5 \
  --served-model-name cs2680-model --host 0.0.0.0 --port 30000 --api-key "$KEY" \
  $(grep -v '^\s*#' flags.txt | tr '\n' ' ')
```

The harness reaches it through `FP_API_BASE` / `FP_API_KEY` (see `harness/run_task.py`).

`flags.txt` is a copy of the course repository's `assignment5/starter_code/engine/flags.txt`, which `docs/PREREG.md` names.
