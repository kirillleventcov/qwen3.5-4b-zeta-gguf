# Qwen3.5-4B-Zeta-GGUF

[MODEL LINK](https://huggingface.co/wasfox/qwen3.5-4b-zeta-gguf)

My fine-tuned Qwen3.5-4B for inline code (FIM) editing using the [Zeta dataset](https://huggingface.co/datasets/zed-industries/zeta) with [Unsloth](https://github.com/unslothai/unsloth). The process and all `notebooks/` are based on [Zeta Model](https://huggingface.co/zed-industries/zeta), so all credits for heavy lifting go to them. See `## Notes` for changes I performed specifically to make this work.

## Requirements

- NVIDIA GPU (Ampere+ recommended for bf16)
- Python 3.10+
- A [Hugging Face](https://huggingface.co/settings/tokens) token with access to [zed-industries/zeta](https://huggingface.co/datasets/zed-industries/zeta)

## Environment Variables

```bash
export HF_TOKEN="hf_..."              # Required — Hugging Face access token
export ANTHROPIC_API_KEY="sk-ant-..." # Optional — only needed for eval
```

## Steps

1. **SFT** — Run `sft.ipynb` end-to-end. Trains a LoRA on `unsloth/Qwen3.5-4B` and saves the merged model to `$BASE_DIR/sft-output`.
2. **DPO** — Run `dpo.ipynb` end-to-end. Loads the SFT output, applies DPO, and saves to `$BASE_DIR/dpo-output`. Optionally exports GGUF quantizations.

`BASE_DIR` defaults to `/workspace` or `~` if that's not available.

## Notes

The original training was on `Qwen2.5-Coder-7B`, a pure text model. `Qwen3.5-4B` is, however, a vision-capable architecture under the hood. This means TRL's `DPOTrainer` auto-detects it as a vision model and tries to process inputs through a multimodal pipeline, which breaks on the Zeta's text-only data. The workaround is a monkey-patch in `dpo.ipynb` that forces `is_vision_model = False` before dataset preparation. Similarly, the tokenizer on `Qwen3.5-4B` has a nested structure, so we unwrap it via `tokenizer.tokenizer` where a raw text tokenizer is needed (e.g. for sequence length filtering and passing to the DPO trainer).
