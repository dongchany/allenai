# Companion-Text 300M

This workspace bootstraps a 300M-class Companion-Text debug model on top of AllenAI OLMo-core.

## Layout

```text
scripts/prepare_companion_300m_toy_data.py   # Build a tiny Dolma2-tokenized toy corpus
scripts/prepare_dolma3_streaming_shard.py    # Stream and tokenize a small Dolma3 shard
scripts/train_companion_300m.py              # Local OLMo-core training entrypoint
```

Third-party AllenAI repositories are kept out of git. Clone them locally when setting up a new machine:

```bash
mkdir -p repos
git clone https://github.com/allenai/OLMo-core.git repos/olmo-core
git clone https://github.com/allenai/olmes.git repos/olmes
```

## Environment

```bash
uv venv .venv --python python3
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e repos/olmo-core
uv pip install --python .venv/bin/python transformers datasets
```

## OLMo-Core 300M Smoke Command

This is the command that was used to verify a random-init 300M-class model on two local GPUs:

```bash
.venv/bin/torchrun --nproc-per-node=2 \
  repos/olmo-core/src/examples/llm/train.py \
  companion-300m-smoke \
  --model-factory llama2_271M \
  --sequence-length 256 \
  --save-folder=/home/dong/workspace/tmp/allenai/checkpoints/300m/smoke \
  --work-dir=/home/dong/workspace/tmp/allenai/data/processed/pretrain/cache \
  --trainer.callbacks.lm_evaluator.enabled=false \
  --trainer.callbacks.downstream_evaluator.enabled=false \
  --trainer.no_checkpoints \
  --trainer.hard_stop='{value: 2, unit: steps}' \
  --data_loader.num_workers=0 \
  --data_loader.global_batch_size=2048 \
  --train_module.rank_microbatch_size=512 \
  --train_module.compile_model=false
```

## Checkpoint And Resume Test

First run with checkpoint saving:

```bash
rm -rf checkpoints/300m/resume-test

.venv/bin/torchrun --nproc-per-node=2 \
  repos/olmo-core/src/examples/llm/train.py \
  companion-300m-resume \
  --model-factory llama2_271M \
  --sequence-length 256 \
  --save-folder=/home/dong/workspace/tmp/allenai/checkpoints/300m/resume-test \
  --work-dir=/home/dong/workspace/tmp/allenai/data/processed/pretrain/cache \
  --trainer.callbacks.lm_evaluator.enabled=false \
  --trainer.callbacks.downstream_evaluator.enabled=false \
  --trainer.hard_stop='{value: 2, unit: steps}' \
  --trainer.metrics_collect_interval=1 \
  --data_loader.num_workers=0 \
  --data_loader.global_batch_size=2048 \
  --train_module.rank_microbatch_size=512 \
  --train_module.compile_model=false \
  --trainer.callbacks.checkpointer.save_interval=2 \
  --trainer.callbacks.checkpointer.ephemeral_save_interval=null \
  --trainer.callbacks.checkpointer.save_async=false
```

Then resume from the same save folder by increasing the hard stop:

```bash
.venv/bin/torchrun --nproc-per-node=2 \
  repos/olmo-core/src/examples/llm/train.py \
  companion-300m-resume \
  --model-factory llama2_271M \
  --sequence-length 256 \
  --save-folder=/home/dong/workspace/tmp/allenai/checkpoints/300m/resume-test \
  --work-dir=/home/dong/workspace/tmp/allenai/data/processed/pretrain/cache \
  --trainer.callbacks.lm_evaluator.enabled=false \
  --trainer.callbacks.downstream_evaluator.enabled=false \
  --trainer.hard_stop='{value: 4, unit: steps}' \
  --trainer.metrics_collect_interval=1 \
  --data_loader.num_workers=0 \
  --data_loader.global_batch_size=2048 \
  --train_module.rank_microbatch_size=512 \
  --train_module.compile_model=false \
  --trainer.callbacks.checkpointer.save_interval=2 \
  --trainer.callbacks.checkpointer.ephemeral_save_interval=null \
  --trainer.callbacks.checkpointer.save_async=false
```

## Project Training Script

Prepare a tiny local toy corpus:

```bash
.venv/bin/python scripts/prepare_companion_300m_toy_data.py
```

Run the project training entrypoint:

```bash
.venv/bin/torchrun --nproc-per-node=2 \
  scripts/train_companion_300m.py \
  companion-300m-toy \
  --train-data data/processed/pretrain/companion_300m_toy/train.npy \
  --save-folder checkpoints/300m/companion-300m \
  --work-dir data/processed/pretrain/cache \
  --sequence-length 512 \
  --global-batch-size 4096 \
  --rank-microbatch-size 512 \
  --max-steps 20 \
  --save-interval 10 \
  --metrics-interval 1 \
  --num-workers 0
```

Prepare a small Dolma3 shard instead of toy data:

```bash
.venv/bin/python scripts/prepare_dolma3_streaming_shard.py \
  --output-dir data/processed/pretrain/dolma3_300m_smoke \
  --train-tokens 8388608 \
  --validation-tokens 524288
```
