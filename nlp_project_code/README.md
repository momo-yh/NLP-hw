# Chinese-English Machine Translation Project

This project implements Chinese-English machine translation using both RNN-based and Transformer-based neural machine translation (NMT) models. It includes attention variants, decoding strategies, Transformer ablations, and optional fine-tuning of a pretrained model.

## Features

- RNN Seq2Seq with dot, multiplicative, and additive attention
- Transformer encoder-decoder with positional embedding and normalization ablations
- Greedy decoding and beam search
- BLEU-4 and precision-n metrics
- Optional fine-tuning with a pretrained model

## Project Structure

```
nlp_project_code/
  data/
    preprocessor.py
    vocabulary.py
    vocabulary_bpe_en.py
    vocabulary_bpe_zh.py
    dataloader.py
  models/
    rnn/
      attention.py
      encoder.py
      decoder.py
      seq2seq.py
    transformer/
      attention.py
      positional_encoding.py
      normalization.py
      encoder.py
      decoder.py
      transformer.py
  utils/
    metrics.py
    beam_search.py
    training_utils.py
  config.py
  train_rnn.py
  train_transformer.py
  finetune.py
  evaluate.py
  report.tex
  README.md
```

## Environment Setup

### Pip (recommended for local dev)

```bash
pip install -r requirements.txt
```

Notes:
- Requirements target CUDA builds of PyTorch. If you are on CPU, install a CPU-only PyTorch build first, then install the rest.
- Multi-GPU training uses DDP. See the usage section below.

### Docker (GPU)

From repo root:

```bash
docker build -t nlphw .
docker run --gpus all -it --rm -v ${PWD}:/workspace -w /workspace/nlp_project_code nlphw bash
```

Run the full compare pipeline inside the container:

```bash
bash /workspace/run.sh
```

Outputs:

- `nlp_project_code/comparison_results.json`
- `nlp_project_code/compare_run.log`

## Dataset

Default dataset (current in `config.py`) under `./AP0004_Midterm&Final_translation_dataset_zh_en/`:
- `train_100k.jsonl`
- `train_10k.jsonl`
- `valid.jsonl`
- `test.jsonl`

Each line: `{"en": "...", "zh": "...", "index": ...}`

Other available datasets:

Initial dataset under `./dataset/initial/`:
- `train_100k.jsonl`
- `train_10k.jsonl`
- `valid.jsonl`
- `test.jsonl`

Retranslated dataset under `./dataset/`:
- `train_100k_retranslated_hunyuan.jsonl`
- `train_mixed_v2.jsonl`
- `valid_retranslated_hunyuan.jsonl`
- `test_retranslated_hunyuan.jsonl`

Each line: `{"en": "...", "zh": "...", "index": ..., "zh_hy": ...}`

When switching datasets, update the dataset paths and `ZH_KEY` in `config.py` (`zh` vs `zh_hy`).

## Quick Start

All commands below are run from `nlp_project_code/`.

### Train RNN (DDP)

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py
```

Attention variants:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --attention dot
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --attention multiplicative
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --attention additive
```

Teacher forcing:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --teacher-forcing 1.0
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --teacher-forcing 0.0
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --teacher-forcing 0.5
```

Large dataset:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py --use-large --epochs 20
```

### Train Transformer (DDP)

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py
```

Positional embedding and normalization ablations:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --position-embedding sinusoidal
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --position-embedding learned
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --position-embedding relative
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --norm-type LayerNorm
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --norm-type RMSNorm
```

Hyperparameter sensitivity:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --batch-size 32
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --batch-size 64
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --batch-size 128
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --lr 0.0001
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --lr 0.0003
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --lr 0.0005
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --d-model 256 --num-layers 2
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --d-model 512 --num-layers 4
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --d-model 512 --num-layers 6
```

Large dataset with label smoothing:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py --use-large --label-smoothing --epochs 20
```

### Fine-tune Pretrained Model

The fine-tuning script runs in single GPU mode.

```bash
export HD_ENDPOINT="https://hf-mirror.com"
python finetune.py --use-large
```

### Evaluate Models

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env evaluate.py \
  --rnn-checkpoint ./checkpoints/rnn/best_model_dot_LSTM.pt

python -m torch.distributed.launch --nproc_per_node=1 --use_env evaluate.py \
  --transformer-checkpoint ./checkpoints/transformer/sinusoidal_LayerNorm_d512_l4_bs64_lr0.001/best_model.pt
```

Compare RNN vs Transformer:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env evaluate.py \
  --rnn-checkpoint ./checkpoints/rnn/best_model_dot_LSTM.pt \
  --transformer-checkpoint ./checkpoints/transformer/sinusoidal_LayerNorm_d512_l4_bs64_lr0.001/best_model.pt \
  --output comparison_results.json
```

## Experiments (Suggested)

- RNN attention comparison: dot vs multiplicative vs additive
- Teacher forcing ratio: 1.0 vs 0.5 vs 0.0
- Greedy vs beam search decoding (beam sizes 3, 5, 10)
- Transformer ablations: positional embedding x normalization
- Hyperparameter sensitivity: batch size, learning rate, model depth
- Dataset size impact: small vs large training sets

## Configuration

Edit `config.py` to adjust:

- Dataset paths
- Model dimensions
- Training hyperparameters
- Evaluation settings

## Outputs

Training outputs are saved to:

- `./checkpoints/rnn/`
- `./checkpoints/transformer/`

Each checkpoint directory contains:

- `best_model.pt` or `best_model_*.pt`
- `checkpoint_epoch_*.pt`
- `vocab_zh.json`, `vocab_en.json`
- `results.txt` (metrics and sample translations)

## Metrics

- BLEU-4 (NLTK)
- Precision-1/2/3/4
- Average inference time per sentence

## Notes

- DDP is required for training in the current scripts. Running on CPU may require code changes because the scripts call `torch.cuda.set_device` unconditionally.
- GRU is currently unused; LSTM is the default RNN cell.

## Troubleshooting

Out of memory:
- Reduce batch size
- Reduce model size
- Use gradient accumulation

Slow training:
- Use the small dataset for debugging
- Verify CUDA is available

Poor performance:
- Train longer
- Increase model capacity
- Tune learning rate and dropout

## License

MIT License
