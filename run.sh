#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:-/workspace}"

set -euo pipefail
cd "${WORKDIR}/nlp_project_code"

LOG_PATH="./compare_run.log"
{
  echo "==> Training RNN"
  # python -m torch.distributed.launch --nproc_per_node=1 --use_env train_rnn.py

  echo "==> Training Transformer"
  # python -m torch.distributed.launch --nproc_per_node=1 --use_env train_transformer.py

  RNN_CKPT=$(python - <<'PY'
from config import Config
c = Config()
exp = f"{c.ATTENTION_TYPE}_LSTM_tf{c.TEACHER_FORCING_RATIO}_bs{c.BATCH_SIZE}_lr{c.LEARNING_RATE}"
print(f"./checkpoints/rnn/{exp}/best_model_{c.ATTENTION_TYPE}_{c.RNN_CELL_TYPE}.pt")
PY
)

  TRANS_CKPT=$(python - <<'PY'
from config import Config
c = Config()
exp = f"{c.POSITION_EMBEDDING}_{c.NORM_TYPE}_d{c.TRANS_D_MODEL}_l{c.TRANS_NUM_ENCODER_LAYERS}_bs{c.BATCH_SIZE}_lr{c.LEARNING_RATE}"
print(f"./checkpoints/transformer/{exp}/best_model.pt")
PY
)

  echo "==> Comparing models"
  python -m torch.distributed.launch --nproc_per_node=1 --use_env evaluate.py \
    --rnn-checkpoint "${RNN_CKPT}" \
    --transformer-checkpoint "${TRANS_CKPT}" \
    --output comparison_results.json

  echo "==> Done. Results: comparison_results.json"
} 2>&1 | tee "${LOG_PATH}"
