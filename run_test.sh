#!/usr/bin/env bash
# One calibration, then three checks in separate processes. Output is saved to result.txt.
set -eu -o pipefail
export H="${H:-2048}" I="${I:-7168}"
rm -f torch_calib.json result.txt
{
  python3 -c 'import torch; print("torch", torch.__version__)'
  python3 blocks_torch.py calibrate 1 8 48
  for run in 1 2 3; do
    echo "--- check $run"
    python3 blocks_torch.py check 8 12 24
  done
} 2>&1 | tee result.txt
