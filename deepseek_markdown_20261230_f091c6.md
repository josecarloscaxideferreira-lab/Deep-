# One block: run, count, time, predict operation sums

A feed-forward block is written once as ordinary Python (`ffn`). The same
function runs on real arrays, counts FLOPs and logical bytes on shapes alone,
times each operation, and predicts the sum of operation times at unmeasured
batch sizes on the same machine.

Primary file: `blocks_torch.py` (PyTorch; GPU if present, else CPU).
`blocks.py` is the earlier NumPy/CPU counterpart.

## What is claimed

**Validated claim (PyTorch CPU run, AMD EPYC 9V74, PyTorch 2.10.0+cpu,
one thread, H=2048, I=7168, float32, independent weights):**

Operation-sum prediction was **within 6%** at uncalibrated batches 12 and 24
across three fresh check processes. Calibrated batch 8 repeatability was
within 4% for the operation sum.

**Not claimed:** whole-block latency prediction. It was tested and rejected:
batch 12 errors were +11% to +12% in all three checks, and whole-block direct
measurement drifted up to 15% at calibrated batch 8. Whole-block time is
reported as a direct measurement only. GPU/CUDA and fp16/bf16 paths are
untested.

## Use

Fast validated configuration:

    export H=2048 I=7168
    python3 blocks_torch.py validate

`validate` deletes old calibration, runs `calibrate 1 8 48`, runs three fresh
`check 8 12 24` processes, applies the 10% rule, prints the verdict, and writes
`report.json`.

Manual use:

    python3 blocks_torch.py calibrate 1 8 48
    python3 blocks_torch.py check 8 12 24
    python3 blocks_torch.py check --json 8 12 24

Options: `H`, `I`, `DTYPE` (float32, float16, bfloat16), `SHARED=1`.
Calibration is bound to CPU model, device, torch/numpy version, H, I, dtype,
thread count and shared flag; mismatches and old formats are refused.

## Output

Per batch: operation sum (ms), direct whole-block time (ms), operation-sum
prediction error, whole-block drift at calibrated sizes, and `calibrated size`
or `interpolated` label.

Per operation: time, FLOPs, logical bytes, achieved GFLOP/s and GB/s, and
FLOP/byte intensity. Logical bytes are tensor read+write traffic, not DRAM
traffic; they are reported but not used in prediction.

`report.json` contains setup, calibration, all three checks, max holdout
operation-sum error, max calibrated operation-sum drift, max whole-block
drift, and the pass/fail verdict.

## Limits

- Predicts operation sums only, between batch sizes calibrated on the same
  machine and setup.
- One feed-forward block with random weights.
- Not a serving simulator, compiler, or new programming language.
- GPU, CUDA sync path, fp16/bf16 not tested here.