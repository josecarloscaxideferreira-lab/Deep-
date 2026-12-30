## Claim

On the stated AMD EPYC 9V74 CPU setup (PyTorch 2.10.0+cpu, one thread,
H=2048, I=7168, float32, independent weights), operation-sum predictions
were within 6% at uncalibrated batch sizes 12 and 24 across three fresh
check processes. Whole-block execution was measured directly; no whole-block
prediction claim is made. GPU execution is unvalidated.

Per-operation FLOPs use fixed accounting conventions: rmsnorm 4 per element,
silu 4, multiply/add 1, matmul 2 per multiply-add. Reported `achieved_gbps`
is effective logical bandwidth (tensor read+write traffic), not hardware
memory bandwidth.