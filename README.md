# deep.py

Predicts the CPU run time of one feed-forward block at batch sizes that were
not measured, by interpolating between measured whole-block times.

    python3 deep.py selftest   # structure and pass/fail logic only
    python3 deep.py validate   # the claim run; writes report.json

## Claim being tested

Calibrated at batches 1, 8, 16, 32 and 48, every prediction at 12, 24 and 40
(and at 8, as a repeat) is within 10% across three fresh processes.

## Status

Not established. On a shared one-core Intel Xeon (PyTorch 2.10.0, CUDA build
on CPU, H=2048, I=7168), three of five runs passed. One failed with a worst
error of 25%, and one with 101% after the machine's speed changed between
processes. Five calibration points and batch 40 were chosen after an earlier
three-point version had been run, so treat these figures as exploratory.

For comparison, worst errors in the three passing runs were 5-10% for
interpolation, 15-19% for the nearest calibrated batch and about 70% for time
proportional to batch size.

An earlier version reported 6% on an AMD EPYC 9V74. That figure concerned the
sum of operations timed one at a time, not the block, and no report file was
committed.

This is a measurement script for one block on one machine. It is not a
serving simulator or a compiler, and no GPU has been tested.
