# Reported v11 fused-forward performance

User-supplied v11 Ascend 950 results with 28 Cube cores. Inputs/weights are BF16,
TileLang accumulation/compressed/state outputs are FP32. H=4096/7168,
(D,r,c)=(128,4,2)/(512,4,2)/(512,128,1), T=128/512/2048/8192,
and N=1 or four ragged sequences; processed lengths are zero.

Timings are steady-state NPU Event medians in microseconds. Compilation,
allocation and warmup are outside the TileLang timed callable; both prepare
and fused launches are included. The reference is the schema-bound operator
registered by the installed cann_ops_transformer_custom wheel. Native cache
mode is ring for small cases and paged linear when required by the block-size
limit. Exact server CANN/PyTorch versions, wheel commit and raw Event samples
were not provided with the CSV. These results are hardware observations, not
simulator estimates or an identical-output-contract comparison: native returns
BF16 compressed values and updates cache in place; TileLang also returns full
independent FP32 ring states and metadata.

| H | D/r | T | N | v10 us | v11 us | AscendC us |
|---:|---|---:|---:|---:|---:|---:|
|7168|128/4|128|1|13.91|14.01|27.68|
|7168|128/4|512|4|29.10|29.72|32.25|
|7168|128/4|2048|1|75.45|75.80|92.64|
|7168|512/4|512|4|63.43|63.59|68.00|
|7168|512/128|512|1|45.67|40.16|46.18|
|7168|512/128|512|4|52.01|45.69|45.51|

All 48 v11 hardware cases, including min/max ranges and the same-batch v10
baseline, are in performance.csv. 44 have a lower TileLang median; four are
higher: H4096/r128/T128/N4 (+19.45%, 24.237 vs 20.291 us),
H4096/r128/T512/N4 (+1.18%), H7168/r128/T512/N4 (+0.40%), and
H7168/r4/D512/T128/N4 (+5.16%). Only one case exceeds 10% slowdown.
These are performance-only observations, not per-case correctness certification.
This 48-case sweep should not be combined with the earlier 96-case v10 sweep.

v11 retains the r4 path and adds the r128 dataflow improvements introduced in
v10: pooled-block state reuse, row-distributed residual state, clipped halo,
and preparation of only unchanged state slots on the Vector grid. The new r128
softmax uses four independent reduction chains, vexpdif/vmula, and APE bounds
computed outside the VF; FP32 output and exact division remain.

A matched CANN9.2 Ascend950PR_9579 simulation at H7168/D512/r128/T512/N4,
28 Cube/56 AIV, measured summed recorded prepare+fused spans of 56.4097 us
for v10 and 49.2467 us for v11 (12.70% lower). This excludes host/launch gaps
and is not a hardware Event measurement. Six models/twelve launches passed
accuracy checks, including packed/huge-history/large-score and real long-branch
cases. Frozen-source JIT/cache and storage-budget checks passed. Integrated
device source is compared with that frozen v11 candidate. Full hardware
correctness coverage remains pending; the hardware performance CSV is retained here.

The integrated kernel's device source is checked against that frozen candidate.
The public API retains its input/output validation and output-buffer alias checks.
Run test_compressor.py on an NPU for regression coverage and use the existing
run_compressor correctness-gated runner for additional measurements. Its historical
suite/history/cache defaults can differ from this zero-history performance sweep;
matching T alone does not reproduce this table.
