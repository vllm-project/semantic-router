# Independent d3-nano sequences

Use the Q8_0 model with LAST pooling on an M1 Max, four threads,
llama-cpp-python 0.3.38 and the source FP32 readout. Run the three text
golden questions together (114, 108 and 106 tokens) and then three copies
of the 106-token difficulty question. Divide three by the median seconds
for `Decision3Model.run` over three calls after one warm-up.

| Device | Lengths | One row per decode (questions/s) | One decode (questions/s) | Change |
| --- | --- | ---: | ---: | ---: |
| CPU | Mixed | 2.021 | 2.017 | -0.2% |
| CPU | Equal | 2.073 | 2.070 | -0.1% |
| Metal | Mixed | 6.200 | 6.948 | +12.1% |
| Metal | Equal | 5.826 | 7.565 | +29.9% |

The probabilities matched exactly on each device. CPU throughput was
essentially unchanged. The Metal numbers are sensitive to system load.
These runs used one process at a time. An earlier Metal run concurrent
with a CPU benchmark was slower than the single-row baseline.

Each decode holds at most four distinct sequences and one context window's
worth of real tokens. Every sequence starts at position zero. A full batch
starts a new decode with cleared memory.
