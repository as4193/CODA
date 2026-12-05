
### esp32s3: TFLite Micro + ESP-NN on the real chip

| machine | variant | m | identical to host TFLite | identical to QEMU | max abs(real - host) | latency ms (median) | p99 ms | cycles / Invoke | cycles per emulated instruction | arena B |
|---|---|---|---|---|---|---|---|---|---|---|
| machine-1-1 | int8-pc | 500 | 500/500 | 500/500 | 0 | 70.20 | 70.25 | 16847378 | 1.68 | 16428 |
| machine-1-1 | int8-pt | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16856089 | 1.68 | 16428 |
| machine-1-1 | w4a8 | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16855770 | 1.68 | 16428 |
| machine-2-1 | int8-pc | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16856080 | 1.68 | 16428 |
| machine-2-1 | int8-pt | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16856140 | 1.68 | 16428 |
| machine-2-1 | w4a8 | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16854991 | 1.68 | 16428 |
| machine-3-11 | int8-pc | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16856246 | 1.68 | 16428 |
| machine-3-11 | int8-pt | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16855284 | 1.68 | 16428 |
| machine-3-11 | w4a8 | 500 | 500/500 | 500/500 | 0 | 70.23 | 70.25 | 16856098 | 1.68 | 16428 |

### esp32s3-espdl: ESP-DL runtime with the .espdl model on the real chip

| machine | m | identical to esp-ppq simulator (one window at a time) | identical to simulator batch (score cache) | identical to QEMU | int8 outputs differing from simulator | mean shift vs FP32 | shift / TFLite int8-pc shift | q_hat | latency ms (median) | p99 ms | heap B | counter MHz by the Mac's clock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| machine-1-1 | 500 | 500/500 | 285/500 | 500/500 | 0 of 1216000 (max 0 LSB) | 3.301e-05 | 4.4x | 7.879e-05 | 3.022 | 3.041 | 51088 | 239.96 |
| machine-2-1 | 500 | 500/500 | 84/500 | 500/500 | 0 of 1216000 (max 0 LSB) | 3.917e-05 | 3.9x | 9.626e-05 | 3.215 | 3.249 | 51308 | 239.97 |
| machine-3-11 | 500 | 500/500 | 210/500 | 500/500 | 0 of 1216000 (max 0 LSB) | 9.473e-05 | 13.7x | 0.001328 | 3.022 | 3.042 | 50672 | 239.98 |

### Summary

| firmware on the real ESP32-S3 | runs | identical to host reference | identical to QEMU | flash B | memory B | latency ms (median of runs) |
|---|---|---|---|---|---|---|
| TFLite Micro + ESP-NN | 9 | 4500/4500 (host TFLite) | 4500/4500 | 404688 (image file) | arena 16428-16428 | 70.23 |
| ESP-DL | 3 | 1500/1500 (esp-ppq simulator, one window at a time); 579/1500 vs batch-simulated score cache | 1500/1500 | 1276016 (image file) | heap 50672-51308 | 3.022 |

- Latency = cycle counter (CCOUNT) / 240 MHz, around Invoke() / run() only (no serial transfer, no score computation).
- TFLM: 1.68 real clock cycles per emulated instruction (median).
- ESP-DL mean shift is 3.9x to 13.7x the TFLite int8-pc shift on these machines (emulated chip: 4.4x, 3.9x, 13.7x).
- Clock check: the cycle counter runs at 239.97 MHz measured with the Mac's clock.
- TFLM/ESP-NN: ALL scores bit-identical to host TFLite and all identical to QEMU.
- ESP-DL: ALL scores bit-identical to the esp-ppq simulator (one window at a time) and all identical to QEMU.
