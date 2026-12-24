# Measure energy, not just latency

Latency and model bytes do not establish energy per inference. The Performance Lab provides an optional instrument-triggered firmware mode, but no energy claims until an instrument records current and voltage on a real device.

## What to measure

1. Use the same board, CPU frequency, supply voltage, firmware core, memory placement and peripheral settings for each candidate. Keep radio and serial traffic out of the trigger windows. Note which power domain is measured: entire development board or module. Board regulators, LEDs and USB circuitry may add consumption. See [Espressif's current-measurement guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/current-consumption-measurement-modules.html).
2. Connect a suitable calibrated current/voltage instrument using its own safe wiring and voltage/current ratings. Identify an electrically safe, unused GPIO on your particular board and connect it to the instrument's high-impedance digital trigger input with the required common reference. Never use a power pin or drive an unverified peripheral; the script does not select a pin automatically. Power from one appropriate source; avoid backfeeding USB.
3. Build the [Performance Lab firmware](../examples/multitask_benchmark/README.md#performance-lab-99-profile-variant), adding both C++ flags `-DSEEDNET_ENERGY_GPIO=<verified spare GPIO number>` and `-DSEEDNET_ENERGY_PROFILE=<zero-based metadata index>`. Optional `-DSEEDNET_ENERGY_CALLS=4096` controls the number of predictions per pulse. Select the same number for every profile. This is a separate build, not the ordinary 99-profile latency firmware.
4. Collect instrument traces and 115200 baud serial output for six inference pulses interleaved with six active-loop reference pulses. Radio usage and other interrupts can vary; repeat for several runs, and ideally multiple boards. The firmware prints model, round and exact invocation count before each trigger pulse and the elapsed microseconds after it. Warm-up calls occur before the pulse. Capture from before the first rising edge to after the final falling edge; no serial logging inside the windows.
5. Export the trace to CSV with columns `t_s,v_v,i_a,trigger` (seconds, volts, amperes, digital 0/1). Use adequate sampling rate and record the instrument, range, sample rate, board supply point, board revision, and software version. Integrate with:

```bash
python tools/energy_report.py trace.csv serial.txt --out energy_results.json
```

The script rejects incomplete/mismatched windows and integrates instantaneous power (voltage × current) using trapezoids over the trigger window. Divide joules by invocation count. Report gross µJ/inference, mean and sample SD, and the active-loop reference separately. The reference is **not automatically subtracted**: active loops have different durations and operations. Do not equate development-board measurements with bare-chip energy. Record a trace's sample-period/edge uncertainty and instrument calibration. Do not use USB current displayed at low rate to infer microsecond transients.

## Reporting checklist

- Raw trace, serial window labels, instrument settings and firmware commit.
- Model shape, exact reference test result, held-out accuracy and byte accounting.
- Mean ± sample SD across repeated windows; gross energy and latency separately.
- Device setup and measurement domain; board/module limitations.
- No simulated or estimated energy presented as a measured value.

The trigger firmware is cross-compiled and the integration logic is unit-tested using known constant-power traces. Physical instrumentation remains necessary.
