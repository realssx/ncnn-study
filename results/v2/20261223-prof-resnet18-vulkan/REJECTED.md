# Rejected for profiling attribution

Do not use this run as evidence of layer breakdown or end-to-end performance.

Reasons:
- First telemetry sample at t=0.093 s already showed 86°C, 49.37 W and clock_event_reasons=0x20 (SW Thermal Slowdown); the GPU was hot before the run began. Post-run checks showed desktop/browser processes using the GPU; no nninsight_runner/Python process was left behind.
- warmup=0 placed shader/pipeline initialisation in the timed forward calls: NSUM mean 13.674 ms (min 3.147 / max 31.857 ms), while per-layer GPU timestamps summed to only 0.638 ms (4.67% of e2e).

The raw files are retained only as a methodology counter-example. Re-run Vulkan profiling later with a cool, idle GPU (verify start temp/0x20), warmup>=3 and loops>=5.
