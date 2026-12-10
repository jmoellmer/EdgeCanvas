# EdgeCanvas

EdgeCanvas is a personal research project exploring what Apple silicon can do for creative machine learning. The long-term goal is a native iPhone demo that works with my original artwork and runs entirely on-device.

## Research objective

What trade-offs in accuracy, latency, memory, and energy make an on-device creative workflow practical? The project starts with a small, reproducible matrix multiplication benchmark on my Mac Studio: PyTorch on CPU, PyTorch on MPS, and MLX on GPU. I'll verify that the backends agree before comparing performance, and keep measured energy separate from estimates.

All experiments use personal hardware, accounts, code, and data. Employer code, data, and infrastructure are out of scope.

## Six-month direction · December 2026–June 2027

1. **Python and MLX:** Finish the ZTM PyTorch course and publish a reproducible CPU/MPS/MLX benchmark.
2. **Metal:** Build a small GPU kernel and profile it with Xcode and Instruments.
3. **Efficient vision:** Compare a compact vision model before and after quantization, tracking quality, latency, and memory.
4. **Native deployment:** Build a SwiftUI prototype and run the model on my iPhone using supported Apple frameworks.
5. **Adaptation and thermals:** Test a small local model adaptation and document power and thermal behavior under sustained use.
6. **Reproducibility and demo:** Optimize the workflow, publish a technical report, and make a portfolio demo using my original artwork.

## Status · December 10, 2026

The project scaffold and system-info script are in place. Apple’s Command Line Tools are installed. The terminal currently reports Python 3.9.6, so the next setup step is to verify the script in an isolated Python 3.13 environment. No benchmark results yet.

## Next experiment

Once the system-info script runs, install MLX in the project environment and multiply two fixed `float32` matrices. Force evaluation with `mx.eval()` and compare the result with a known answer. Record the command, versions, and result in `docs/experiment-log.md`. The first run is a correctness check; timing comes after the equivalent PyTorch CPU and MPS tests are in place.