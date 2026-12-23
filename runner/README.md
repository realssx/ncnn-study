# nninsight_runner

Single-model vision benchmark for nninsight. It uses the same embedded param
data and option setup as ncnn's `benchmark/benchncnn.cpp`, but runs one model
per invocation and supports timed warmup/measure windows.

Build (Windows, MSVC + Ninja; adjust `NCNN_ROOT` / `NCNN_BUILD_DIR` as needed):

```powershell
cmake -S runner -B runner/build -G Ninja -DNCNN_ROOT="D:/tools/ncnn-src" -DNCNN_BUILD_DIR="D:/tools/ncnn-src/build-vulkan"
cmake --build runner/build --parallel 4
```

Example:

```powershell
nninsight_runner.exe --model resnet18 --backend vulkan --threads 8 --warmup 8 --loops 100
nninsight_runner.exe --model vgg16 --backend vulkan --warmup-sec 120 --measure-sec 60
```

The measured window's summary is printed in a benchncnn-compatible line so the
existing `nninsight.parse` logic can consume it.
