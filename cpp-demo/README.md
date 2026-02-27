# C++ OpenVINO + FFTW Fast Inference Demo

This demo runs **bs_roformer OpenVINO IR** with a fast C++ pipeline:

`WAV -> FFTW STFT -> OpenVINO -> FFTW iSTFT -> overlap-add -> vocals/instrumental WAV`

## 1) Build (Windows, CMake)

From project root:

```powershell
conda activate mss_onnx_openvino
cd cpp-demo

$env:OpenVINO_DIR="C:\Users\admin\.conda\envs\mss_onnx_openvino\Lib\site-packages\openvino\cmake"

cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

The build links:
- `OpenVINO::runtime`
- `fftw-3.3.5-dll64/libfftw3f-3.lib`

The post-build step copies `libfftw3f-3.dll` next to the executable.

## 2) Run

```powershell
.\build\Release\mss_openvino_fast.exe `
  --model_xml ..\models\model_bs_roformer_ep_368_sdr_12.9628_fp16.xml `
  --input_wav ..\input\wavs\1.wav `
  --output_dir ..\output_cpp_fast `
  --device CPU `
  --performance_hint THROUGHPUT `
  --num_threads 16 `
  --num_streams AUTO `
  --workers 6 `
  --fftw_threads 1 `
  --num_overlap 2
```

Outputs:
- `*_vocals.wav`
- `*_instrumental.wav`

## 3) Speed Tuning

- `--num_overlap 2`: faster than `4`, slight quality tradeoff.
- `--performance_hint THROUGHPUT`: better CPU utilization.
- `--num_threads <physical cores>`: start with `16` on a 16-thread CPU.
- `--num_streams AUTO`: let OpenVINO pick streams.
- `--workers <N>`: parallel chunk processing (`4~8` usually helps CPU usage a lot).
- `--fftw_threads 1`: usually best for small FFT size (`2048`) in this workload.
