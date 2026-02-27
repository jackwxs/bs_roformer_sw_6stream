# README2 - BS-Roformer ONNX / OpenVINO 导出流程

本文档给出在 Windows + Conda 环境下，将 `BS-Rofo-SW-Fixed.ckpt` 导出为 ONNX 与 OpenVINO(FP16) 的可复现步骤。

## 1) 创建 Conda Python 环境

```powershell
conda create -y -n mss_onnx_openvino python=3.10
conda activate mss_onnx_openvino
python -m pip install --upgrade pip
```

安装导出所需依赖：

```powershell
pip install torch torchaudio onnx onnxruntime openvino ml_collections omegaconf pyyaml numpy beartype einops librosa demucs loralib rotary_embedding_torch onnxscript tqdm soundfile
```

可选检查：

```powershell
python -c "import torch,openvino,onnx; print('torch',torch.__version__)"
```

## 2) 导出 ONNX（推荐 opset 18）

在 PowerShell 里先设置 UTF-8 输出，避免 Windows 控制台编码导致导出过程异常：

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

执行导出：

```powershell
python export_to_onnx.py `
  --model_type bs_roformer `
  --config_path BS-Rofo-SW-Fixed.yaml `
  --checkpoint_path BS-Rofo-SW-Fixed.ckpt `
  --output_path models/BS-Rofo-SW-Fixed_op18.onnx `
  --opset_version 18 `
  --force_cpu
```

导出后通常会生成：
- `models/BS-Rofo-SW-Fixed_op18.onnx`
- `models/BS-Rofo-SW-Fixed_op18.onnx.data`

## 3) 修复 ONNX 节点顺序（当出现 `val_909` 拓扑排序错误时）

若导出阶段报错：
`Nodes in a graph must be topologically sorted ... input 'val_909' ...`
请执行下面脚本修复并输出最终可用 ONNX：

```powershell
python -c "import collections,onnx;in_p='models/BS-Rofo-SW-Fixed_op18.onnx';out_p='models/BS-Rofo-SW-Fixed.onnx';out_d='BS-Rofo-SW-Fixed.onnx.data';m=onnx.load(in_p,load_external_data=True);g=m.graph;n=list(g.node);prod={};
for i,x in enumerate(n):
  [prod.setdefault(o,i) for o in x.output if o];
ind=[0]*len(n);adj=[[] for _ in n];
for j,x in enumerate(n):
  d=set(prod[i] for i in x.input if i and i in prod and prod[i]!=j);ind[j]=len(d);[adj[p].append(j) for p in d];
q=collections.deque([i for i,v in enumerate(ind) if v==0]);ord=[];
while q:
  i=q.popleft();ord.append(i);
  for j in adj[i]:
    ind[j]-=1;
    if ind[j]==0:q.append(j);
assert len(ord)==len(n),'topo sort failed';
del g.node[:];g.node.extend([n[i] for i in ord]);
onnx.save_model(m,out_p,save_as_external_data=True,all_tensors_to_one_file=True,location=out_d,size_threshold=1024);m2=onnx.load(out_p,load_external_data=True);onnx.checker.check_model(m2);print('ONNX OK ->',out_p)"
```

如果第 2 步未报上述错误，也建议最终保留统一命名：
- `models/BS-Rofo-SW-Fixed.onnx`
- `models/BS-Rofo-SW-Fixed.onnx.data`

## 4) 导出 OpenVINO FP16

```powershell
python export_to_openvino.py `
  --onnx_path models/BS-Rofo-SW-Fixed.onnx `
  --output_path models/BS-Rofo-SW-Fixed_fp16.xml `
  --compress_to_fp16 `
  --device CPU
```

导出成功后会得到：
- `models/BS-Rofo-SW-Fixed_fp16.xml`
- `models/BS-Rofo-SW-Fixed_fp16.bin`

## 5) 结果文件清单（推荐保留）

- `models/BS-Rofo-SW-Fixed.onnx`
- `models/BS-Rofo-SW-Fixed.onnx.data`
- `models/BS-Rofo-SW-Fixed_fp16.xml`
- `models/BS-Rofo-SW-Fixed_fp16.bin`

## 6) 常见问题

- `UnicodeEncodeError: 'gbk' codec ...`  
  先执行：`$env:PYTHONIOENCODING = "utf-8"`

- OpenVINO 报 `Input tensor isn't found for node "val_909"`  
  说明 ONNX 图存在拓扑顺序问题，先执行第 3 步修复 ONNX，再转 OpenVINO。

## 7) 推理运行参数（推荐模板）

### 7.1 Python（OpenVINO）模板

```powershell
conda activate mss_onnx_openvino

python openvino_infer_fast.py `
  --openvino_model_path models/BS-Rofo-SW-Fixed_fp16.xml `
  --config_path BS-Rofo-SW-Fixed.yaml `
  --input_path test.wav `
  --output_dir out-audio `
  --device CPU `
  --performance_hint THROUGHPUT `
  --num_threads 0 `
  --num_streams AUTO `
  --num_overlap 1
```

说明：
- `num_threads=0`、`num_streams=AUTO`、`workers=0` 属于“自动调度”参数，适合跨机器通用。
- `num_overlap=1` 通常最快；若更关注边界平滑，可改为 `2`。

### 7.2 C++（OpenVINO）模板

```powershell
cpp-demo\build_codex\Release\mss_openvino_fast.exe `
  --model_xml models\BS-Rofo-SW-Fixed_fp16.xml `
  --input_wav test.wav `
  --output_dir out-audio-cpp `
  --device CPU `
  --performance_hint THROUGHPUT `
  --num_threads 0 `
  --num_streams AUTO `
  --workers 0 `
  --num_overlap 1 `
  --no_progress
```

说明：
- C++ 当前实现已支持 6 stem 输出（`bass/drums/other/vocals/guitar/piano`）。
- 固定参数 `chunk_size/n_fft/hop_length/win_length` 需与模型匹配（本项目默认 `588800/2048/512/2048`）。

## 8) 本机实测（2026-02-27）

测试环境：`Intel i7-10700F (8C16T)`，输入 `test.wav`，C++ 异步双请求流水线，`num_overlap=1`。

- `LATENCY`：`Inference time = 272567 ms`，`Total time = 284627 ms`
- `THROUGHPUT`：`Inference time = 261894 ms`，`Total time = 272335 ms`

结论：
- 当前机器上 `THROUGHPUT` 比 `LATENCY` 快约 `3.9%`。
