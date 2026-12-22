# SolarRenderer 量化推理与 24GB 显卡使用指南（`custom` 分支）

本文档集中说明 `custom` 分支在 `scripts/render.py` 和 `scripts/prepare_h3.py` 中新增的 **Headless ComfyUI 量化通路**、各量化档位差异、CUDA / 显卡架构选型建议，以及 `custom` 分支的自定义渲染参数。

---

## 一、核心特性：单参数切换满血版与量化版

`scripts/render.py` 通过 `--quant` 单参数控制推理后端：

- **`--quant none`（默认）**：走原版 Diffusers 满血 BF16 通路，行为与上游完全一致。
- **`--quant <preset>`**：进程内以 **Headless 方式直接调用 ComfyUI 引擎**（无需启动 ComfyUI 网页或 HTTP 服务），启用 `DynamicVRAM (comfy-aimdo)` 按层动态换页，在 **24GB 显卡**上可跑完完整 **158 帧（6.6s, 1344×768）** 渲染。

`custom` 分支的所有扩展参数在满血版与量化版中均完全兼容：
- `--ref img1.png [img2.png ...]`：自由参考图（`frames=None`，在 prompt 中以 `<Picture 1>`、`<Picture 2>` 引用）
- `--ref-short-edge N`：覆盖自由参考图短边上限（32 的正倍数，如 `1024`，默认 `2048`）
- `--frames N`：精确帧数，需满足 `17n + 5 >= 22`（如 `73`、`107`、`124`、`158`；与 `--seconds` 互斥）
- `--causal`：流式分块渲染（量化通路下同样支持 `--ref` 与 `--forwards`）
- `scripts/prepare_h3.py --source <本地路径>`：软链复用本地已有模型目录，不重复下载、不修改源目录

---

## 二、环境准备（仅量化模式需要）

1. 在 `SolarRenderer` 同级目录（或任意路径，通过 `--comfyui-dir` / 环境变量 `COMFYUI_DIR` 指定）拉取 ComfyUI（需 `v0.30.0+`，含 MiniMax-H3 支持）：

```bash
git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git ../ComfyUI
```

2. 在当前 Python 环境中安装 ComfyUI 所需轻量依赖（使用 `--upgrade-strategy only-if-needed` 避免改动现有的 `torch` / `diffusers` / `transformers`）：

```bash
pip install --upgrade-strategy only-if-needed \
    comfy-kitchen==0.2.44 comfy-aimdo==0.6.2 \
    torchsde sentencepiece scipy blake3 "simpleeval>=1.0.0" \
    "aiohttp>=3.11.8" "yarl>=1.18.0" "kornia>=0.7.1" spandrel \
    "pydantic~=2.0" "pydantic-settings~=2.0" alembic "SQLAlchemy>=2.0.0"
```

---

## 三、权重准备与运行命令

### 1. 准备量化权重

量化单文件存放在 `<dir>/comfy/{diffusion_models,text_encoders,vae}/`，**可与满血 BF16 Diffusers 目录共存于同一个 `--dir`**（如果本地已有 ComfyUI 模型目录，可加 `--source /path/to/ComfyUI/models` 软链复用）：

```bash
# 下载（或软链）24GB 推荐组合 int8_nvfp4
python scripts/prepare_h3.py --dir ./MiniMax-H3 --quant int8_nvfp4

# 如果想在 cu12x + 40系/H20 上测试 fp8（会直接复用已下载的 Text Encoder 和 VAE，仅补下 DiT）
python scripts/prepare_h3.py --dir ./MiniMax-H3 --quant fp8
```

### 2. 运行渲染（`--quant` 单参数切换）

```bash
# 1. 满血版（默认 --quant none，原命令不变）
python scripts/render.py --h3 ./MiniMax-H3 \
    --control weights/solarrenderer_control_lora.safetensors \
    --fewstep weights/solarrenderer_4step_lora.safetensors \
    --structure examples/sem-highway_synthwave/structure.mp4 \
    --first examples/sem-highway_synthwave/first.png \
    --prompt examples/sem-highway_synthwave/prompt.txt \
    --out render_full.mp4

# 2. 量化版（只需多加一个 --quant 参数）
python scripts/render.py --h3 ./MiniMax-H3 --quant int8_nvfp4 \
    --control weights/solarrenderer_control_lora.safetensors \
    --fewstep weights/solarrenderer_4step_lora.safetensors \
    --structure examples/sem-highway_synthwave/structure.mp4 \
    --first examples/sem-highway_synthwave/first.png \
    --prompt examples/sem-highway_synthwave/prompt.txt \
    --out render_quant.mp4
```

---

## 四、量化预设对比表

所有量化预设的 DiT 均采用 **Pruned Ref2VA** 权重（把占总参数约 40% 的每层 AdaLN 调制权重无损压缩成共享查找表 `adaln_t_table`，与 SolarRenderer 的 312 个 QKVO/FFN LoRA 权重 100% 兼容），VAE 默认使用 `minimax_h3_video_vae_fp16.safetensors`（~4.85 GB）。

| `--quant` | DiT（`diffusion_models`） | Text Encoder（`text_encoders`） | 定位与特点 |
| :--- | :--- | :--- | :--- |
| `none` *(默认)* | Diffusers 满血 Ref2VA BF16 (~66 GB) | Qwen3-VL-32B BF16 (~64 GB) | 原版满血参考实现（大显存卡） |
| `int8_nvfp4` | `minimax_h3_ref2va_pruned_int8_convrot` (~19.5 GB) | `qwen3vl_32b_minimax_h3_nvfp4_awq` (~14.6 GB) | **24GB 显卡综合推荐**：画质最高 + 文本编码器可整块驻留 24GB |
| `int8` | `minimax_h3_ref2va_pruned_int8_convrot` (~19.5 GB) | `qwen3vl_32b_minimax_h3_int8_convrot` (~25.3 GB) | 对齐官方 `solarrenderer_low_memory.json`（建议 ≥64 GB 系统内存） |
| `fp8` | `minimax_h3_ref2va_pruned_fp8_scaled` (~19.5 GB) | `qwen3vl_32b_minimax_h3_nvfp4_awq` (~14.6 GB) | **`cu12x` + `sm_89+` 显卡最快方案**（不受 `cu130` 限制） |
| `w6a8` | `minimax_h3_ref2va_pruned_w6a8` (~14.9 GB) | `qwen3vl_32b_minimax_h3_nvfp4_awq` (~14.6 GB) | Comfy-Org 官方最紧凑组合，减少显存换页 |
| `int4_mixed` | `MiniMax_H3_Ref2VA_pruned_mixed_int4_int8_convrot` (~15.5 GB) | `qwen3vl_32b_minimax_h3_nvfp4_awq` (~14.6 GB) | Abiray 社区混合 INT4/INT8 ConvRot（适合 16–24GB 显卡） |
| `bf16` | `minimax_h3_ref2va_pruned_bf16` (~37.5 GB) | `qwen3vl_32b_minimax_h3_bf16` (~48.0 GB) | 通过 ComfyUI 跑单文件无损剪枝 BF16 |

---

## 五、`int8_nvfp4` vs `fp8`：精度、CUDA 版本与显卡架构选型

### 1. 核心维度对比表

> `int8_nvfp4` 与 `fp8` 共用相同的 Text Encoder（`nvfp4_awq`，不限 `cu130`、不限 Blackwell）和 VAE（`fp16`），**差异全部来自 DiT 主干**。

| 对比维度 | `--quant int8_nvfp4`（`int8_convrot`） | `--quant fp8`（`fp8_scaled`） | `--quant w6a8` / `int4_mixed` |
| :--- | :--- | :--- | :--- |
| **DiT 权重体积** | ~19.5 GB | ~19.5 GB | ~14.9 GB / ~15.5 GB |
| **量化机制** | 8-bit 均匀量化 + Hadamard 正交旋转（ConvRot） | FP8 E4M3（3-bit 尾数）+ per-tensor 缩放 | 6-bit/混合 4+8-bit 量化 |
| **生成画质 / 精度** | ⭐⭐⭐⭐⭐（最接近 BF16，抗离群值能力强） | ⭐⭐⭐⭐（高频细节与光影略逊于 `int8_convrot`） | ⭐⭐⭐⭐（更省显存，精度略低于 INT8） |
| **PyTorch CUDA 要求** | 需 **`cu130+`** 才启用原生 CUDA `int8_linear` 算子 | **不受 `cu130` 限制**（`cu12x` 直接走 `torch._scaled_mm` + Triton） | 建议 `cu130+`（`cu12x` 下走 fallback） |
| **在 `cu12x` 下的表现** | 退回 eager 分块计算，**能跑进 24GB 但较慢** | **满速硬件加速**（前提是 `sm_89+` 显卡） | 较慢，但权重更小、换页更少 |
| **显卡架构要求** | 无特殊架构限制（20/30/40/50 系及 H 系列均可） | 原生加速需 **`sm_89+`**（40 系 / H20 / H100 / 50 系）；3090 等 `sm_86` 会反量化为 BF16/FP16（能跑但无 FP8 提速） | 无特殊架构限制（不依赖 Blackwell） |
| **Comfy-Org 官方建议** | 首选推荐（有 `cu130` 时优先） | 无法升级 `cu130` 时的首选替代 | 16GB 卡或系统内存偏紧时可选 |

### 2. 按硬件与环境速查选型

| 你的显卡 | PyTorch CUDA | 优先诉求 | 推荐参数 |
| :--- | :--- | :--- | :--- |
| RTX 4090 / 4080 / 3090 / H20 / 5090 | **`cu130+`** | 画质与速度兼得 | **`--quant int8_nvfp4`**（或内存充足时 `--quant int8`） |
| RTX 4090 / 4080 / H20 / H100 / 5090（`sm_89+`） | **`cu12x`**（如 `cu128`） | 推理速度优先 | **`--quant fp8`** |
| RTX 4090 / 4080 / H20（`sm_89+`） | **`cu12x`**（如 `cu128`） | 画质优先（可接受较慢速度） | **`--quant int8_nvfp4`** |
| RTX 3090 / A100（Ampere `sm_86`/`sm_80`） | **`cu12x`** | 省显存跑通 | **`--quant int8_nvfp4`**（`fp8` 在 Ampere 上无算力提速） |
| 16GB 显卡或系统内存 < 64GB | 任意 | 极致降显存/少换页 | **`--quant w6a8`** 或 **`--quant int4_mixed`** |
| 80GB / 140GB 大显存卡 | 任意 | 无损基准画质 | **`--quant none`**（满血 Diffusers BF16） |

---

## 六、显存（VRAM）与系统内存（RAM）对比

> 说明：Stage 1（文本 + VAE 编码）与 Stage 2（DiT 采样）为**串行执行**，阶段之间会自动卸载模型并释放显存；Stage 2 时两个 SolarRenderer LoRA（`4step` 3.9 GB + `control` 3.9 GB，合计约 7.8 GB）需与 DiT 同时加载。

| `--quant` | 权重总下载体积<br>*(DiT + CLIP + VAE)* | 24GB 卡显存峰值<br>*(DynamicVRAM 换页)* | 大卡不限显存峰值<br>*(权重全驻留 GPU)* | 建议系统内存（RAM） | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`none`** *(满血 BF16)* | ~135 GB *(Diffusers)* | ❌ 无法运行 | ~75–85 GB | **≥ 128 GB** | 需 80GB+ 级大显存显卡 |
| **`bf16`** *(ComfyUI 剪枝)* | ~90.3 GB *(37.5+48.0+4.9)* | ❌ 不推荐（换页极慢） | ~52–60 GB | **≥ 96–128 GB** | 单文件无损剪枝版 |
| **`int8`** | ~49.7 GB *(19.5+25.3+4.9)* | **~14.5–21.4 GB** | Stage1 ~27–30 GB<br>Stage2 ~30–32 GB | **≥ 64 GB** | 官方低显存组合；CLIP 25.3 GB 在 24GB 卡上需走内存换页 |
| **`int8_nvfp4`** *(推荐)* | ~39.0 GB *(19.5+14.6+4.9)* | **~12.2–21.4 GB**<br>*(cu130 约 14.5 GB)* | Stage1 ~18–23 GB<br>Stage2 ~30–32 GB | **≥ 48–64 GB** | Stage 1 少占 ~10.7 GB；32GB 内存偏紧，64GB 稳妥 |
| **`fp8`** | ~39.0 GB *(19.5+14.6+4.9)* | **~14–20 GB** | Stage1 ~18–23 GB<br>Stage2 ~28–31 GB | **≥ 48–64 GB** | 内存需求同 `int8_nvfp4`；`cu12x` 下无 eager 显存尖峰 |
| **`w6a8` / `int4_mixed`** | ~34.4–35.0 GB *(14.9~15.5+14.6+4.9)* | **~12–18 GB**<br>*(可下探 16GB 卡)* | Stage1 ~18–23 GB<br>Stage2 ~25–28 GB | **≥ 32–48 GB** | DiT 再省 ~4.5 GB，对 32GB 内存机器最友好 |

> **`--causal` 长视频流式模式内存提示**：在 `1344×768` 分辨率下，6-chunk 的 causal KV cache 约占 **60–80 GB**；24GB 显卡跑 `--causal` 时需将 KV cache 放在主机内存（`--causal-cache cpu` 或 `auto`），此时建议系统内存 **≥ 128 GB**（或降低分辨率）。

---

## 七、量化模式附加参数

| 参数 | 说明 |
| :--- | :--- |
| `--comfyui-dir PATH` | 指定本地 ComfyUI 目录（默认依次查找 `$COMFYUI_DIR`、`./ComfyUI`、`../ComfyUI`、`~/ComfyUI`） |
| `--quant-unet / --quant-clip / --quant-vae` | 手动覆盖单个权重文件路径（可混搭任意兼容的 `.safetensors`） |
| `--max-vram-gb GB` | 硬性限制单进程显存上限并同步设置 DynamicVRAM 余量（适合在大卡上模拟小卡或多人共享卡；**真实 24GB 卡无需传入**，DynamicVRAM 会自动识别显存容量） |
| `--reserve-vram GB` | 透传给 ComfyUI 的 `--reserve-vram` |
| `--causal-cache {auto,gpu,cpu}` | 量化 `--causal` 模式下 6-chunk KV cache 存放位置（默认 `auto`） |
