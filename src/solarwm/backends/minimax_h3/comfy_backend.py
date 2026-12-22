"""Headless ComfyUI execution backend for SolarRenderer quantized (and single-file) MiniMax-H3 models.

Runs ComfyUI's native MiniMax-H3 model loader, quantized operators (``int8_convrot``, ``w6a8``,
``fp8_scaled``, ``mixed_int4_int8_convrot``, ``nvfp4_awq`` text encoder), dynamic VRAM offloading,
and SolarRenderer's own ComfyUI LoRA/conditioning/causal logic directly inside ``scripts/render.py``
without starting a ComfyUI web server.
"""

from __future__ import annotations

import gc
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
FPS = 24
FRAMES = 158
LONG, SHOWN_LONG = 362, 158
STILL_FRAMES = 13
REF_IMAGE_SHORT_EDGE = 2048
CANVAS_MULTIPLE = 32
SHIFT_VIDEO, SHIFT_AUDIO = 12.0, 3.0
SILENCE = REPO_ROOT / "assets" / "h3_silence_153_158_170.safetensors"


@dataclass(frozen=True)
class QuantPreset:
    """Hugging Face source and ComfyUI model filenames for a quantized MiniMax-H3 preset."""

    name: str
    description: str
    unet_repo: str
    unet_remote: str
    clip_repo: str
    clip_remote: str
    vae_repo: str
    vae_remote: str

    @property
    def unet_file(self) -> str:
        return Path(self.unet_remote).name

    @property
    def clip_file(self) -> str:
        return Path(self.clip_remote).name

    @property
    def vae_file(self) -> str:
        return Path(self.vae_remote).name


QUANT_PRESETS: dict[str, QuantPreset] = {
    "int8": QuantPreset(
        name="int8",
        description="Official ComfyUI low-memory preset: pruned INT8 ConvRot DiT (~19.5 GB) + INT8 Qwen3-VL (~25.3 GB)",
        unet_repo="Comfy-Org/MiniMax-H3",
        unet_remote="diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        clip_repo="Comfy-Org/MiniMax-H3",
        clip_remote="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_remote="vae/minimax_h3_video_vae_fp16.safetensors",
    ),
    "int8_nvfp4": QuantPreset(
        name="int8_nvfp4",
        description="24GB GPU balanced preset: pruned INT8 ConvRot DiT (~19.5 GB) + NVFP4-AWQ Qwen3-VL (~14.6 GB, non-Blackwell OK)",
        unet_repo="Comfy-Org/MiniMax-H3",
        unet_remote="diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        clip_repo="Comfy-Org/MiniMax-H3",
        clip_remote="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_remote="vae/minimax_h3_video_vae_fp16.safetensors",
    ),
    "w6a8": QuantPreset(
        name="w6a8",
        description="24GB GPU compact preset: pruned W6A8 DiT (~14.9 GB) + NVFP4-AWQ Qwen3-VL (~14.6 GB)",
        unet_repo="Comfy-Org/MiniMax-H3",
        unet_remote="diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors",
        clip_repo="Comfy-Org/MiniMax-H3",
        clip_remote="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_remote="vae/minimax_h3_video_vae_fp16.safetensors",
    ),
    "fp8": QuantPreset(
        name="fp8",
        description="Fallback FP8 preset: pruned FP8-scaled DiT (~19.5 GB) + NVFP4-AWQ Qwen3-VL (~14.6 GB)",
        unet_repo="Comfy-Org/MiniMax-H3",
        unet_remote="diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        clip_repo="Comfy-Org/MiniMax-H3",
        clip_remote="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_remote="vae/minimax_h3_video_vae_fp16.safetensors",
    ),
    "int4_mixed": QuantPreset(
        name="int4_mixed",
        description="16-24GB GPU Abiray mixed INT4/INT8 ConvRot DiT (~15.5 GB) + NVFP4-AWQ Qwen3-VL (~14.6 GB)",
        unet_repo="Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot",
        unet_remote="MiniMax_H3_Ref2VA_pruned_mixed_int4_int8_convrot.safetensors",
        clip_repo="Comfy-Org/MiniMax-H3",
        clip_remote="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_remote="vae/minimax_h3_video_vae_fp16.safetensors",
    ),
    "bf16": QuantPreset(
        name="bf16",
        description="ComfyUI single-file pruned BF16 DiT (~37.5 GB) + BF16 Qwen3-VL (~48.0 GB)",
        unet_repo="Comfy-Org/MiniMax-H3",
        unet_remote="diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        clip_repo="Comfy-Org/MiniMax-H3",
        clip_remote="text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_remote="vae/minimax_h3_video_vae_fp16.safetensors",
    ),
}

QUANT_CHOICES = ("none", *QUANT_PRESETS.keys())


def resolve_comfyui_dir(explicit: str | Path | None = None) -> Path:
    """Locate a ComfyUI (>= v0.30.0) checkout for headless execution."""

    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("COMFYUI_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        REPO_ROOT / "ComfyUI",
        REPO_ROOT.parent / "ComfyUI",
        Path.home() / "ComfyUI",
    ])
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (resolved / "comfy" / "sd.py").is_file():
            return resolved
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not locate a ComfyUI installation (v0.30.0+ with MiniMax-H3 support). "
        f"Pass --comfyui-dir <path> or set COMFYUI_DIR. Searched: {searched}"
    )


def _find_model_file(
    explicit: str | None,
    subdir: str,
    filename: str,
    h3_dir: Path | None,
    comfyui_dir: Path,
) -> Path:
    if explicit:
        path = Path(explicit).expanduser().absolute()
        if not path.is_file():
            raise FileNotFoundError(f"Explicit {subdir} file not found: {path}")
        return path

    search_roots: list[Path] = []
    if h3_dir is not None:
        search_roots.append(h3_dir / "comfy")
        search_roots.append(h3_dir)
    search_roots.append(comfyui_dir / "models")

    tried: list[Path] = []
    for root in search_roots:
        for candidate in (root / subdir / filename, root / filename):
            tried.append(candidate)
            if candidate.is_file():
                # Preserve the symlink name (.safetensors) because ComfyUI dispatches on file extension.
                return candidate.absolute()

    raise FileNotFoundError(
        f"Missing quantized {subdir} file {filename!r}. Tried:\n  "
        + "\n  ".join(str(p) for p in tried)
    )


@dataclass(frozen=True)
class ResolvedComfyModels:
    unet: Path
    clip: Path
    vae: Path


def resolve_comfy_models(
    *,
    quant: str,
    h3_dir: str | Path | None,
    comfyui_dir: Path,
    unet_override: str | None = None,
    clip_override: str | None = None,
    vae_override: str | None = None,
) -> ResolvedComfyModels:
    if quant not in QUANT_PRESETS:
        raise ValueError(f"Unknown --quant preset {quant!r}; choose from {tuple(QUANT_PRESETS)}")
    preset = QUANT_PRESETS[quant]
    h3_path = Path(h3_dir).expanduser().resolve() if h3_dir else None
    try:
        unet = _find_model_file(unet_override, "diffusion_models", preset.unet_file, h3_path, comfyui_dir)
        clip = _find_model_file(clip_override, "text_encoders", preset.clip_file, h3_path, comfyui_dir)
        vae = _find_model_file(vae_override, "vae", preset.vae_file, h3_path, comfyui_dir)
    except FileNotFoundError as exc:
        target = str(h3_path) if h3_path else "./MiniMax-H3"
        raise FileNotFoundError(
            f"{exc}\n\nPrepare quantized weights with:\n"
            f"  python scripts/prepare_h3.py --dir {target} --quant {quant}"
        ) from exc
    return ResolvedComfyModels(unet=unet, clip=clip, vae=vae)


def _cuda_device_index(device: str) -> int | None:
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    return None


_BOOTSTRAPPED_COMFY: Path | None = None


def bootstrap_comfyui(
    comfyui_dir: Path,
    *,
    device: str = "cuda:0",
    reserve_vram_gb: float | None = None,
    max_vram_gb: float | None = None,
) -> None:
    """Mount ComfyUI onto ``sys.path``, parse its CLI args safely, and enable DynamicVRAM (comfy-aimdo)."""

    global _BOOTSTRAPPED_COMFY
    comfy_str = str(comfyui_dir)
    if comfy_str not in sys.path:
        sys.path.insert(0, comfy_str)
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    if _BOOTSTRAPPED_COMFY is not None:
        return

    dev_idx = _cuda_device_index(device)
    comfy_argv: list[str] = []
    if dev_idx is not None:
        comfy_argv.extend(["--cuda-device", str(dev_idx)])
    if reserve_vram_gb is not None and reserve_vram_gb > 0:
        comfy_argv.extend(["--reserve-vram", f"{float(reserve_vram_gb):.2f}"])

    # On PyTorch < cu130, ComfyUI disables comfy-kitchen's CUDA backend and leaves Triton off by default,
    # falling back to eager int8_linear which is much slower and allocates a large intermediate tensor.
    # Auto-enable Triton when available on cu12x so int8_convrot stays fast and memory-efficient.
    try:
        import importlib.util
        import torch as _torch_probe

        _cuda_ver = _torch_probe.version.cuda
        if _cuda_ver and tuple(int(p) for p in str(_cuda_ver).split(".")[:2]) < (13, 0):
            if importlib.util.find_spec("triton") is not None:
                comfy_argv.append("--enable-triton-backend")
    except Exception:  # noqa: BLE001
        pass

    saved_argv = sys.argv
    try:
        sys.argv = [saved_argv[0], *comfy_argv]
        import comfy.cli_args
    finally:
        sys.argv = saved_argv

    args = comfy.cli_args.args
    dynamic_wanted = comfy.cli_args.enables_dynamic_vram()
    aimdo_control = None
    if dynamic_wanted:
        try:
            import comfy_aimdo.control as aimdo_control

            simple_headroom = None if args.reserve_vram is None else int(args.reserve_vram * (1024 ** 3))
            aimdo_control.init(
                simple_vram_headroom=simple_headroom,
                nvml_pressure=not args.disable_nvml_pressure,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] comfy_aimdo init failed ({exc}); falling back to legacy ModelPatcher", flush=True)
            aimdo_control = None

    import torch
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher

    if dev_idx is not None and torch.cuda.is_available():
        torch.cuda.set_device(dev_idx)

    vram_headroom_gb = float(getattr(args, "vram_headroom", 0.0) or 0.0)
    if max_vram_gb is not None and max_vram_gb > 0 and torch.cuda.is_available():
        idx = dev_idx if dev_idx is not None else torch.cuda.current_device()
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        total_gb = total_bytes / (1024 ** 3)
        free_gb = free_bytes / (1024 ** 3)
        if max_vram_gb < total_gb:
            torch.cuda.set_per_process_memory_fraction(max_vram_gb / total_gb, device=idx)
            # Tell DynamicVRAM (comfy-aimdo) to keep enough free headroom for large activation buffers
            # (e.g. 158-frame 1344x768 qkv_proj can spike ~4-5 GB during eager int8_linear fallback).
            vram_headroom_gb = max(vram_headroom_gb, total_gb - max_vram_gb + 6.0)
            args.vram_headroom = vram_headroom_gb
            derived_reserve = max(0.0, free_gb - max_vram_gb * 0.42)
            mm.EXTRA_RESERVED_VRAM = max(mm.EXTRA_RESERVED_VRAM, int(derived_reserve * (1024 ** 3)))

    if aimdo_control is not None and mm.is_nvidia():
        devices = mm.get_all_torch_devices()
        headroom_bytes = int(vram_headroom_gb * (1024 ** 3))
        try:
            aimdo_ok = aimdo_control.init_devices((d.index, headroom_bytes) for d in devices)
        except TypeError:
            aimdo_ok = aimdo_control.init_devices(d.index for d in devices)
        if aimdo_ok:
            comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
            comfy.memory_management.aimdo_enabled = True
            _install_aimdo_teardown_guard()
            print(
                f"DynamicVRAM (comfy-aimdo) enabled (headroom={vram_headroom_gb:.1f} GB)",
                flush=True,
            )

    _install_eager_int8_linear_chunking()

    _BOOTSTRAPPED_COMFY = comfyui_dir


def _install_aimdo_teardown_guard() -> None:
    """Guard comfy-aimdo ``__del__`` hooks against interpreter-shutdown global teardown.

    During Python shutdown, ``comfy_aimdo.model_mmap.lib`` (and ``vram_buffer.lib``) can be
    cleared to ``None`` before cached instances are finalized, causing harmless stderr
    ``AttributeError: 'NoneType' object has no attribute 'model_mmap_deallocate'`` noise.
    """

    for mod_name, cls_name in (
        ("comfy_aimdo.model_mmap", "ModelMMAP"),
        ("comfy_aimdo.vram_buffer", "VRAMBuffer"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            orig_del = getattr(cls, "__del__", None)
        except Exception:  # noqa: BLE001
            continue
        if cls is None or orig_del is None or getattr(orig_del, "_solar_teardown_guarded", False):
            continue

        def _guarded_del(self: Any, _orig: Any = orig_del, _mod: Any = mod) -> None:
            if _mod.__dict__.get("lib") is None:
                return
            _orig(self)

        _guarded_del._solar_teardown_guarded = True  # type: ignore[attr-defined]
        cls.__del__ = _guarded_del  # type: ignore[method-assign]


def _install_eager_int8_linear_chunking(chunk_rows: int = 16384) -> None:
    """Row-chunk comfy-kitchen's eager ``int8_linear`` for huge sequence lengths (e.g. 158f on cu12x).

    Without cu130 CUDA kernels, comfy-kitchen's eager ``int8_linear`` materializes a full INT32 matmul
    plus a list of BF16 chunks and ``torch.cat`` (~16.8 GB peak for a single 158-frame ``qkv_proj``).
    Chunking along the independent token-row axis is mathematically identical and cuts that peak by ~11 GB.
    """

    try:
        import torch
        import comfy_kitchen as ck
        import comfy_kitchen.backends.eager.quantization as eager_q
    except Exception:  # noqa: BLE001
        return

    orig_fn = eager_q.int8_linear
    if getattr(orig_fn, "_solar_chunked", False):
        return

    def chunked_int8_linear(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        input_act: str | None = None,
        input_act_weight: torch.Tensor | None = None,
        input_act_eps: float = 0.0,
        residual: torch.Tensor | None = None,
        residual_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        k = int(x.shape[-1])
        m = x.numel() // max(k, 1)
        if m <= chunk_rows:
            return orig_fn(
                x=x,
                weight=weight,
                weight_scale=weight_scale,
                bias=bias,
                out_dtype=out_dtype,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
                input_act=input_act,
                input_act_weight=input_act_weight,
                input_act_eps=input_act_eps,
                residual=residual,
                residual_scale=residual_scale,
            )
        n = int(weight.shape[0])
        orig_shape = x.shape
        x_2d = x.reshape(m, k)
        res_2d = residual.reshape(m, n) if residual is not None else None
        out = torch.empty((*orig_shape[:-1], n), dtype=out_dtype, device=x.device)
        out_2d = out.reshape(m, n)
        for i in range(0, m, chunk_rows):
            end = min(i + chunk_rows, m)
            out_2d[i:end] = orig_fn(
                x=x_2d[i:end],
                weight=weight,
                weight_scale=weight_scale,
                bias=bias,
                out_dtype=out_dtype,
                convrot=convrot,
                convrot_groupsize=convrot_groupsize,
                input_act=input_act,
                input_act_weight=input_act_weight,
                input_act_eps=input_act_eps,
                residual=res_2d[i:end] if res_2d is not None else None,
                residual_scale=residual_scale,
            )
        return out

    chunked_int8_linear._solar_chunked = True  # type: ignore[attr-defined]
    eager_q.int8_linear = chunked_int8_linear
    eager_backend = getattr(ck.registry, "_backends", {}).get("eager")
    if eager_backend is not None and hasattr(eager_backend, "int8_linear"):
        eager_backend.int8_linear = chunked_int8_linear


def probe_video_info(path: str) -> tuple[int, float, int, int]:
    """Return ``(frame_count_at_source_fps, fps, width, height)`` via PyAV."""

    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or stream.base_rate or FPS)
        count = int(stream.frames or 0)
        if count <= 0:
            if stream.duration and stream.time_base:
                count = max(1, int(round(float(stream.duration * stream.time_base) * rate)))
            else:
                count = sum(1 for _ in container.decode(video=0))
        return count, rate, int(stream.width), int(stream.height)


def read_structure_video(path: str, num_frames: int, fps: int = FPS) -> Any:
    """Decode ``path`` and resample to ``fps``, returning ``[T, H, W, 3]`` float32 in ``[0, 1]``."""

    import av
    import numpy as np
    import torch

    with av.open(path) as container:
        stream = container.streams.video[0]
        src_fps = float(stream.average_rate or stream.base_rate or fps)
        need_src = int(math.ceil(num_frames * src_fps / fps)) + 4
        raw_frames: list[np.ndarray] = []
        for frame in container.decode(video=0):
            raw_frames.append(frame.to_ndarray(format="rgb24"))
            if len(raw_frames) >= need_src:
                break

    if not raw_frames:
        raise ValueError(f"No video frames decoded from {path}")

    if abs(src_fps - fps) < 1e-3:
        selected = raw_frames[:num_frames]
    else:
        selected = []
        for k in range(num_frames):
            idx = int(round(k * src_fps / fps))
            if idx >= len(raw_frames):
                break
            selected.append(raw_frames[idx])

    if len(selected) < num_frames:
        # Pad with last frame if container metadata slightly overestimated frame count.
        selected.extend([selected[-1]] * (num_frames - len(selected)))

    array = np.stack(selected[:num_frames], axis=0)
    return torch.from_numpy(array).float().div_(255.0)


def read_image_tensor(path: str) -> Any:
    """Read an image into a ComfyUI ``[1, H, W, 3]`` float32 tensor in ``[0, 1]``."""

    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as img:
        array = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(array.copy()).unsqueeze(0).float().div_(255.0)


def _resize_ref_image(image: Any, short_edge: int) -> tuple[Any, int, int]:
    """Scale a free reference image down (never up) to ``short_edge`` on its short side, rounded to 32."""

    import comfy.utils

    h, w = int(image.shape[1]), int(image.shape[2])
    scale = min(1.0, float(short_edge) / float(min(w, h)))
    tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    samples = image[:1, ..., :3].movedim(-1, 1)
    if (h, w) != (th, tw):
        samples = comfy.utils.common_upscale(samples, tw, th, "lanczos", "disabled")
    return samples.movedim(1, -1).clamp(0.0, 1.0), tw, th


def _patch_solarrenderer_lora(model: Any, lora_path: Path, strength: float = 1.0) -> Any:
    """Apply a released SolarRenderer LoRA safetensors file directly from ``lora_path``."""

    import comfy.lora
    import comfy.utils
    from comfyui.nodes import lora_patches

    lora = comfy.utils.load_torch_file(str(lora_path), safe_load=True)
    if not any(k.startswith("transformer_blocks.") for k in lora):
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        patches = comfy.lora.load_lora(lora, key_map)
    else:
        dm = model.model.diffusion_model
        inner = dm.blocks[0].attn.out_proj.weight.shape[1]
        ffn = dm.blocks[0].mlp.fc2.weight.shape[1]
        entries, key_map = lora_patches(lora, inner, ffn)
        patches = comfy.lora.load_lora(entries, key_map)
    patched = model.clone()
    missed = set(patches) - set(patched.add_patches(patches, strength))
    if missed:
        raise ValueError(f"{lora_path.name}: {len(missed)} modules found no weight in this model")
    return patched


class _ExtendedSilentSoundtrack:
    """Hold the audio stream at H3's encoded silence, extending past 170 frames when needed."""

    def __init__(self, silence_170f: Any, seed: int):
        self.base_silence = silence_170f  # [1, 32, 2, T_base]
        self.seed = int(seed)
        self.noise = None

    def _silence_for(self, length: int, edge: int = 20) -> Any:
        import torch

        columns = int(self.base_silence.shape[-1])
        if length <= columns:
            return self.base_silence[..., :length]
        mid = self.base_silence[..., columns // 2 : columns // 2 + 1].expand(
            *self.base_silence.shape[:-1], length - 2 * edge
        )
        return torch.cat(
            (self.base_silence[..., :edge], mid, self.base_silence[..., columns - edge :]), dim=-1
        ).contiguous()

    def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        import torch
        from comfy.ldm.minimax.model import time_shift_sigma

        video, audio = x[0], x[1]
        t = int(audio.shape[-1])
        clean = self._silence_for(t).to(audio.device, torch.float32)
        if self.noise is None or self.noise.shape != clean.shape:
            generator = torch.Generator("cpu").manual_seed(self.seed)
            self.noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32)
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", SHIFT_VIDEO))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", SHIFT_AUDIO))
        sigma_a = float(time_shift_sigma(sigma_v, shift_v, shift_a))
        held = ((1.0 - sigma_a) * clean + sigma_a * self.noise.to(clean.device)).to(audio.dtype)
        return executor([video, held], timestep, context, transformer_options, **kwargs)


def _write_mp4(frames_thwc: Any, out: str, fps: int = FPS) -> None:
    """Write ``[T, H, W, 3]`` float tensor in ``[0, 1]`` atomically to ``out``."""

    import imageio.v2 as imageio
    import numpy as np

    frames = frames_thwc
    if frames.ndim == 5:
        frames = frames[0]
    uint8 = (frames.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(Path(out).parent), suffix=".mp4", delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        imageio.mimwrite(
            str(tmp_path),
            [np.asarray(frame) for frame in uint8],
            fps=int(fps),
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _vram_stats_gb(device_idx: int | None) -> tuple[float, float]:
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    dev = device_idx if device_idx is not None else torch.cuda.current_device()
    alloc = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    reserved = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
    return alloc, reserved


def _reset_vram_stats(device_idx: int | None) -> None:
    import torch

    if torch.cuda.is_available():
        dev = device_idx if device_idx is not None else torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(dev)


def render_comfy(
    *,
    quant: str,
    h3: str | None,
    control: str,
    fewstep: str,
    structure: str,
    first: str | None,
    refs: list[str] | None,
    ref_short_edge: int,
    prompt_text: str,
    out: str,
    seed: int = 0,
    forwards: int = 4,
    causal: bool = False,
    frames: int = 0,
    seconds: float = 0.0,
    device: str = "cuda:0",
    comfyui_dir: str | None = None,
    unet_override: str | None = None,
    clip_override: str | None = None,
    vae_override: str | None = None,
    reserve_vram_gb: float | None = None,
    max_vram_gb: float | None = None,
    causal_cache: str = "auto",
) -> None:
    """End-to-end quantized SolarRenderer inference via headless ComfyUI."""

    resolved_comfy = resolve_comfyui_dir(comfyui_dir)
    models = resolve_comfy_models(
        quant=quant,
        h3_dir=h3,
        comfyui_dir=resolved_comfy,
        unet_override=unet_override,
        clip_override=clip_override,
        vae_override=vae_override,
    )
    bootstrap_comfyui(
        resolved_comfy, device=device, reserve_vram_gb=reserve_vram_gb, max_vram_gb=max_vram_gb
    )

    import torch
    import comfy.model_management as mm
    import comfy.patcher_extension
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent
    from comfyui.causal import SolarRendererCausalSampler
    from comfyui.nodes import _FastAttention, _fit, _shown, shifted_sigmas

    dev_idx = _cuda_device_index(device)
    print(
        f"[quant={quant}] ComfyUI={resolved_comfy}\n"
        f"  unet: {models.unet}\n"
        f"  clip: {models.clip}\n"
        f"  vae : {models.vae}",
        flush=True,
    )

    # Resolve canvas orientation and frame count matching scripts/render.py
    src_count, src_fps, src_w, src_h = probe_video_info(structure)
    width, height = (1344, 768) if src_w >= src_h else (768, 1344)
    held = int(src_count * FPS / src_fps)
    if frames and seconds:
        raise ValueError("--frames and --seconds cannot be used together")
    if frames:
        if frames < 22 or (frames - 5) % 17 != 0:
            raise ValueError(
                f"--frames must have the form 17n + 5 >= 22 (e.g. 22, 39, 56, 73, 90, 107, 124, 141, 158), got {frames}"
            )
        if held > 0 and frames > held:
            raise ValueError(f"--frames {frames} exceeds structure video length ({held} frames at {FPS} fps)")
        enc_frames, keep = frames, frames
    else:
        keep = min(round(seconds * FPS), held) if seconds else FRAMES
        enc_frames = max(min(17 * -(-(keep - 5) // 17) + 5, 17 * ((held - 5) // 17) + 5), FRAMES)
        keep = min(keep, enc_frames)

    # ------------------------------------------------------------------ Stage 1: encode text + reference latents
    t0 = time.perf_counter()
    _reset_vram_stats(dev_idx)

    structure_video = _fit(read_structure_video(structure, enc_frames, fps=FPS), width, height)
    ref_items: list[dict[str, Any]] = [
        _shown(structure_video if enc_frames <= LONG else structure_video[:SHOWN_LONG])
    ]
    still = None
    if first:
        still = _fit(read_image_tensor(first), width, height)
        ref_items.append(_shown(still.repeat(STILL_FRAMES, 1, 1, 1)))

    short_edge = int(ref_short_edge) if ref_short_edge > 0 else REF_IMAGE_SHORT_EDGE
    resized_refs: list[tuple[Any, int, int]] = []
    for ref_path in refs or ():
        resized, tw, th = _resize_ref_image(read_image_tensor(ref_path), short_edge)
        ref_items.append({"type": "image", "data": resized})
        resized_refs.append((resized, tw, th))

    with torch.no_grad():
        clip = comfy.sd.load_clip(
            ckpt_paths=[str(models.clip)],
            embedding_directory=None,
            clip_type=comfy.sd.CLIPType.MINIMAX,
            model_options={},
        )
        tokens = clip.tokenize(prompt_text, minimax_ref_items=ref_items)
        positive = clip.encode_from_tokens_scheduled(tokens)
        del clip, tokens, ref_items
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        vae_sd, vae_meta = comfy.utils.load_torch_file(str(models.vae), return_metadata=True)
        vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)
        del vae_sd
        keyframes: list[dict[str, Any]] = [{"resolved_frame_index": 0, "latent": vae.encode(structure_video)}]
        del structure_video
        if still is not None:
            keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(still)})
            del still

        ref_blocks: list[dict[str, Any]] = []
        for resized, tw, th in resized_refs:
            ref_blocks.append({
                "kind": "image",
                "latent_h": th // 16,
                "latent_w": tw // 16,
                "latent": vae.encode(resized),
            })
        del resized_refs

    cond_extra: dict[str, Any] = {"minimax_keyframes": keyframes}
    if ref_blocks:
        cond_extra["minimax_refs"] = ref_blocks
    positive = [[c[0], {**c[1], **cond_extra}] for c in positive]
    latent, _ = _empty_av_latent(width, height, enc_frames)

    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    enc_alloc, enc_res = _vram_stats_gb(dev_idx)
    print(
        f"encoded {enc_frames} frames ({width}x{height}) in {time.perf_counter() - t0:.0f} s "
        f"[peak VRAM: {enc_alloc:.2f} GB alloc / {enc_res:.2f} GB reserved]",
        flush=True,
    )

    # ------------------------------------------------------------------ Stage 2: DiT + LoRA + sampling
    _reset_vram_stats(dev_idx)
    model = comfy.sd.load_diffusion_model(str(models.unet), model_options={})
    model = _patch_solarrenderer_lora(model, Path(fewstep).expanduser().absolute(), strength=1.0)
    model = _patch_solarrenderer_lora(model, Path(control).expanduser().absolute(), strength=1.0)
    print("both SolarRenderer LoRAs patched onto ComfyUI model", flush=True)

    t1 = time.perf_counter()
    with torch.no_grad():
        if causal:
            cache_mode = {"cpu": "system memory", "system memory": "system memory", "gpu": "gpu"}.get(
                causal_cache, "auto"
            )
            (sampled_latent,) = SolarRendererCausalSampler().sample(
                model, positive, latent, seed, cache=cache_mode, steps=forwards
            )
        else:
            model = model.clone()
            model.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = (
                _FastAttention("auto")
            )
            silence = comfy.utils.load_torch_file(str(SILENCE))["silence_170f"].float().permute(1, 0, 2).unsqueeze(0)
            model.add_wrapper(
                comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                _ExtendedSilentSoundtrack(silence, seed),
            )
            guider = Guider_Basic(model)
            guider.set_conds(positive)
            sampler = comfy.samplers.sampler_object("lcm")
            sigmas = shifted_sigmas(forwards)
            noise = Noise_RandomNoise(seed)
            latent_work = latent.copy()
            latent_image = comfy.sample.fix_empty_latent_channels(
                guider.model_patcher,
                latent_work["samples"],
                latent_work.get("downscale_ratio_spacial", None),
                latent_work.get("downscale_ratio_temporal", None),
            )
            latent_work["samples"] = latent_image
            samples = guider.sample(
                noise.generate_noise(latent_work),
                latent_image,
                sampler,
                sigmas,
                denoise_mask=latent_work.get("noise_mask"),
                callback=None,
                disable_pbar=False,
                seed=noise.seed,
            )
            sampled_latent = {"samples": samples.to(mm.intermediate_device())}
    took = time.perf_counter() - t1

    samp_alloc, samp_res = _vram_stats_gb(dev_idx)
    del model, positive, latent
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # ------------------------------------------------------------------ Stage 3: Video VAE decode + MP4 write
    streams = sampled_latent["samples"]
    video_latent = streams.tensors[0] if getattr(streams, "is_nested", False) else streams
    with torch.no_grad():
        decoded = vae.decode(video_latent)
    del vae, sampled_latent, video_latent
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    if decoded.ndim == 5:
        decoded = decoded[0]
    _write_mp4(decoded[:keep], out, fps=FPS)
    print(
        f"sampled {forwards} steps in {took:.0f} s "
        f"[peak VRAM: {samp_alloc:.2f} GB alloc / {samp_res:.2f} GB reserved]; "
        f"wrote {keep} frames ({keep / FPS:.1f} s) to {out}",
        flush=True,
    )
