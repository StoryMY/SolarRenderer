"""Unit tests for the headless ComfyUI quantized backend configuration and model resolution."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from solarwm.backends.minimax_h3.comfy_backend import (  # noqa: E402
    QUANT_CHOICES,
    QUANT_PRESETS,
    resolve_comfy_models,
    resolve_comfyui_dir,
)


def test_quant_presets_cover_all_non_none_choices() -> None:
    assert QUANT_CHOICES[0] == "none"
    assert set(QUANT_CHOICES[1:]) == set(QUANT_PRESETS)
    for name, preset in QUANT_PRESETS.items():
        assert preset.name == name
        assert preset.unet_file.endswith(".safetensors")
        assert preset.clip_file.endswith(".safetensors")
        assert preset.vae_file.endswith(".safetensors")


def test_resolve_comfyui_dir_explicit(tmp_path: Path) -> None:
    fake_comfy = tmp_path / "ComfyUI"
    (fake_comfy / "comfy").mkdir(parents=True)
    (fake_comfy / "comfy" / "sd.py").write_text("# stub\n", encoding="utf-8")
    assert resolve_comfyui_dir(fake_comfy) == fake_comfy.resolve()


def test_resolve_comfy_models_from_h3_comfy_dir(tmp_path: Path) -> None:
    preset = QUANT_PRESETS["int8_nvfp4"]
    h3_dir = tmp_path / "MiniMax-H3"
    comfy_dir = tmp_path / "ComfyUI"
    (h3_dir / "comfy" / "diffusion_models").mkdir(parents=True)
    (h3_dir / "comfy" / "text_encoders").mkdir(parents=True)
    (h3_dir / "comfy" / "vae").mkdir(parents=True)
    unet = h3_dir / "comfy" / "diffusion_models" / preset.unet_file
    clip = h3_dir / "comfy" / "text_encoders" / preset.clip_file
    vae = h3_dir / "comfy" / "vae" / preset.vae_file
    unet.write_bytes(b"u")
    clip.write_bytes(b"c")
    vae.write_bytes(b"v")

    resolved = resolve_comfy_models(quant="int8_nvfp4", h3_dir=h3_dir, comfyui_dir=comfy_dir)
    assert resolved.unet == unet.absolute()
    assert resolved.clip == clip.absolute()
    assert resolved.vae == vae.absolute()
    assert resolved.unet.suffix == ".safetensors"


def test_resolve_comfy_models_missing_suggests_prepare(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"prepare_h3\.py --dir .* --quant w6a8"):
        resolve_comfy_models(quant="w6a8", h3_dir=tmp_path / "H3", comfyui_dir=tmp_path / "ComfyUI")


def test_render_cli_defaults_to_quant_none(monkeypatch: pytest.MonkeyPatch) -> None:
    import render

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render.py",
            "--h3",
            "./MiniMax-H3",
            "--control",
            "c.safetensors",
            "--fewstep",
            "f.safetensors",
            "--structure",
            "s.mp4",
            "--prompt",
            "p.txt",
            "--out",
            "o.mp4",
        ],
    )
    args = render.parse()
    assert args.quant == "none"
    assert args.reserve_vram == 0.0
    assert args.causal_cache == "auto"
