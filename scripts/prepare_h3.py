"""Download MiniMax-H3 and point its modular pipeline at the local copy.

    python scripts/prepare_h3.py --dir ./MiniMax-H3

SolarRenderer reads the released Ref2VA transformer (``transformer_ref``), the Qwen3-VL text encoder, its processor and
tokenizer, and the video VAE. Training reads them through <dir>/ref2va, links that name the Ref2VA transformer
``transformer``. The repository's ``modular_model_index.json`` names every component by its Hub id; it is
rewritten to name the local directory, so encoding runs offline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

REPO = "MiniMaxAI/MiniMax-H3"
NEEDED = ["transformer_ref/*", "text_encoder/*", "tokenizer/*", "processor/*", "vae/*", "audio_vae/*", "scheduler/*",
          "audio_scheduler/*", "model_index.json", "modular_model_index.json", "LICENSE"]


def localize(directory: Path) -> None:
    index = directory / "modular_model_index.json"
    spec = json.loads(index.read_text())
    for value in spec.values():
        if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict):
            value[2]["pretrained_model_name_or_path"] = str(directory)
    index.write_text(json.dumps(spec, indent=2) + "\n")


def ref2va_layout(directory: Path) -> Path:
    """<dir>/ref2va: the Ref2VA transformer as ``transformer`` beside the VAEs and processors - the layout training
    reads (model.checkpoint_path in configs/), made of links into the download."""

    root = directory / "ref2va"
    root.mkdir(exist_ok=True)
    for name, target in (("transformer", "transformer_ref"), ("vae", "vae"), ("audio_vae", "audio_vae"),
                         ("processor", "processor"), ("tokenizer", "tokenizer"), ("scheduler", "scheduler")):
        link = root / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(Path("..") / target)
    return root


def link_existing(source: Path, directory: Path) -> None:
    """Create a private local layout, leaving shared model files and indexes untouched."""
    source = source.resolve()
    if (source / "Ref2VA" / "modular_model_index.json").is_file():
        source = source / "Ref2VA"
    spec = json.loads((source / "modular_model_index.json").read_text())
    if directory.exists():
        raise FileExistsError(f"Destination already exists: {directory}; choose a new --dir")
    components = {}
    for value in spec.values():
        if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict):
            config = value[2]
            name = config.get("subfolder")
            if not name or Path(name).name != name:
                raise ValueError(f"Unsupported component subfolder: {name!r}")
            # A task-specific Ref2VA export may retain an unused transformer index.
            # Both transformer names must select its complete reference weights.
            target = source / ("transformer_ref" if name == "transformer" else name)
            if not target.is_dir():
                raise FileNotFoundError(target)
            components[name] = target
            config["pretrained_model_name_or_path"] = str(directory)
    for name in ("transformer_ref", "vae", "audio_vae", "text_encoder", "processor", "tokenizer", "scheduler"):
        if name not in components:
            raise ValueError(f"Missing required component: {name}")
    # Check shard references before creating the destination; no GPU or downloads needed.
    for target in components.values():
        for index in target.glob("*.index.json"):
            for shard in set(json.loads(index.read_text()).get("weight_map", {}).values()):
                if not (target / shard).is_file():
                    raise FileNotFoundError(target / shard)
    directory.mkdir(parents=True)
    for name, target in components.items():
        (directory / name).symlink_to(target, target_is_directory=True)
    (directory / "modular_model_index.json").write_text(json.dumps(spec, indent=2) + "\n")
    for name in ("model_index.json", "LICENSE"):
        if (source / name).is_file():
            (directory / name).symlink_to(source / name)


def _find_in_source(source: Path, subdir: str, filename: str) -> Path:
    for candidate in (
        source / subdir / filename,
        source / "models" / subdir / filename,
        source / "comfy" / subdir / filename,
        source / filename,
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not find {filename!r} under {source} (checked {subdir}/, models/{subdir}/, root)")


def prepare_comfy_quant(
    directory: Path,
    quant: str,
    *,
    source: Path | None = None,
    skip_download: bool = False,
) -> None:
    """Download or symlink ComfyUI single-file quantized weights into ``<dir>/comfy/``."""

    from solarwm.backends.minimax_h3.comfy_backend import QUANT_PRESETS

    preset = QUANT_PRESETS[quant]
    comfy_root = directory / "comfy"
    items = (
        ("diffusion_models", preset.unet_repo, preset.unet_remote, preset.unet_file),
        ("text_encoders", preset.clip_repo, preset.clip_remote, preset.clip_file),
        ("vae", preset.vae_repo, preset.vae_remote, preset.vae_file),
    )

    for subdir, repo_id, remote_path, filename in items:
        dest_dir = comfy_root / subdir
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename
        if dest.exists() or dest.is_symlink():
            print(f"[skip] already present: {dest}", flush=True)
            continue
        if source is not None:
            src_file = _find_in_source(source.resolve(), subdir, filename)
            dest.symlink_to(src_file)
            print(f"[link] {dest} -> {src_file}", flush=True)
        elif not skip_download:
            from huggingface_hub import hf_hub_download

            print(f"[download] {repo_id}/{remote_path} -> {dest}", flush=True)
            cached = Path(hf_hub_download(repo_id=repo_id, filename=remote_path)).resolve()
            dest.symlink_to(cached)
            print(f"[link] {dest} -> {cached}", flush=True)
        else:
            raise FileNotFoundError(f"Missing {dest} (--skip-download set)")

    print(f"Quantized MiniMax-H3 ({quant}) ready at {comfy_root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument(
        "--quant",
        default="none",
        choices=("none", "int8", "int8_nvfp4", "w6a8", "fp8", "int4_mixed", "bf16"),
        help="prepare ComfyUI quantized single-file weights under <dir>/comfy/ (default: none = full Diffusers BF16)",
    )
    parser.add_argument("--skip-download", action="store_true", help="only rewrite the index / verify an existing copy")
    parser.add_argument(
        "--source",
        type=Path,
        help="reuse a local H3 root/Ref2VA dir (or local ComfyUI models dir when --quant != none) via links",
    )
    args = parser.parse_args()
    directory = args.dir.resolve()
    if args.quant != "none":
        prepare_comfy_quant(directory, args.quant, source=args.source, skip_download=args.skip_download)
        return
    if args.source:
        link_existing(args.source, directory)
    elif not args.skip_download:
        from huggingface_hub import snapshot_download

        snapshot_download(REPO, local_dir=str(directory), allow_patterns=NEEDED)
    localize(directory)
    print(f"MiniMax-H3 ready at {directory}; training layout at {ref2va_layout(directory)}")


if __name__ == "__main__":
    main()
