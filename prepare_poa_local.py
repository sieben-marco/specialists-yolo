# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pillow>=10.0.0",
#   "tqdm>=4.66.0",
# ]
# ///
"""
Prepara e valida as fotos locais de Porto Alegre, empacotando-as em poa_800_raw.zip
para upload no Google Drive (/MyDrive/YOLO26_Annotator/).

Uso:
    uv run prepare_poa_local.py /caminho/para/pasta_fotos
    uv run prepare_poa_local.py /caminho/para/pasta_fotos --output poa_800_raw.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
HIGH_RES_THRESHOLD = 2480


def find_images(root: Path) -> list[Path]:
    # Busca recursivamente todas as imagens válidas ignorando arquivos ocultos
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."):
            files.append(p)
    return files


def make_unique_arcname(path: Path, root: Path, used_names: set[str]) -> str:
    # Evita colisão de nomes caso existam subpastas com arquivos homônimos
    candidate = path.name
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    rel_stem = "__".join(path.relative_to(root).with_suffix("").parts)
    ext = path.suffix.lower()
    candidate = f"{rel_stem}{ext}"
    idx = 1
    while candidate in used_names:
        candidate = f"{rel_stem}_{idx}{ext}"
        idx += 1
    used_names.add(candidate)
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate Porto Alegre images and package them into poa_800_raw.zip."
    )
    parser.add_argument(
        "source_dir",
        type=Path,
        help="Source directory containing raw Porto Alegre images (searched recursively).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("poa_800_raw.zip"),
        help="Output zip file path (default: poa_800_raw.zip).",
    )
    args = parser.parse_args()

    source_dir: Path = args.source_dir.expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"[ERROR] Directory not found: {source_dir}", file=sys.stderr)
        return 1

    images = find_images(source_dir)
    if not images:
        print(f"[ERROR] No images found in: {source_dir}", file=sys.stderr)
        return 1

    print(f"Found {len(images)} images in {source_dir}. Validating integrity...")

    valid_files: list[tuple[Path, str, int, int]] = []
    corrupted: list[tuple[Path, str]] = []
    used_names: set[str] = set()

    for img_path in tqdm(images, desc="Validating", unit="img"):
        try:
            # Verifica integridade dos bytes e lê dimensões respeitando orientação EXIF
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im)
                w, h = im.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid dimensions: {w}x{h}")
            arcname = make_unique_arcname(img_path, source_dir, used_names)
            valid_files.append((img_path, arcname, w, h))
        except Exception as exc:
            corrupted.append((img_path, str(exc)))

    if not valid_files:
        print("[ERROR] No valid images found!", file=sys.stderr)
        return 1

    output_zip: Path = args.output.expanduser().resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    # Usa ZIP_STORED porque JPEGs já são comprimidos (empacotamento muito mais rápido)
    print(f"\nPackaging {len(valid_files)} valid images into {output_zip} (ZIP_STORED)...")
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for img_path, arcname, _, _ in tqdm(valid_files, desc="Packaging", unit="img"):
            zf.write(img_path, arcname=arcname)

    max_sides = [max(w, h) for _, _, w, h in valid_files]
    high_res_count = sum(1 for side in max_sides if side >= HIGH_RES_THRESHOLD)
    zip_size_mb = output_zip.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 60)
    print("PACKAGING SUMMARY")
    print("=" * 60)
    print(f"Valid images          : {len(valid_files)}")
    print(f"Corrupted images      : {len(corrupted)}")
    print(f"High-res (>={HIGH_RES_THRESHOLD}px)  : {high_res_count} ({100.0 * high_res_count / len(valid_files):.1f}%)")
    print(f"Min longest side      : {min(max_sides)}px")
    print(f"Max longest side      : {max(max_sides)}px")
    print(f"Output file           : {output_zip}")
    print(f"ZIP size              : {zip_size_mb:.1f} MB")

    if corrupted:
        print("\n[WARNING] Corrupted files skipped:")
        for path, err in corrupted[:20]:
            print(f"  - {path}: {err}")
        if len(corrupted) > 20:
            print(f"  ... and {len(corrupted) - 20} more file(s).")

    print("\nNext step: upload this file to My Drive/YOLO26_Annotator/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
