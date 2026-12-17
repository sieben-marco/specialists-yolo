# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pyyaml>=6.0",
# ]
# ///
"""
Audita o arquivo final poa_annotated_dataset_ready.zip baixado do Google Drive
antes de levá-lo para o projeto de treinamento do modelo final unificado.

Verifica:
- Presença e conformidade estrita do data.yaml (0: pole, 1: tree, 2: wire)
- Pareamento 1:1 entre images/{train,val} e labels/{train,val}
- Proporção train (~85%) / val (~15%)
- Formato YOLO-seg (polígonos com >= 3 pares (x, y), coordenadas em [0, 1])
- Filtro anti-missing labels (>= 2 classes distintas por imagem)

Uso:
    uv run validate_final_zip.py poa_annotated_dataset_ready.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from collections import Counter
from pathlib import Path

import yaml

EXPECTED_NAMES = {0: "pole", 1: "tree", 2: "wire"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def normalize_names(raw_names: object) -> dict[int, str] | None:
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        try:
            return {int(k): str(v) for k, v in raw_names.items()}
        except (TypeError, ValueError):
            return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate poa_annotated_dataset_ready.zip (YOLO-seg format)."
    )
    parser.add_argument(
        "zip_path",
        type=Path,
        help="Path to poa_annotated_dataset_ready.zip.",
    )
    args = parser.parse_args()

    zip_path: Path = args.zip_path.expanduser().resolve()
    if not zip_path.exists():
        print(f"[ERROR] File not found: {zip_path}", file=sys.stderr)
        return 1

    errors: list[str] = []
    warnings: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names_in_zip = [n for n in zf.namelist() if not n.endswith("/")]

        # Detecta prefixo opcional de pasta raiz dentro do ZIP
        yaml_candidates = [n for n in names_in_zip if Path(n).name == "data.yaml"]
        if not yaml_candidates:
            print("[ERROR] data.yaml not found in ZIP.", file=sys.stderr)
            return 1
        yaml_member = sorted(yaml_candidates, key=len)[0]
        prefix = str(Path(yaml_member).parent)
        prefix = "" if prefix == "." else prefix.rstrip("/") + "/"

        # 1. Valida data.yaml
        yaml_data = yaml.safe_load(zf.read(yaml_member).decode("utf-8"))
        if not isinstance(yaml_data, dict):
            errors.append("data.yaml is not a valid YAML mapping.")
        else:
            parsed_names = normalize_names(yaml_data.get("names"))
            if parsed_names != EXPECTED_NAMES:
                errors.append(
                    f"Invalid class names in data.yaml: expected {EXPECTED_NAMES}, got {parsed_names}"
                )
            for key in ("train", "val"):
                if key not in yaml_data:
                    errors.append(f"Missing key '{key}' in data.yaml.")

        # 2. Indexa imagens e labels por split
        split_images: dict[str, dict[str, str]] = {"train": {}, "val": {}}
        split_labels: dict[str, dict[str, str]] = {"train": {}, "val": {}}

        for member in names_in_zip:
            if prefix and not member.startswith(prefix):
                continue
            rel = member[len(prefix) :]
            parts = Path(rel).parts
            if len(parts) < 3:
                continue
            kind, split = parts[0], parts[1]
            if split not in ("train", "val"):
                continue
            p = Path(rel)
            stem = p.stem
            if kind == "images" and p.suffix.lower() in IMAGE_EXTS:
                split_images[split][stem] = member
            elif kind == "labels" and p.suffix.lower() == ".txt":
                split_labels[split][stem] = member

        # 3. Valida pareamento e polígonos YOLO-seg
        class_instances: Counter[int] = Counter()
        images_with_class: Counter[int] = Counter()
        distinct_class_hist: Counter[int] = Counter()
        invalid_lines = 0
        empty_labels = 0
        below_two_classes = 0

        for split in ("train", "val"):
            imgs = split_images[split]
            lbls = split_labels[split]

            missing_lbls = sorted(set(imgs) - set(lbls))
            orphan_lbls = sorted(set(lbls) - set(imgs))
            if missing_lbls:
                errors.append(
                    f"[{split}] {len(missing_lbls)} image(s) without matching .txt label (e.g. {missing_lbls[:3]})."
                )
            if orphan_lbls:
                errors.append(
                    f"[{split}] {len(orphan_lbls)} .txt label(s) without matching image (e.g. {orphan_lbls[:3]})."
                )

            for stem, lbl_member in lbls.items():
                raw_text = zf.read(lbl_member).decode("utf-8", errors="replace").strip()
                if not raw_text:
                    empty_labels += 1
                    distinct_class_hist[0] += 1
                    below_two_classes += 1
                    continue

                classes_in_img: set[int] = set()
                for line_no, line in enumerate(raw_text.splitlines(), start=1):
                    line = line.strip()
                    if not line:
                        continue
                    tokens = line.split()
                    if len(tokens) < 7 or (len(tokens) - 1) % 2 != 0:
                        invalid_lines += 1
                        if invalid_lines <= 10:
                            errors.append(
                                f"{lbl_member}:{line_no} invalid format ({len(tokens)} tokens; expected 1 class + >=6 paired coords)."
                            )
                        continue
                    try:
                        cls_id = int(tokens[0])
                        coords = [float(t) for t in tokens[1:]]
                    except ValueError:
                        invalid_lines += 1
                        if invalid_lines <= 10:
                            errors.append(f"{lbl_member}:{line_no} non-numeric values.")
                        continue

                    if cls_id not in EXPECTED_NAMES:
                        invalid_lines += 1
                        if invalid_lines <= 10:
                            errors.append(f"{lbl_member}:{line_no} invalid class_id: {cls_id}")
                        continue

                    if any(c < 0.0 or c > 1.0 for c in coords):
                        invalid_lines += 1
                        if invalid_lines <= 10:
                            errors.append(
                                f"{lbl_member}:{line_no} coordinate out of [0, 1] (min={min(coords):.4f}, max={max(coords):.4f})."
                            )
                        continue

                    class_instances[cls_id] += 1
                    classes_in_img.add(cls_id)

                for cid in classes_in_img:
                    images_with_class[cid] += 1
                distinct_class_hist[len(classes_in_img)] += 1
                if len(classes_in_img) < 2:
                    below_two_classes += 1

        n_train = len(split_images["train"])
        n_val = len(split_images["val"])
        n_total = n_train + n_val

        if n_total == 0:
            errors.append("No images found in images/train or images/val.")
        else:
            train_pct = 100.0 * n_train / n_total
            val_pct = 100.0 * n_val / n_total
            if not (75.0 <= train_pct <= 92.0):
                warnings.append(
                    f"train/val split deviates from 85/15: train={train_pct:.1f}%, val={val_pct:.1f}%."
                )

        if empty_labels > 0:
            errors.append(f"{empty_labels} .txt label file(s) are empty.")
        if below_two_classes > 0:
            warnings.append(
                f"{below_two_classes} image(s) have fewer than 2 distinct classes (anti-missing-labels filter)."
            )
        for cid, cname in EXPECTED_NAMES.items():
            if class_instances[cid] == 0:
                errors.append(f"Class {cid} ({cname}) has ZERO instances in the dataset!")

    print("=" * 64)
    print(f"FINAL DATASET AUDIT: {zip_path.name}")
    print("=" * 64)
    print(f"Total images          : {n_total} (train={n_train}, val={n_val})")
    if n_total > 0:
        print(f"Split train / val     : {100*n_train/n_total:.1f}% / {100*n_val/n_total:.1f}%")
    print("\nInstances and coverage per class:")
    for cid, cname in EXPECTED_NAMES.items():
        pct_imgs = (100.0 * images_with_class[cid] / n_total) if n_total else 0.0
        print(
            f"  {cid}: {cname:<6} -> {class_instances[cid]:>6} polygons | present in {images_with_class[cid]:>4} images ({pct_imgs:5.1f}%)"
        )
    print("\nDistinct classes per image:")
    for k in sorted(distinct_class_hist):
        print(f"  {k} class(es) : {distinct_class_hist[k]} image(s)")

    if warnings:
        print("\n[WARNINGS]")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print(f"\n[ERRORS FOUND: {len(errors)}]")
        for e in errors[:20]:
            print(f"  - {e}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more error(s).")
        print("\nVERDICT: REJECTED ❌")
        return 1

    print("\nVERDICT: APPROVED ✅ — Dataset is ready for the final unified training project!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
