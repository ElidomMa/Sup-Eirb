"""Préparation des données sur DeepEIRB.

    python -m supeirbnet.prepare subimages --source DIV2K_train_HR --output DIV2K_train_sub
    python -m supeirbnet.prepare split-valid --source DIV2K_valid_HR --output DIV2K_split
    python -m supeirbnet.prepare check-leaks --roots DIV2K_train_sub DIV2K_split/val DIV2K_split/test

* ``subimages`` découpe chaque image HR en tuiles 480×480 (pas 240) : un
  échantillon d'entraînement ne décode plus une image 2K entière (~30 ms).
  Chaque tuile garde le nom de son image source (``0001_s012.png``) pour que
  le découpage par source reste vérifiable.
* ``split-valid`` sépare DIV2K valid en validation (0801–0850, arrêt anticipé)
  et test (0851–0900, jamais vu pendant la sélection de modèle), par liens
  symboliques (aucune copie).
* ``check-leaks`` vérifie qu'aucune image source n'apparaît dans deux ensembles
  (comparaison des identifiants de source et des empreintes de contenu).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import cv2

from supeirbnet.data import list_images


def _crop(job):
    path, output, size, step, min_side = job
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return 0
    h, w = image.shape[:2]
    if min(h, w) < min_side:
        return 0
    ys = list(range(0, h - size + 1, step)) or [0]
    xs = list(range(0, w - size + 1, step)) or [0]
    if ys[-1] + size < h:
        ys.append(h - size)
    if xs[-1] + size < w:
        xs.append(w - size)
    count = 0
    for y in ys:
        for x in xs:
            tile = image[y:y + size, x:x + size]
            if tile.shape[0] < size or tile.shape[1] < size:
                continue
            count += 1
            target = output / f"{path.stem}_s{count:03d}.png"
            if not target.exists():
                cv2.imwrite(str(target), tile, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return count


def subimages(source: Path, output: Path, size=480, step=240, workers=24):
    output.mkdir(parents=True, exist_ok=True)
    files = list_images(source)
    jobs = [(p, output, size, step, size) for p in files]
    with ProcessPoolExecutor(workers) as pool:
        total = sum(pool.map(_crop, jobs, chunksize=8))
    print(f"{len(files)} images -> {total} tuiles dans {output}")


def split_valid(source: Path, output: Path, val_last: int = 850):
    for name in ("val", "test"):
        (output / name).mkdir(parents=True, exist_ok=True)
    counts = {"val": 0, "test": 0}
    for path in list_images(source):
        split = "val" if int(path.stem[:4]) <= val_last else "test"
        link = output / split / path.name
        if not link.exists():
            link.symlink_to(path.resolve())
        counts[split] += 1
    print(counts)


def source_id(path: Path) -> str:
    return path.stem.split("_s")[0]


def check_leaks(roots: list[Path]):
    ids, hashes = {}, {}
    for root in roots:
        files = list_images(root)
        ids[root] = {source_id(p) for p in files}
        sample = files[:: max(1, len(files) // 200)]
        hashes[root] = {hashlib.sha1(p.read_bytes()).hexdigest() for p in sample}
        print(f"{root}: {len(files)} fichiers, {len(ids[root])} images sources")
    leaks = 0
    names = list(roots)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = ids[a] & ids[b]
            same = hashes[a] & hashes[b]
            if common or same:
                leaks += 1
                print(f"FUITE {a} / {b} : {sorted(common)[:10]} ({len(same)} contenus identiques)")
    print("Aucune fuite détectée." if not leaks else f"{leaks} fuite(s) détectée(s).")
    return leaks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("subimages")
    a.add_argument("--source", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--size", type=int, default=480)
    a.add_argument("--step", type=int, default=240)
    a.add_argument("--workers", type=int, default=24)
    b = sub.add_parser("split-valid")
    b.add_argument("--source", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("check-leaks")
    c.add_argument("--roots", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "subimages":
        subimages(args.source, args.output, args.size, args.step, args.workers)
    elif args.command == "split-valid":
        split_valid(args.source, args.output)
    else:
        raise SystemExit(1 if check_leaks(args.roots) else 0)


if __name__ == "__main__":
    main()
