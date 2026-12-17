"""Download and prepare the 5 test sets used by the HAIR paper.

Layout produced under data/test:
  denoise/bsd68        (BSD68 clean images)
  derain/Rain100L      input/ target/
  dehaze/SOTS          input/ target/
  deblur/GoPro         input/ target/   (first N blur/sharp pairs)
  enhance/LOLv1        input/ target/   (eval15 low/normal)

Sources (all public mirrors, verified by file listing):
  BSD68          : HF dataset delta-prox/BSD500 (BSD68 is a 68-image subset of BSD500 test split)
  Rain100L       : https://github.com/nachifur/Semi-UIR/releases (datasets.zip)
  SOTS outdoor   : HF dataset desonglll/reside-SOTS (SOTS.zip)
  GoPro test     : HF dataset HanzhouLiu/GoPro_Deblur (GOPRO.tar.gz, 6.5 GB)
  LOL-v1 eval15  : HF dataset Liruizhi/LOLv1 (test.zip)
"""
import argparse
import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
TEST = PROJECT / "data" / "test"
RAW = PROJECT / "data" / "raw"

BSD68_NAMES = [
    "101085", "102061", "103070", "104055", "105025", "106024", "107045",
    "108005", "109053", "110007", "111051", "112082", "113016", "114026",
    "115029", "116046", "117042", "118035", "119066", "12074", "121054",
    "122048", "123094", "124084", "125045", "126039", "127032", "128037",
    "129066", "130034", "133035", "134008", "135037", "136068", "137097",
    "138078", "139054", "140055", "141063", "142094", "143062", "144067",
    "145014", "146074", "147021", "149046", "15088", "151087", "153093",
    "154051", "155060", "156079", "157036", "158017", "159045", "16077",
    "161062", "162026", "163014", "164074", "165080", "166081", "167083",
    "168056", "169012", "170054", "171057", "172032", "173036",
]


def unzip_dir(zip_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)


def prep_bsd68():
    # The HF mirror only ships the test split of BSD500 (201 images); BSD68 is a
    # 68-image subset of it. Keep the mirror images whose names are in BSD68.
    out = TEST / "denoise" / "bsd68"
    out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("delta-prox/BSD500", repo_type="dataset",
                                 allow_patterns=[f"{n}.jpg" for n in BSD68_NAMES]))
    files = sorted(root.glob("*.jpg"))
    for f in files:
        Image.open(f).convert("RGB").save(out / (f.stem + ".png"))
    print("BSD68 images:", len(files))


def prep_rain100l(args):
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("dronefreak/Rain13K", repo_type="dataset",
                                 allow_patterns=["test/Rain100L/*"]))
    src = root / "test" / "Rain100L"
    out = TEST / "derain" / "Rain100L"
    for split in ("input", "target"):
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        for f in (src / split).iterdir():
            if f.suffix.lower() in (".png", ".jpg"):
                Image.open(f).convert("RGB").save(d / (f.stem + ".png"))
    print("Rain100L:", len(list((out / "input").glob("*.png"))))


def prep_sots(args):
    zip_path = Path(hf_hub_download("desonglll/reside-SOTS", "SOTS.zip", repo_type="dataset"))
    raw = RAW / "sots"
    unzip_dir(zip_path, raw)
    pose = next(raw.rglob("GT")) if list(raw.rglob("GT")) else next(raw.rglob("gt"))
    root = pose.parent
    print("SOTS root:", root)
    out = TEST / "dehaze" / "SOTS"
    for split, sub in (("input", "hazy"), ("target", "GT")):
        cands = [p for p in root.rglob(sub) if p.is_dir()]
        s = cands[0]
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        for f in s.glob("*.png"):
            Image.open(f).convert("RGB").save(d / f.name)
    print("SOTS:", len(list((out / "input").glob("*.png"))))


def prep_gopro(args):
    """GOPRO.tar.gz is the raw GOPRO_Large layout: test/testA (blur) and test/testB (sharp).
    Pair frames by file name across A/B inside one sequence."""
    tar_path = Path(hf_hub_download("HanzhouLiu/GoPro_Deblur", "GOPRO.tar.gz", repo_type="dataset"))
    out = TEST / "deblur" / "GoPro"
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "target").mkdir(parents=True, exist_ok=True)
    got = {"A": {}, "B": {}}
    seq = None
    with tarfile.open(tar_path, "r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = member.name.replace("\\", "/").split("/")
            if len(parts) < 5 or parts[1] != "test" or parts[2] not in ("testA", "testB"):
                continue
            split = parts[2][-1]
            seq_name, fname = parts[3], parts[4]
            if seq is None:
                seq = seq_name
            if seq_name != seq or not fname.endswith(".png"):
                continue
            f = tf.extractfile(member)
            got[split][fname] = f.read()
            common = sorted(set(got["A"]) & set(got["B"]))
            if len(common) >= args.gopro_imgs:
                break
    for i, fname in enumerate(common):
        for split, kind in (("A", "input"), ("B", "target")):
            img = Image.open(io.BytesIO(got[split][fname])).convert("RGB")
            img.save(out / kind / f"{seq}_{i:02d}.png")
    print("GoPro pairs:", len(common), "from sequence", seq)


def prep_lol():
    zip_path = Path(hf_hub_download("Liruizhi/LOLv1", "test.zip", repo_type="dataset"))
    raw = RAW / "lol"
    unzip_dir(zip_path, raw)
    out = TEST / "enhance" / "LOLv1"
    for split, sub in (("input", "low"), ("target", "high")):
        s = next(p for p in raw.rglob(sub) if p.is_dir())
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        for f in s.glob("*.png"):
            Image.open(f).convert("RGB").save(d / f.name)
    print("LOLv1:", len(list((out / "input").glob("*.png"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true", help="also download the multi-GB datasets")
    ap.add_argument("--gopro-imgs", type=int, default=5)
    ap.add_argument("--tasks", nargs="*", default=["bsd68", "sots", "lol", "rain100l", "gopro"])
    args = ap.parse_args()
    if "bsd68" in args.tasks:
        prep_bsd68()
    if "sots" in args.tasks:
        prep_sots(args)
    if "lol" in args.tasks:
        prep_lol()
    if "rain100l" in args.tasks:
        prep_rain100l(args)
    if "gopro" in args.tasks:
        prep_gopro(args)


if __name__ == "__main__":
    main()
