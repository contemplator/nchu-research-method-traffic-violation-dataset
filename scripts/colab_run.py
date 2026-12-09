#!/usr/bin/env python3
"""
scripts/colab_run.py
透過本機全域安裝的 google-colab-cli，將本地尚未 push 至 GitHub 的
model 與 dataset 程式碼直接打包上傳至 Google Colab GPU 執行，並自動將產出拉回本地。

前置條件（只需執行一次）：
    uv tool install google-colab-cli
    # 首次執行 colab usage 或本腳本時會自動開啟瀏覽器完成 Google OAuth 登入

常用範例：
    # 1. Dry-run 檢查打包內容與執行指令（不連 Colab）
    python3 scripts/colab_run.py --mode smoke --dry-run

    # 2. 在 Colab T4 GPU 執行完整相容性 + 1 epoch multi-scale Smoke Test
    python3 scripts/colab_run.py --mode smoke --gpu T4

    # 3. 保留 session 連續除錯（第二次起加 --reuse-session）
    python3 scripts/colab_run.py --mode train --gpu T4 --keep-session --epochs 10 --name debug_tiny

    # 4. 執行自訂指令
    python3 scripts/colab_run.py --mode custom --gpu T4 --cmd "python test.py --help"
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path


DATASET_REPO_DEFAULT = Path(__file__).resolve().parent.parent
MODEL_REPO_DEFAULT = DATASET_REPO_DEFAULT.parent / "nchu-research-method-traffic-violation-model"

MODEL_EXCLUDE_DIRS = {".git", "__pycache__", "runs", "weights", ".ipynb_checkpoints", "figure", "paper", "inference", "tools"}
MODEL_EXCLUDE_EXTS = {".pt", ".pth", ".onnx", ".pyc", ".DS_Store"}

DATASET_INCLUDE_PATHS = ["configs", "scripts"]


def find_colab_bin() -> str:
    found = shutil.which("colab")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "colab"
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError(
        "找不到 `colab` 指令。請先於本機全域安裝：\n"
        "  uv tool install google-colab-cli\n"
        "  uv tool update-shell"
    )


def create_model_bundle(model_dir: Path, out_tar: Path) -> int:
    count = 0
    with tarfile.open(out_tar, "w:gz") as tar:
        for root, dirs, files in os.walk(model_dir):
            dirs[:] = [d for d in dirs if d not in MODEL_EXCLUDE_DIRS]
            for fname in files:
                fpath = Path(root) / fname
                if fname == ".DS_Store" or fpath.suffix in MODEL_EXCLUDE_EXTS:
                    continue
                rel = fpath.relative_to(model_dir)
                tar.add(fpath, arcname=str(rel))
                count += 1
    return count


def create_dataset_bundle(dataset_dir: Path, out_tar: Path) -> int:
    count = 0
    with tarfile.open(out_tar, "w:gz") as tar:
        for sub in DATASET_INCLUDE_PATHS:
            sub_path = dataset_dir / sub
            if not sub_path.exists():
                continue
            for root, dirs, files in os.walk(sub_path):
                dirs[:] = [d for d in dirs if d not in {"__pycache__", ".ipynb_checkpoints"}]
                for fname in files:
                    fpath = Path(root) / fname
                    if fname == ".DS_Store" or fpath.suffix in {".pyc", ".pt", ".onnx"}:
                        continue
                    rel = fpath.relative_to(dataset_dir)
                    tar.add(fpath, arcname=str(rel))
                    count += 1
    return count


def split_file_chunks(src: Path, out_dir: Path, chunk_mb: int = 15) -> list[Path]:
    chunk_bytes = chunk_mb * 1024 * 1024
    parts: list[Path] = []
    with src.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            part_path = out_dir / f"{src.name}.part{idx:03d}"
            part_path.write_bytes(buf)
            parts.append(part_path)
            idx += 1
    return parts


def build_remote_script(args: argparse.Namespace, dataset_part_count: int, run_name: str) -> str:
    if args.mode == "smoke":
        job_block = f"""
print("=== [1/3] Compatibility & Import Checks ===")
import numpy as np
import torch
from utils.torch_utils import torch_load_compat
from utils.general import check_requirements
from utils.metrics import ap_per_class
from utils.google_utils import attempt_download
from utils.wandb_logging import wandb_utils

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("NumPy:", np.__version__)
print("W&B auto-disabled:", wandb_utils.wandb is None)

# Test NumPy 2.x ap_per_class
tp = np.array([[True], [True], [False]])
conf = np.array([0.9, 0.8, 0.2])
pred_cls = np.array([0, 0, 0])
target_cls = np.array([0, 0])
p, r, ap, f1, uc = ap_per_class(tp, conf, pred_cls, target_cls)
print("ap_per_class OK -> AP@0.5:", ap[:, 0].tolist())

print("=== [2/3] Download pretrained weights (if needed) ===")
if not os.path.exists("yolov7-tiny.pt"):
    subprocess.run(["wget", "-q", "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt"], check=True)
ckpt = torch_load_compat("yolov7-tiny.pt", map_location="cpu")
print("torch_load_compat OK -> keys:", list(ckpt.keys())[:5])

print("=== [3/3] 1-epoch --multi-scale train.py smoke test ===")
data_yaml = "/content/workspace/dataset_repo/configs/traffic_facility.yaml"
if os.path.exists("/content/workspace/dataset_repo/data/dataset/train/images"):
    cmd = [
        sys.executable, "train.py",
        "--workers", "2",
        "--device", "0" if torch.cuda.is_available() else "cpu",
        "--batch-size", "{args.batch}",
        "--epochs", "1",
        "--data", data_yaml,
        "--img", "320", "320",
        "--cfg", "/content/workspace/dataset_repo/configs/yolov7-tiny-custom.yaml",
        "--weights", "yolov7-tiny.pt",
        "--name", "{run_name}",
        "--hyp", "data/hyp.scratch.tiny.yaml",
        "--multi-scale",
        "--exist-ok",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
else:
    print("Skipping 1-epoch train smoke test (no dataset.zip uploaded).")
"""
    elif args.mode == "train":
        extra_ms = '"--multi-scale",' if args.multi_scale else ""
        job_block = f"""
weights = {args.weights!r}
if weights in ("yolov7-tiny.pt", "yolov7.pt") and not os.path.exists(weights):
    url = f"https://github.com/WongKinYiu/yolov7/releases/download/v0.1/{{weights}}"
    subprocess.run(["wget", "-q", url], check=True)

cmd = [
    sys.executable, "train.py",
    "--workers", str({args.workers}),
    "--device", "0",
    "--batch-size", str({args.batch}),
    "--epochs", str({args.epochs}),
    "--data", {args.data!r},
    "--img", str({args.img_size}), str({args.img_size}),
    "--cfg", {args.cfg!r},
    "--weights", weights,
    "--name", {run_name!r},
    "--hyp", {args.hyp!r},
    "--exist-ok",
    {extra_ms}
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""
    elif args.mode == "test":
        job_block = f"""
cmd = [
    sys.executable, "test.py",
    "--data", {args.data!r},
    "--img", str({args.img_size}),
    "--batch", str({args.batch}),
    "--conf", "0.001",
    "--iou", "0.65",
    "--device", "0",
    "--weights", {args.weights!r},
    "--name", {run_name!r},
    "--task", {args.task!r},
    "--verbose",
    "--exist-ok",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""
    else:  # custom
        job_block = f"""
print("Running custom command:", {args.cmd!r})
subprocess.run({args.cmd!r}, shell=True, check=True)
"""

    return f"""import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

t0 = time.time()
workspace = Path("/content/workspace")
model_dir = workspace / "yolov7"
dataset_dir = workspace / "dataset_repo"
model_dir.mkdir(parents=True, exist_ok=True)
dataset_dir.mkdir(parents=True, exist_ok=True)

def _safe_extractall(tf, dst):
    try:
        tf.extractall(dst, filter="data")
    except TypeError:
        tf.extractall(dst)

with tarfile.open("/content/model_bundle.tar.gz", "r:gz") as tf:
    _safe_extractall(tf, model_dir)
with tarfile.open("/content/dataset_bundle.tar.gz", "r:gz") as tf:
    _safe_extractall(tf, dataset_dir)

symlink_path = workspace / "nchu-research-method-traffic-violation-dataset"
if symlink_path.is_symlink() or symlink_path.exists():
    symlink_path.unlink()
symlink_path.symlink_to(dataset_dir)

if {dataset_part_count} > 0:
    data_target = dataset_dir / "data"
    data_target.mkdir(parents=True, exist_ok=True)
    if not (data_target / "dataset" / "train" / "images").exists():
        zip_path = Path("/content/dataset.zip")
        if {dataset_part_count} > 1:
            print(f"Reassembling dataset.zip from {dataset_part_count} chunks...")
            with zip_path.open("wb") as out_f:
                for i in range({dataset_part_count}):
                    p = Path(f"/content/dataset.zip.part{{i:03d}}")
                    out_f.write(p.read_bytes())
                    p.unlink(missing_ok=True)
        if zip_path.exists():
            print("Unzipping dataset.zip...")
            subprocess.run(["unzip", "-o", "-q", str(zip_path), "-d", str(data_target)], check=True)

os.chdir(model_dir)
if str(model_dir) not in sys.path:
    sys.path.insert(0, str(model_dir))

req_colab = model_dir / "requirements-colab.txt"
if req_colab.exists():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_colab)], check=True)

{job_block}

# Package run artifacts for local download
artifact_tar = Path("/content/colab_artifacts.tar.gz")
summary = {{
    "run_name": {run_name!r},
    "mode": {args.mode!r},
    "elapsed_sec": round(time.time() - t0, 2),
}}
summary_path = workspace / "colab_run_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

with tarfile.open(artifact_tar, "w:gz") as out:
    out.add(summary_path, arcname="colab_run_summary.json")
    for sub in ("runs/train/{run_name}", "runs/test/{run_name}", "runs/detect/{run_name}"):
        p = model_dir / sub
        if p.exists():
            out.add(p, arcname=sub)

print(f"Done in {{summary['elapsed_sec']}}s. Artifacts packed at {{artifact_tar}}")
"""


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"$ {printable}")
    if not dry_run:
        subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local YOLOv7 code on Google Colab GPU via google-colab-cli")
    parser.add_argument("--mode", choices=["smoke", "train", "test", "custom"], default="smoke")
    parser.add_argument("--gpu", default="T4", help="Colab GPU type: T4, L4, A100, H100, G4, or none")
    parser.add_argument("--session", default="nchu-yolo", help="Colab CLI session name")
    parser.add_argument("--reuse-session", action="store_true", help="Reuse an existing Colab session instead of creating a new one")
    parser.add_argument("--keep-session", action="store_true", help="Keep Colab session alive after completion")
    parser.add_argument("--model-dir", type=Path, default=MODEL_REPO_DEFAULT)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_REPO_DEFAULT)
    parser.add_argument("--dataset-zip", type=Path, default=None, help="Path to dataset.zip (default: <dataset-dir>/data/dataset.zip)")
    parser.add_argument("--chunk-mb", type=int, default=15, help="Chunk size in MB for uploading large dataset.zip (default: 15)")
    parser.add_argument("--no-dataset", action="store_true", help="Skip uploading dataset.zip")
    parser.add_argument("--name", default=None, help="Run name (default: <mode>_YYYYMMDD_HHMMSS)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Local output dir (default: outputs/colab_runs/<name>)")
    parser.add_argument("--dry-run", action="store_true", help="Build bundles and print colab commands without executing")

    # Train / Test options
    parser.add_argument("--cfg", default="/content/workspace/dataset_repo/configs/yolov7-tiny-custom.yaml")
    parser.add_argument("--weights", default="yolov7-tiny.pt")
    parser.add_argument("--data", default="/content/workspace/dataset_repo/configs/traffic_facility.yaml")
    parser.add_argument("--hyp", default="/content/workspace/dataset_repo/configs/hyp.scratch.custom.yaml")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--multi-scale", action="store_true")
    parser.add_argument("--task", default="test", choices=["val", "test"])

    # Custom mode command
    parser.add_argument("--cmd", default="nvidia-smi", help="Shell command to run in --mode custom")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    colab_bin = find_colab_bin()
    model_dir = args.model_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model repo directory not found: {model_dir}")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset repo directory not found: {dataset_dir}")

    run_name = args.name or f"{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = (args.output_dir or (dataset_dir / "outputs" / "colab_runs" / run_name)).resolve()

    dataset_zip = args.dataset_zip or (dataset_dir / "data" / "dataset.zip")
    has_dataset_zip = (not args.no_dataset) and dataset_zip.is_file()

    with tempfile.TemporaryDirectory(prefix="colab_run_") as tmp:
        tmp_path = Path(tmp)
        model_tar = tmp_path / "model_bundle.tar.gz"
        dataset_tar = tmp_path / "dataset_bundle.tar.gz"
        remote_script = tmp_path / "remote_job.py"

        m_cnt = create_model_bundle(model_dir, model_tar)
        d_cnt = create_dataset_bundle(dataset_dir, dataset_tar)
        print(f"Packed model_bundle.tar.gz ({m_cnt} files, {model_tar.stat().st_size / 1024:.1f} KB)")
        print(f"Packed dataset_bundle.tar.gz ({d_cnt} files, {dataset_tar.stat().st_size / 1024:.1f} KB)")
        dataset_parts: list[Path] = []
        if has_dataset_zip:
            size_mb = dataset_zip.stat().st_size / (1024 * 1024)
            if size_mb > args.chunk_mb:
                dataset_parts = split_file_chunks(dataset_zip, tmp_path, chunk_mb=args.chunk_mb)
                print(f"Dataset zip ready: {dataset_zip} ({size_mb:.2f} MB -> {len(dataset_parts)} chunks x {args.chunk_mb} MB)")
            else:
                dataset_parts = [dataset_zip]
                print(f"Dataset zip ready: {dataset_zip} ({size_mb:.2f} MB)")
        else:
            print("Dataset zip: skipped (not found or --no-dataset)")

        remote_script.write_text(build_remote_script(args, len(dataset_parts), run_name), encoding="utf-8")

        session_created = False
        try:
            if not args.reuse_session:
                new_cmd = [colab_bin, "new", "-s", args.session]
                if args.gpu and args.gpu.lower() != "none":
                    new_cmd += ["--gpu", args.gpu.upper()]
                run_cmd(new_cmd, dry_run=args.dry_run)
                session_created = True

            run_cmd([colab_bin, "upload", "-s", args.session, str(model_tar), "/content/model_bundle.tar.gz"], dry_run=args.dry_run)
            run_cmd([colab_bin, "upload", "-s", args.session, str(dataset_tar), "/content/dataset_bundle.tar.gz"], dry_run=args.dry_run)
            if len(dataset_parts) == 1:
                run_cmd([colab_bin, "upload", "-s", args.session, str(dataset_parts[0]), "/content/dataset.zip"], dry_run=args.dry_run)
            elif len(dataset_parts) > 1:
                for idx, part in enumerate(dataset_parts):
                    run_cmd([colab_bin, "upload", "-s", args.session, str(part), f"/content/dataset.zip.part{idx:03d}"], dry_run=args.dry_run)

            run_cmd([colab_bin, "exec", "-s", args.session, "--timeout", "0", "-f", str(remote_script)], dry_run=args.dry_run)

            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
            local_artifacts = out_dir / "colab_artifacts.tar.gz"
            run_cmd([colab_bin, "download", "-s", args.session, "/content/colab_artifacts.tar.gz", str(local_artifacts)], dry_run=args.dry_run)

            if not args.dry_run and local_artifacts.exists():
                with tarfile.open(local_artifacts, "r:gz") as tf:
                    try:
                        tf.extractall(out_dir, filter="data")
                    except TypeError:
                        tf.extractall(out_dir)
                print(f"✅ Results downloaded and extracted to: {out_dir}")
        finally:
            if (session_created or not args.reuse_session) and not args.keep_session:
                run_cmd([colab_bin, "stop", "-s", args.session], dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    sys.exit(main())
