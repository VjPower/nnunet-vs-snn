"""Paths, config and model loading shared by the scripts."""
from __future__ import annotations

import json
import os
from os.path import isfile, join
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | None = None) -> dict:
    with open(path or ROOT / "configs" / "experiment.yaml") as f:
        return yaml.safe_load(f)


def env_dir(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"${name} is not set. Run `source scripts/env.sh` first.")
    return v


def raw_dir(cfg) -> str:
    return join(env_dir("nnUNet_raw"), cfg["dataset_name"])


def preprocessed_dir(cfg) -> str:
    return join(env_dir("nnUNet_preprocessed"), cfg["dataset_name"])


def model_dir(cfg, model: str) -> str:
    trainer = cfg["models"][model]["trainer"]
    return join(env_dir("nnUNet_results"), cfg["dataset_name"], f"{trainer}__{cfg['plans']}__{cfg['configuration']}")


def fold_dir(cfg, model: str) -> str:
    return join(model_dir(cfg, model), f"fold_{cfg['fold']}")


def is_trained(cfg, model: str) -> bool:
    return isfile(join(fold_dir(cfg, model), "checkpoint_final.pth"))


def results_dir() -> Path:
    d = Path(os.environ.get("SNNSEG_RESULTS", ROOT / "results"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def val_cases(cfg) -> list[str]:
    with open(join(preprocessed_dir(cfg), "splits_final.json")) as f:
        return sorted(json.load(f)[cfg["fold"]]["val"])


def image_files(cfg, case: str) -> list[str]:
    files = [join(raw_dir(cfg), "imagesTr", f"{case}_{c:04d}.nii.gz") for c in range(4)]
    missing = [f for f in files if not isfile(f)]
    if missing:
        raise FileNotFoundError(missing)
    return files


def label_file(cfg, case: str) -> str:
    return join(raw_dir(cfg), "labelsTr", f"{case}.nii.gz")


def read_volume(files):
    """Read images the way nnU-Net does. Returns (array (C,Z,Y,X), props)."""
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    return SimpleITKIO().read_images(files)


def read_label(path):
    """Returns (array (Z,Y,X), spacing in (z,y,x) order, mm)."""
    import SimpleITK as sitk
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img), tuple(img.GetSpacing()[::-1])


def make_predictor(cfg, model: str, device, use_mirroring: bool, checkpoint: str = "checkpoint_final.pth"):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=use_mirroring,
                           perform_everything_on_device=device.type == "cuda", device=device,
                           verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(model_dir(cfg, model), use_folds=(cfg["fold"],),
                                              checkpoint_name=checkpoint)
    return pred


def available_models(cfg, names=None) -> list[str]:
    names = names or list(cfg["models"])
    return [m for m in names if m in cfg["models"] and is_trained(cfg, m)]


def get_device():
    import torch
    if os.environ.get("SNNSEG_DEVICE"):
        return torch.device(os.environ["SNNSEG_DEVICE"])
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
