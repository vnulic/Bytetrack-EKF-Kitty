"""
Cache YOLOX-S vehicle detections for KITTI sequences.

Detections are INDEPENDENT of the tracker's Kalman/EKF parameters, so we run the
(GPU-heavy) detector exactly ONCE per sequence and pickle the per-frame results.
Every tracker configuration in the tuning sweep then reads these cached detections,
making each tracker pass cheap (~ms/frame) and the whole sweep affordable.

The detection pipeline mirrors run_kitti.py / tools/demo_track.py exactly:
    letterbox preproc -> YOLOX-S -> postprocess(NMS) -> vehicle-class filter
so the cached `det` array is bit-identical to what run_kitti.py feeds tracker.update.

Output: output/det_cache/<seq>.pkl  with
    {frame_id(1-based) -> np.ndarray [N,7] (x1,y1,x2,y2,obj_conf,cls_conf,cls_id)},
    plus img (h,w), test_size, and per-frame detector timings for FPS.

Usage:  python tuning/cache_detections.py --seqs 0000 0001 0002 0003 0004
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJ = Path(__file__).resolve().parent.parent
REPO = PROJ / "ByteTrack"
sys.path.insert(0, str(REPO))

from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess
from loguru import logger

DATASET_ROOT = PROJ / "datasets" / "KITTI" / "data_tracking_image_2" / "training" / "image_02"
WEIGHTS = PROJ / "weights" / "yolox_s.pth"
EXP_FILE = REPO / "exps" / "default" / "yolox_s.py"
CACHE_DIR = PROJ / "output" / "det_cache"

VEHICLE_CLASSES = {2, 5, 7}   # COCO 80: 2=car, 5=bus, 7=truck
CONF_THRESH = 0.3
NMS_THRESH = 0.45


class Predictor:
    """Mirrors run_kitti.py Predictor."""
    def __init__(self, model, exp, device, fp16=False):
        self.model = model
        self.exp = exp
        self.device = device
        self.fp16 = fp16
        self.test_size = exp.test_size  # (H, W)

    def inference(self, img):
        height, width = img.shape[:2]
        r = min(self.test_size[0] / height, self.test_size[1] / width)
        resized = cv2.resize(img, (int(width * r), int(height * r)),
                             interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.test_size[0], self.test_size[1], 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        padded = padded[:, :, ::-1].copy()
        tensor = torch.from_numpy(padded).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        if self.fp16:
            tensor = tensor.half()
        with torch.no_grad():
            outputs = self.model(tensor)
            outputs = postprocess(outputs, self.exp.num_classes, CONF_THRESH, NMS_THRESH)
        return outputs, {"height": height, "width": width}


def make_model(exp, ckpt_path, device, fuse=True, fp16=False):
    model = exp.get_model()
    model.to(device)
    model.eval()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if fuse:
        model = fuse_model(model)
    if fp16:
        model = model.half()
    return model


def cache_sequence(seq_id, predictor, device):
    seq_dir = DATASET_ROOT / seq_id
    frames = sorted(seq_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No .png frames in {seq_dir}")

    dets = {}
    det_times = []
    h0 = w0 = None
    for frame_id, img_path in enumerate(frames, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"unreadable {img_path}")
            continue
        if h0 is None:
            h0, w0 = img.shape[:2]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        outputs, info = predictor.inference(img)
        if device.type == "cuda":
            torch.cuda.synchronize()
        det_times.append(time.time() - t0)

        if outputs[0] is not None:
            det = outputs[0]
            cls_ids = det[:, 6].long()
            mask = torch.zeros(len(cls_ids), dtype=torch.bool, device=det.device)
            for c in VEHICLE_CLASSES:
                mask |= (cls_ids == c)
            det = det[mask]
            dets[frame_id] = det.cpu().numpy().astype(np.float32)
        else:
            dets[frame_id] = np.zeros((0, 7), dtype=np.float32)

    payload = {
        "seq": seq_id,
        "n_frames": len(frames),
        "img_hw": (h0, w0),
        "test_size": tuple(predictor.test_size),
        "dets": dets,
        "det_times": det_times,            # seconds per frame (detector only)
        "conf_thresh": CONF_THRESH,
        "nms_thresh": NMS_THRESH,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{seq_id}.pkl"
    with open(out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    n_det = sum(len(v) for v in dets.values())
    mean_ms = 1e3 * float(np.mean(det_times))
    logger.info(f"[{seq_id}] {len(frames)} frames, {n_det} dets, "
                f"det {mean_ms:.1f} ms/frame ({1e3/mean_ms:.1f} fps) -> {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["0000", "0001", "0002", "0003", "0004"])
    ap.add_argument("--fp16", action="store_true", default=False)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp = get_exp(str(EXP_FILE), None)
    exp.test_conf = CONF_THRESH
    exp.nmsthre = NMS_THRESH
    logger.info(f"device={device}  model={get_model_info(exp.get_model(), exp.test_size)}")
    model = make_model(exp, str(WEIGHTS), device, fuse=True, fp16=args.fp16)
    predictor = Predictor(model, exp, device, fp16=args.fp16)

    for seq in args.seqs:
        cache_sequence(seq, predictor, device)


if __name__ == "__main__":
    main()
