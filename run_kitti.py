"""
ByteTrack baseline runner for KITTI Tracking (vehicle tracking).

Follows tools/demo_track.py image_demo exactly:
  preproc -> YOLOX-S inference -> NMS -> vehicle-class filter -> BYTETracker (unchanged)

No tracking logic is modified.
Vehicle classes kept (COCO 80-class, 0-indexed): 2=car, 5=bus, 7=truck.

Usage:
    python run_kitti.py --seq 0001
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# Make the cloned ByteTrack package importable.
REPO = Path(__file__).parent / "ByteTrack"
sys.path.insert(0, str(REPO))

from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess
from yolox.utils.visualize import plot_tracking
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer
from loguru import logger

# ── constants ──────────────────────────────────────────────────────────────────
DATASET_ROOT = Path(__file__).parent / "datasets" / "KITTI" / "data_tracking_image_2" / "training" / "image_02"
WEIGHTS      = Path(__file__).parent / "weights" / "yolox_s.pth"
EXP_FILE     = REPO / "exps" / "default" / "yolox_s.py"
OUTPUT_DIR   = Path(__file__).parent / "output"

VEHICLE_CLASSES = {2, 5, 7}   # COCO 80: 2=car, 5=bus, 7=truck
CONF_THRESH     = 0.3
NMS_THRESH      = 0.45

# ── Predictor (mirrors tools/demo_track.py Predictor) ─────────────────────────
class Predictor:
    def __init__(self, model, exp, device, fp16=False):
        self.model   = model
        self.exp     = exp
        self.device  = device
        self.fp16    = fp16
        self.rgb_means = (0.485, 0.456, 0.406)
        self.std       = (0.229, 0.224, 0.225)
        self.test_size = exp.test_size  # (H, W) e.g. (640, 640)

    def inference(self, img):
        img_info = {"id": 0}
        if isinstance(img, str):
            img_info["file_name"] = os.path.basename(img)
            img = cv2.imread(img)
        else:
            img_info["file_name"] = None

        height, width = img.shape[:2]
        img_info["height"] = height
        img_info["width"]  = width
        img_info["raw_img"] = img

        # resize to test_size preserving aspect ratio (letterbox)
        r = min(self.test_size[0] / height, self.test_size[1] / width)
        resized = cv2.resize(img, (int(width * r), int(height * r)),
                             interpolation=cv2.INTER_LINEAR)
        # pad to test_size
        padded = np.full((self.test_size[0], self.test_size[1], 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized

        # BGR → RGB, HWC → CHW, normalize
        padded = padded[:, :, ::-1].copy()
        tensor = torch.from_numpy(padded).float().permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)
        if self.fp16:
            tensor = tensor.half()

        img_info["ratio"] = r

        with torch.no_grad():
            t0 = time.time()
            outputs = self.model(tensor)
            outputs = postprocess(outputs, self.exp.num_classes,
                                  CONF_THRESH, NMS_THRESH)
            logger.debug("inference time: {:.4f}s".format(time.time() - t0))
        return outputs, img_info


def make_model(exp, ckpt_path, device, fuse=True, fp16=False):
    model = exp.get_model()
    logger.info("Model summary: {}".format(get_model_info(model, exp.test_size)))
    model.to(device)
    model.eval()
    logger.info("Loading checkpoint: {}".format(ckpt_path))
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if fuse:
        logger.info("Fusing model for faster inference ...")
        model = fuse_model(model)
    if fp16:
        model = model.half()
    return model


def run_sequence(seq_id, args):
    seq_dir = DATASET_ROOT / seq_id
    frames   = sorted(seq_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No .png frames found in {seq_dir}")
    logger.info(f"Sequence {seq_id}: {len(frames)} frames from {seq_dir}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_txt = OUTPUT_DIR / f"kitti_{seq_id}.txt"
    video_path = OUTPUT_DIR / f"kitti_{seq_id}.mp4"

    # ── model ──────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp    = get_exp(str(EXP_FILE), None)
    exp.test_conf = CONF_THRESH
    exp.nmsthre   = NMS_THRESH
    model  = make_model(exp, str(WEIGHTS), device, fuse=args.fuse, fp16=args.fp16)
    predictor = Predictor(model, exp, device, fp16=args.fp16)

    # ── tracker (unmodified BYTETracker) ───────────────────────────────────────
    tracker_args = argparse.Namespace(
        track_thresh  = 0.5,
        track_buffer  = 30,
        match_thresh  = 0.8,
        mot20         = False,
    )
    tracker = BYTETracker(tracker_args, frame_rate=30)

    timer   = Timer()
    results = []
    frame_times = []

    # ── video writer ───────────────────────────────────────────────────────────
    first = cv2.imread(str(frames[0]))
    h, w  = first.shape[:2]
    writer = cv2.VideoWriter(str(video_path),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             30, (w, h))

    logger.info(f"Starting tracking  →  results: {result_txt}  video: {video_path}")

    for frame_id, img_path in enumerate(frames, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"Could not read {img_path}, skipping")
            continue

        timer.tic()

        outputs, img_info = predictor.inference(img)

        online_targets = []
        if outputs[0] is not None:
            det = outputs[0]  # [N, 7]: x1,y1,x2,y2, obj_conf, cls_conf, cls_id

            # ── vehicle-class filter (only car/bus/truck) ─────────────────────
            cls_ids = det[:, 6].long()
            mask    = torch.zeros(len(cls_ids), dtype=torch.bool, device=det.device)
            for c in VEHICLE_CLASSES:
                mask |= (cls_ids == c)
            det = det[mask]

            if len(det) > 0:
                # BYTETracker.update handles the ratio→original scaling internally
                online_targets = tracker.update(
                    det,
                    [img_info["height"], img_info["width"]],
                    exp.test_size,
                )

        timer.toc()
        frame_times.append(timer.average_time)

        # ── save MOTChallenge-style result line ────────────────────────────────
        # format: frame, id, x1, y1, w, h, score, -1, -1, -1
        for t in online_targets:
            tlwh  = t.tlwh
            tid   = t.track_id
            score = t.score
            if tlwh[2] * tlwh[3] > 0:
                results.append(
                    f"{frame_id},{tid},{tlwh[0]:.2f},{tlwh[1]:.2f},"
                    f"{tlwh[2]:.2f},{tlwh[3]:.2f},{score:.3f},-1,-1,-1"
                )

        # ── visualize ─────────────────────────────────────────────────────────
        online_tlwhs  = [t.tlwh      for t in online_targets]
        online_ids    = [t.track_id  for t in online_targets]
        online_scores = [t.score     for t in online_targets]
        vis = plot_tracking(img, online_tlwhs, online_ids,
                            frame_id=frame_id, fps=1.0 / max(timer.average_time, 1e-5))
        writer.write(vis)

        if frame_id % 50 == 0 or frame_id == 1:
            fps = 1.0 / max(timer.average_time, 1e-5)
            logger.info(
                f"frame {frame_id:4d}/{len(frames)}  "
                f"tracks={len(online_targets):3d}  "
                f"fps={fps:.1f}"
            )

    writer.release()

    with open(result_txt, "w") as f:
        f.write("\n".join(results))

    total_time  = sum(frame_times)
    avg_fps     = len(frames) / total_time if total_time > 0 else 0.0
    logger.info("=" * 60)
    logger.info(f"Sequence  : {seq_id}")
    logger.info(f"Frames    : {len(frames)}")
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Avg FPS   : {avg_fps:.1f}")
    logger.info(f"Results   : {result_txt}")
    logger.info(f"Video     : {video_path}")
    logger.info("=" * 60)
    return avg_fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq",   default="0001", help="KITTI training sequence id (e.g. 0001)")
    parser.add_argument("--fuse",  action="store_true", default=True, help="Fuse conv+bn layers")
    parser.add_argument("--fp16",  action="store_true", default=False, help="Half-precision inference")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    args = parser.parse_args()
    run_sequence(args.seq, args)


if __name__ == "__main__":
    main()
