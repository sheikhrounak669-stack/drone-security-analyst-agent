"""1 FPS OpenCV frame extractor and pretrained YOLOv8s object detector."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2

DEFAULT_MODEL_PATH = "yolov8s.pt"
DEFAULT_CONF_THRESHOLD = 0.15
DEFAULT_MAX_WIDTH = 640
DEFAULT_JPEG_QUALITY = 85
DEFAULT_DARK_LUMA_THRESHOLD = 60.0
SECURITY_RELEVANT_CLASSES: frozenset[str] = frozenset(
    {
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "backpack",
        "handbag",
        "suitcase",
        "dog",
        "cat",
    }
)


def _resize_for_thumbnail(frame: Any, max_width: int) -> Any:
    """Downscale frame proportionally when wider than max_width."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)


def _enhance_low_light_frame(frame: Any) -> Any:
    """Apply CLAHE on the luminance channel to help detect dim night-time subjects."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _extract_labels(
    results: Any,
    model: Any,
    allowed_classes: frozenset[str] | None = SECURITY_RELEVANT_CLASSES,
) -> list[str]:
    """Extract sorted, deduplicated security-relevant COCO labels from YOLO output."""
    if not results:
        return []

    first_result = results[0]
    boxes = getattr(first_result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    cls_values = getattr(boxes, "cls", None)
    if cls_values is None:
        return []
    raw_ids = cls_values.tolist() if hasattr(cls_values, "tolist") else list(cls_values)

    names = getattr(first_result, "names", None) or getattr(model, "names", {})
    labels: set[str] = set()
    for cls_id in raw_ids:
        idx = int(cls_id)
        if isinstance(names, dict):
            label = str(names.get(idx, idx))
        else:
            label = str(names[idx])
        normalized = label.strip().lower()
        if allowed_classes is not None and normalized not in allowed_classes:
            continue
        labels.add(normalized)

    return sorted(labels)


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path = "data/frames",
    *,
    clip_id: str | None = None,
    max_width: int = DEFAULT_MAX_WIDTH,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> list[dict[str, Any]]:
    """Extract 1 FPS frames synced to telemetry frame_id (0..N-1) and save JPEGs."""
    if max_width <= 0:
        raise ValueError(f"max_width must be positive, got {max_width}")
    if not (1 <= jpeg_quality <= 100):
        raise ValueError(f"jpeg_quality must be in 1..100, got {jpeg_quality}")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    resolved_clip_id = clip_id if clip_id is not None else path.stem
    frames_dir = Path(output_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(path))
    extracted: list[dict[str, Any]] = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video file: {path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS ({fps}) reported for video: {path}")
        if not math.isfinite(frame_count) or frame_count <= 0:
            raise ValueError(
                f"Invalid frame count ({frame_count}) reported for video: {path}"
            )

        duration_seconds = frame_count / fps
        num_records = max(1, math.ceil(duration_seconds))
        max_frame_idx = max(0, int(frame_count) - 1)

        targets: dict[int, list[int]] = defaultdict(list)
        for frame_id in range(num_records):
            target_idx = min(max_frame_idx, int(round(frame_id * fps)))
            targets[target_idx].append(frame_id)

        last_target_idx = max(targets)
        current_idx = 0
        while current_idx <= last_target_idx:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            if current_idx in targets:
                thumbnail = _resize_for_thumbnail(frame, max_width)
                for frame_id in targets[current_idx]:
                    out_path = frames_dir / f"{resolved_clip_id}_{frame_id:04d}.jpg"
                    saved = cv2.imwrite(
                        str(out_path),
                        thumbnail,
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                    )
                    if not saved:
                        raise OSError(f"Failed to write thumbnail: {out_path}")

                    extracted.append(
                        {
                            "clip_id": resolved_clip_id,
                            "frame_id": frame_id,
                            "thumbnail_path": out_path.as_posix(),
                            "frame": frame,
                        }
                    )

            current_idx += 1
    finally:
        capture.release()

    if not extracted:
        raise ValueError(f"No readable frames extracted from video: {path}")

    extracted.sort(key=lambda item: int(item["frame_id"]))
    return extracted


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Lazy-load a pretrained Ultralytics YOLO model (zero custom training)."""
    from ultralytics import YOLO

    return YOLO(str(model_path))


def detect_objects(
    frame: Any,
    model: Any,
    *,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    enhance_dark_frames: bool = True,
    dark_luma_threshold: float = DEFAULT_DARK_LUMA_THRESHOLD,
    allowed_classes: frozenset[str] | None = SECURITY_RELEVANT_CLASSES,
) -> tuple[list[str], bool]:
    """Run CPU YOLOv8s detection on a frame, retrying dark empty frames with CLAHE."""
    if not (0.0 <= conf_threshold <= 1.0):
        raise ValueError(
            f"conf_threshold must be between 0.0 and 1.0, got {conf_threshold}"
        )

    raw_results = model.predict(
        source=frame, conf=conf_threshold, device="cpu", verbose=False
    )
    labels = _extract_labels(raw_results, model, allowed_classes=allowed_classes)

    if not labels and enhance_dark_frames:
        mean_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        if mean_luma < dark_luma_threshold:
            enhanced = _enhance_low_light_frame(frame)
            enhanced_results = model.predict(
                source=enhanced, conf=conf_threshold, device="cpu", verbose=False
            )
            labels = _extract_labels(
                enhanced_results, model, allowed_classes=allowed_classes
            )

    return labels, bool(labels)


def process_video_detections(
    video_path: str | Path,
    model: Any | None = None,
    *,
    output_dir: str | Path = "data/frames",
    clip_id: str | None = None,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    max_width: int = DEFAULT_MAX_WIDTH,
    enhance_dark_frames: bool = True,
) -> list[dict[str, Any]]:
    """Extract 1 FPS thumbnails and run YOLOv8s detection for a full video clip."""
    active_model = model if model is not None else load_model()
    frames = extract_frames(
        video_path,
        output_dir=output_dir,
        clip_id=clip_id,
        max_width=max_width,
    )

    records: list[dict[str, Any]] = []
    for item in frames:
        yolo_objects, has_detections = detect_objects(
            item["frame"],
            active_model,
            conf_threshold=conf_threshold,
            enhance_dark_frames=enhance_dark_frames,
        )
        records.append(
            {
                "clip_id": item["clip_id"],
                "frame_id": item["frame_id"],
                "thumbnail_path": item["thumbnail_path"],
                "yolo_objects": yolo_objects,
                "has_detections": has_detections,
            }
        )

    return records


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to extract 1 FPS frames and summarize YOLOv8s detections."""
    parser = argparse.ArgumentParser(
        description="Extract 1 FPS JPEG thumbnails and run pretrained YOLOv8s detection."
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("data/videos"),
        help="Directory containing input .mp4 video clips (default: data/videos).",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/frames"),
        help="Directory where JPEG thumbnails are saved (default: data/frames).",
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        help="Optional clip IDs (without .mp4) to process; defaults to all .mp4 files.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=f"YOLO confidence threshold (default: {DEFAULT_CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"Pretrained YOLO weights path or name (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--no-enhance-dark",
        action="store_true",
        help="Disable CLAHE contrast retry on dark frames with empty raw detections.",
    )
    args = parser.parse_args(argv)

    if args.clips:
        video_paths = [args.videos_dir / f"{clip}.mp4" for clip in args.clips]
    else:
        video_paths = sorted(args.videos_dir.glob("*.mp4"))
        if not video_paths:
            raise FileNotFoundError(f"No .mp4 files found in {args.videos_dir}")

    model = load_model(args.model)
    for video_path in video_paths:
        records = process_video_detections(
            video_path,
            model=model,
            output_dir=args.frames_dir,
            conf_threshold=args.conf,
            enhance_dark_frames=not args.no_enhance_dark,
        )
        total = len(records)
        detected_records = [r for r in records if r["has_detections"]]
        label_counts: Counter[str] = Counter()
        for r in detected_records:
            label_counts.update(r["yolo_objects"])

        print(f"=== {video_path.stem} ===")
        print(
            f"Total frames: {total} | Frames with detections: {len(detected_records)} "
            f"| Empty frames: {total - len(detected_records)}"
        )
        print(f"Label frame counts: {dict(sorted(label_counts.items()))}")
        for r in detected_records:
            print(
                f"  frame {r['frame_id']:02d} ({r['thumbnail_path']}): "
                f"{r['yolo_objects']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
