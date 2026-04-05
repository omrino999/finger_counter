import argparse
import random
import sys
from collections import deque
from pathlib import Path
from statistics import median

import cv2

from finger_counter import count_raised
from hand_detector import HandDetector

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "kaggleDS" / "files"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def _list_dataset_videos(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    found: list[Path] = []
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            found.append(p.resolve())
    return sorted(found)


def _resolve_video_path(s: str) -> Path:
    p = Path(s)
    if p.is_file():
        return p.resolve()
    p2 = ROOT / s
    if p2.is_file():
        return p2.resolve()
    return p


def _open_file_capture(path: Path) -> tuple[cv2.VideoCapture | None, str]:
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap, f"{path.parent.name}/{path.name}"
    cap.release()
    return None, ""


def _get_fps(cap: cv2.VideoCapture, fallback: float = 30.0) -> float:
    """Read actual FPS from a capture; fall back to *fallback* if invalid."""
    f = cap.get(cv2.CAP_PROP_FPS)
    return f if 1.0 <= f <= 240.0 else fallback


def main():
    parser = argparse.ArgumentParser(
        description="Finger-counting demo on Kaggle dataset videos or webcam.",
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=None,
        help="Explicit video path. If omitted, a random file under kaggleDS/files is used.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Use the webcam instead of dataset files.",
    )
    parser.add_argument(
        "--no-random",
        action="store_true",
        help="With no positional video, use the first sorted dataset file instead of random.",
    )
    parser.add_argument(
        "--no-roi-filter",
        action="store_true",
        help="Disable upper-frame / small-bbox rejection (for debugging).",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=5,
        metavar="N",
        help="Show median finger count over the last N frames (0 = off). Default: 5.",
    )
    args = parser.parse_args()

    dataset_videos = _list_dataset_videos(DATASET_ROOT)

    use_webcam = args.webcam
    cap: cv2.VideoCapture | None = None
    source_label = ""
    current_idx: int | None = None
    current_path: Path | None = None

    if use_webcam:
        cap = cv2.VideoCapture(0)
        source_label = "webcam (0)"
    elif args.video is not None:
        current_path = _resolve_video_path(args.video)
        if not current_path.is_file():
            print(f"Error: video not found: {current_path}", file=sys.stderr)
            sys.exit(1)
        cap, source_label = _open_file_capture(current_path)
        if cap is None:
            print(f"Error: could not open video: {current_path}", file=sys.stderr)
            sys.exit(1)
        if dataset_videos and current_path in dataset_videos:
            current_idx = dataset_videos.index(current_path)
    else:
        if not dataset_videos:
            print(
                f"No videos under {DATASET_ROOT} — falling back to webcam.",
                file=sys.stderr,
            )
            cap = cv2.VideoCapture(0)
            source_label = "webcam (0)"
            use_webcam = True
        else:
            current_idx = 0 if args.no_random else random.randrange(len(dataset_videos))
            current_path = dataset_videos[current_idx]
            cap, source_label = _open_file_capture(current_path)
            if cap is None:
                print(f"Error: could not open: {current_path}", file=sys.stderr)
                sys.exit(1)
            try:
                shown = current_path.relative_to(ROOT)
            except ValueError:
                shown = current_path
            print(f"Dataset: {len(dataset_videos)} videos — starting at {shown}")

    if cap is None or not cap.isOpened():
        print("Error: could not open video source.", file=sys.stderr)
        sys.exit(1)

    fps: float = _get_fps(cap)

    if args.no_roi_filter:
        detector = HandDetector(ignore_top_fraction=None, min_bbox_area_norm=None)
    else:
        detector = HandDetector()

    count_hist: deque[int] | None = deque(maxlen=args.smooth) if args.smooth > 0 else None

    def switch_to_video(path: Path) -> bool:
        nonlocal cap, source_label, current_idx, current_path, fps
        new_cap, label = _open_file_capture(path)
        if new_cap is None:
            return False
        if cap is not None:
            cap.release()
        cap = new_cap
        source_label = label
        current_path = path.resolve()
        if dataset_videos and current_path in dataset_videos:
            current_idx = dataset_videos.index(current_path)
        else:
            current_idx = None
        fps = _get_fps(cap)
        detector.reset_video_clock()
        if count_hist is not None:
            count_hist.clear()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return True

    try:
        window = "Gesture App"
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

        help_text = "q quit | r random | n next | p prev (click video window first)"
        if use_webcam:
            help_text = "q quit | webcam mode"

        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (640, 480))
            frame, hands = detector.find_hands(frame, fps=fps)

            display_n = None
            if hands:
                n = count_raised(hands[0])
                if count_hist is not None:
                    count_hist.append(n)
                    display_n = int(median(count_hist))
                else:
                    display_n = n
            elif count_hist is not None:
                count_hist.clear()

            if display_n is not None:
                cv2.putText(
                    frame,
                    str(display_n),
                    (200, 340),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    8.0,
                    (0, 255, 0),
                    16,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                source_label,
                (10, 28),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (220, 220, 220),
                2,
            )
            cv2.putText(
                frame,
                help_text,
                (10, 55),
                cv2.FONT_HERSHEY_PLAIN,
                1.4,
                (180, 220, 180),
                1,
            )

            cv2.imshow(window, frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break

            if not use_webcam and dataset_videos and key != 255:
                if key == ord("r"):
                    choices = [p for p in dataset_videos if p != current_path]
                    pool = choices if choices else dataset_videos
                    switch_to_video(random.choice(pool))
                elif key == ord("n"):
                    if current_idx is None:
                        switch_to_video(dataset_videos[0])
                    else:
                        nxt = (current_idx + 1) % len(dataset_videos)
                        switch_to_video(dataset_videos[nxt])
                elif key == ord("p"):
                    if current_idx is None:
                        switch_to_video(dataset_videos[-1])
                    else:
                        prv = (current_idx - 1) % len(dataset_videos)
                        switch_to_video(dataset_videos[prv])
    finally:
        detector.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
