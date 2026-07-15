import argparse
import sys

import cv2
import requests


def resize_frame(frame, max_size: int = 640):
    """按比例缩小图像，避免上传过大的帧。"""
    height, width = frame.shape[:2]
    scale = min(max_size / height, max_size / width, 1.0)

    if scale >= 1.0:
        return frame

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Send an offline video to the MMDuet2 API server."
    )
    parser.add_argument(
        "--video_path",
        required=True,
        help="Path to the input video.",
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Question sent before video frames.",
    )
    parser.add_argument(
        "--server_url",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--frame_interval",
        type=float,
        default=2.0,
        help="Send one frame every N seconds. Keep 2.0 initially.",
    )
    parser.add_argument(
        "--max_size",
        type=int,
        default=640,
    )
    args = parser.parse_args()

    session = requests.Session()

    try:
        response = session.post(
            f"{args.server_url}/reset",
            timeout=30,
        )
        response.raise_for_status()

        response = session.post(
            f"{args.server_url}/add_text",
            json={"text": args.question},
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Cannot connect to MMDuet2 server: {exc}")
        return 1

    capture = cv2.VideoCapture(args.video_path)

    if not capture.isOpened():
        print(f"Cannot open video: {args.video_path}")
        return 1

    fps = capture.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if total_frames > 0 else 0.0
    sample_every = max(1, round(fps * args.frame_interval))

    print(f"video: {args.video_path}")
    print(f"fps: {fps:.3f}")
    print(f"frames: {total_frames}")
    print(f"duration: {duration:.2f}s")
    print(f"send one frame every {args.frame_interval:.2f}s")
    print(f"question: {args.question}")
    print("-" * 60)

    frame_index = 0
    sent_frames = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % sample_every != 0:
                frame_index += 1
                continue

            timestamp = frame_index / fps
            frame = resize_frame(frame, max_size=args.max_size)

            success, encoded = cv2.imencode(".jpg", frame)

            if not success:
                print(f"Failed to encode frame at {timestamp:.2f}s")
                frame_index += 1
                continue

            files = {
                "image": (
                    "frame.jpg",
                    encoded.tobytes(),
                    "image/jpeg",
                )
            }

            try:
                response = session.post(
                    f"{args.server_url}/add_image",
                    files=files,
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()
            except requests.RequestException as exc:
                print(f"Failed at {timestamp:.2f}s: {exc}")
                return 1

            sent_frames += 1
            print(
                f"sent frame {sent_frames}, "
                f"video timestamp={timestamp:.2f}s"
            )

            if result.get("response", False):
                model_time = result.get("time", "?")
                content = result.get("content", "")
                print(f"\n[MMDuet2 @ {model_time}s]\n{content}\n")

            frame_index += 1

    finally:
        capture.release()

    print("-" * 60)
    print(f"Finished. Sent {sent_frames} frames.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
