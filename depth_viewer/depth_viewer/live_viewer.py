"""Live webcam, Depth Anything V2, MediaPipe pose, and 3D visualization."""

import argparse
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from .core import (
    ArmCameraPoints,
    ArmPixels,
    camera_intrinsics_from_hfov,
    reconstruct_right_arm,
    right_arm_pixels,
)


DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
DEFAULT_POSE_MODEL = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker.task"


class DepthAnythingEstimator:
    def __init__(self, model_id: str, device_option: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise RuntimeError(
                "Install PyTorch and Transformers using this folder's README.") from exc

        if device_option == "auto":
            device_option = "cuda" if torch.cuda.is_available() else "cpu"
        if device_option == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        self._torch = torch
        self.device = torch.device(device_option)
        self.model_id = model_id
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_id, torch_dtype=dtype).to(self.device).eval()

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=frame_rgb, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            prediction = self.model(**inputs).predicted_depth
            depth = self._torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze(1).squeeze(0)
        return depth.float().cpu().numpy()

    def close(self) -> None:
        del self.model
        del self.processor
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()


class RightArmPose:
    def __init__(
        self,
        model_path: Path,
        min_detection_confidence: float,
        min_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Pose Landmarker model not found: {model_path}. "
                "Run scripts/download_models.sh.")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError("Install MediaPipe using this folder's README.") from exc

        self.mp = mp
        self.landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        )
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray):
        timestamp_ms = max(self._last_timestamp_ms + 1, round(time.monotonic() * 1000))
        self._last_timestamp_ms = timestamp_ms
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=frame_rgb,
        )
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]

    def close(self) -> None:
        self.landmarker.close()


def _draw_status(frame: np.ndarray, text: str) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(
        frame, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (255, 255, 255), 1, cv2.LINE_AA)


def _draw_arm(frame: np.ndarray, arm: Optional[ArmPixels]) -> None:
    if arm is None:
        return
    cv2.line(frame, arm.elbow, arm.wrist, (0, 0, 255), 3, cv2.LINE_AA)
    for label, point in (("R elbow", arm.elbow), ("R wrist", arm.wrist)):
        cv2.circle(frame, point, 6, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            frame, label, (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _colorize_depth(depth_m: np.ndarray, display_max_m: float) -> np.ndarray:
    if not np.isfinite(display_max_m) or display_max_m <= 0:
        raise ValueError("Depth display maximum must be finite and positive")
    depth = np.asarray(depth_m, dtype=np.float32)
    display = np.clip(depth / display_max_m * 255.0, 0.0, 255.0)
    display = np.nan_to_num(display, nan=0.0, posinf=255.0, neginf=0.0)
    return cv2.applyColorMap(display.astype(np.uint8), cv2.COLORMAP_TURBO)


def _make_3d_viewer(pv):
    plotter = pv.Plotter(window_size=(800, 700))
    plotter.set_background("#18202a")
    plotter.add_axes()
    plotter.add_text(
        "Camera optical frame: X right, Y down, Z forward (meters)",
        position="upper_left", font_size=12, color="white")
    plotter.add_mesh(
        pv.Sphere(radius=0.035, center=(0.0, 0.0, 0.0)),
        color="#ffffff", name="camera_origin")
    for end, color, label in (
        ((0.35, 0.0, 0.0), "#ff5555", "X right"),
        ((0.0, 0.35, 0.0), "#55dd88", "Y down"),
        ((0.0, 0.0, 0.50), "#5599ff", "Z forward"),
    ):
        plotter.add_mesh(pv.Line((0.0, 0.0, 0.0), end),
                         color=color, line_width=3, name=f"axis_{label}")
    plotter.add_text("Waiting for right elbow and wrist", position="lower_left",
                     font_size=11, color="white", name="arm_status")
    plotter.camera_position = [
        (0.0, -0.5, -2.0),
        (0.0, 0.0, 1.5),
        (0.0, -1.0, 0.0),
    ]
    return plotter


def _update_3d_viewer(plotter, pv, points: Optional[ArmCameraPoints]) -> None:
    for name in ("right_arm_line", "right_elbow", "right_wrist"):
        plotter.remove_actor(name, render=False)
    if points is None:
        plotter.add_text(
            "Right arm unavailable (landmarks or depth invalid)",
            position="lower_left", font_size=11, color="white",
            name="arm_status", render=False)
        return
    elbow = np.asarray(points.elbow, dtype=np.float64)
    wrist = np.asarray(points.wrist, dtype=np.float64)
    if not np.all(np.isfinite(elbow)) or not np.all(np.isfinite(wrist)):
        return
    bounds = np.concatenate((elbow, wrist))
    radius = max(0.018, float(max(elbow[2], wrist[2])) * 0.012)
    plotter.add_mesh(
        pv.Line(elbow, wrist), color="#ff3333", line_width=6,
        name="right_arm_line", render=False)
    plotter.add_mesh(
        pv.Sphere(radius=radius, center=elbow), color="#ffd84d",
        name="right_elbow", render=False)
    plotter.add_mesh(
        pv.Sphere(radius=radius, center=wrist), color="#55ddff",
        name="right_wrist", render=False)
    extent = max(1.0, float(np.max(np.abs(bounds))) * 1.2)
    plotter.add_text(
        f"Elbow {elbow[0]:.2f}, {elbow[1]:.2f}, {elbow[2]:.2f} m | "
        f"Wrist {wrist[0]:.2f}, {wrist[1]:.2f}, {wrist[2]:.2f} m",
        position="lower_left", font_size=9, color="white",
        name="arm_status", render=False)
    plotter.render()


def run(args: argparse.Namespace) -> None:
    try:
        import pyvista as pv
    except ImportError as exc:
        raise RuntimeError(
            "PyVista is required for the 3D plot; install requirements.txt.") from exc

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open webcam {args.camera}; try another --camera index.")
    if args.width > 0:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    estimator = None
    pose = None
    plotter = None
    try:
        estimator = DepthAnythingEstimator(args.model, args.device)
        pose = RightArmPose(
            args.pose_model,
            args.pose_detection_confidence,
            args.pose_presence_confidence,
            args.pose_tracking_confidence,
        )
        plotter = _make_3d_viewer(pv)
        frame_window = "Laptop webcam - right elbow to wrist"
        depth_window = "Depth Anything V2 - metric indoor"
        cv2.namedWindow(frame_window, cv2.WINDOW_NORMAL)
        cv2.namedWindow(depth_window, cv2.WINDOW_NORMAL)
        frame_count = 0
        last_reported_fps = 0.0
        fps_started = time.monotonic()

        def update_frame(_timer_id):
            nonlocal frame_count, last_reported_fps, fps_started
            ok, frame = capture.read()
            if not ok:
                print(f"Webcam {args.camera} stopped returning frames")
                plotter.close()
                return
            height, width = frame.shape[:2]
            depth_map = estimator.estimate(frame)
            landmarks = pose.detect(frame)
            arm = (right_arm_pixels(
                landmarks, width, height, args.min_visibility)
                if landmarks is not None else None)
            intrinsics = camera_intrinsics_from_hfov(
                width, height, args.horizontal_fov)
            arm_3d = (reconstruct_right_arm(
                depth_map, arm, intrinsics, args.depth_patch_radius)
                if arm is not None else None)

            frame_view = frame.copy()
            depth_view = _colorize_depth(depth_map, args.depth_display_max_m)
            _draw_arm(frame_view, arm)
            _draw_arm(depth_view, arm)
            depth_view = cv2.resize(
                depth_view, (width, height), interpolation=cv2.INTER_NEAREST)
            frame_count += 1
            elapsed = time.monotonic() - fps_started
            if elapsed >= 1.0:
                last_reported_fps = frame_count / elapsed
                frame_count = 0
                fps_started = time.monotonic()
            if arm is None:
                status = "RIGHT ELBOW/WRIST NOT VISIBLE"
            elif arm_3d is None:
                status = "DEPTH INVALID AT RIGHT ARM PIXELS"
            else:
                status = f"DEPTH READY | {last_reported_fps:.1f} FPS"
            _draw_status(frame_view, status)
            _draw_status(depth_view, status)
            cv2.imshow(frame_window, frame_view)
            cv2.imshow(depth_window, depth_view)
            _update_3d_viewer(plotter, pv, arm_3d)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                plotter.close()

        def update_safely(timer_id):
            try:
                update_frame(timer_id)
            except Exception as exc:
                print(f"Right-arm viewer stopped after an error: {exc}")
                plotter.close()

        plotter.add_timer_event(
            max_steps=1_000_000,
            duration=1,
            callback=update_safely,
        )
        plotter.show(auto_close=False)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if pose is not None:
            pose.close()
        if estimator is not None:
            estimator.close()
        if plotter is not None:
            plotter.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0,
                        help="OpenCV webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--horizontal-fov", type=float, default=65.0,
                        help="Webcam horizontal FOV in degrees for 3D back-projection")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Hugging Face Depth Anything V2 metric model ID")
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--depth-patch-radius", type=int, default=2)
    parser.add_argument("--depth-display-max-m", type=float, default=10.0)
    parser.add_argument("--pose-detection-confidence", type=float, default=0.5)
    parser.add_argument("--pose-presence-confidence", type=float, default=0.5)
    parser.add_argument("--pose-tracking-confidence", type=float, default=0.5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("Stopped.")
    except Exception as exc:
        raise SystemExit(f"Right-arm depth viewer failed: {exc}") from exc


if __name__ == "__main__":
    main()
