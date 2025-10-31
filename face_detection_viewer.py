"""Face detection viewer for a USB UVC camera using OpenCV and Tkinter."""

import argparse
import base64
import platform
import sys
import time
import tkinter as tk
from tkinter import messagebox

import cv2

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
FRAME_INTERVAL_MS = 33  # ~30 FPS refresh
FACE_OVERLAY_SECONDS = 2.0
DEFAULT_STATUS = "Click Detect Faces to highlight faces in the live feed."


class FaceDetectionApp:
    def __init__(self, camera_index: int, width: int, height: int) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.running = True
        self.face_overlay_until = 0.0

        self.cap = self._open_camera()
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"Unable to open camera at index {camera_index}.")

        # Try to set the requested resolution. Hardware may clamp to nearest match.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(
                "Could not load Haar cascade for face detection. "
                "Ensure OpenCV data files are available."
            )

        self.root = tk.Tk()
        self.root.title("USB Camera Face Viewer")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Escape>", lambda _event: self.on_close())

        self.status_message = tk.StringVar(master=self.root, value=DEFAULT_STATUS)

        self.video_label = tk.Label(self.root)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        controls = tk.Frame(self.root)
        controls.pack(fill=tk.X, pady=6)

        detect_button = tk.Button(
            controls,
            text="Detect Faces",
            command=self.request_face_detection,
            width=15,
        )
        detect_button.pack(side=tk.LEFT, padx=4)

        status_label = tk.Label(controls, textvariable=self.status_message, anchor="w")
        status_label.pack(side=tk.LEFT, padx=4, fill=tk.X, expand=True)

        self.photo_image = None  # keep reference to avoid garbage collection

    def _open_camera(self) -> cv2.VideoCapture:
        api_preference = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, api_preference)
        if cap.isOpened():
            return cap
        # Fallback to default API selection if the preferred backend fails.
        fallback_cap = cv2.VideoCapture(self.camera_index)
        return fallback_cap

    def request_face_detection(self) -> None:
        self.face_overlay_until = time.time() + FACE_OVERLAY_SECONDS
        self.status_message.set("Scanning for faces...")

    def update_frame(self) -> None:
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.status_message.set("Camera frame unavailable. Retrying...")
            self.root.after(500, self.update_frame)
            return

        display_frame = frame.copy()

        if time.time() <= self.face_overlay_until:
            face_count = self._highlight_faces(display_frame)
            if face_count:
                self.status_message.set(f"Faces detected: {face_count}")
            else:
                self.status_message.set("No faces detected.")
        elif self.status_message.get() != DEFAULT_STATUS:
            self.status_message.set(DEFAULT_STATUS)

        self._show_frame(display_frame)
        self.root.after(FRAME_INTERVAL_MS, self.update_frame)

    def _highlight_faces(self, frame) -> int:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return len(faces)

    def _show_frame(self, frame) -> None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        success, buffer = cv2.imencode(".png", rgb_frame)
        if not success:
            return
        img_b64 = base64.b64encode(buffer).decode("ascii")
        self.photo_image = tk.PhotoImage(data=img_b64)
        self.video_label.configure(image=self.photo_image)
        self.video_label.image = self.photo_image

    def on_close(self) -> None:
        if not self.running:
            return
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.root.destroy()

    def run(self) -> None:
        try:
            self.update_frame()
            self.root.mainloop()
        except Exception as exc:  # pylint: disable=broad-except
            messagebox.showerror("Error", str(exc))
            self.on_close()
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live camera viewer with face detection button.")
    parser.add_argument("--camera-index", type=int, default=0, help="Index of the UVC camera to open (default: 0).")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Requested capture width in pixels.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Requested capture height in pixels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        app = FaceDetectionApp(args.camera_index, args.width, args.height)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    app.run()


if __name__ == "__main__":
    main()
