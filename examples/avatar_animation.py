"""AvatarMixin – avatar image loading, MediaPipe landmarks and animation loop."""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Any

from app_constants import (
    AVATAR_IMAGE_CANDIDATES,
    FACE_LANDMARKER_MODEL,
    FACE_PUPPET_AVAILABLE,
    HOST_NAME,
    LEFT_EYE_LANDMARKS,
    MEDIAPIPE_AVAILABLE,
    MOUTH_LANDMARKS,
    PIL_AVAILABLE,
    RIGHT_EYE_LANDMARKS,
    TEXT_MAIN,
    TEXT_MUTED,
    _FacePuppet,
)

if PIL_AVAILABLE:
    from PIL import Image, ImageTk  # type: ignore[import]

if MEDIAPIPE_AVAILABLE:
    import cv2  # type: ignore[import]
    import numpy as np  # type: ignore[import]
    import mediapipe as mp  # type: ignore[import]
    from mediapipe.tasks.python import BaseOptions  # type: ignore[import]
    from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import]


class AvatarMixin:
    """Mixin providing the avatar image rendering and animation state machine.

    Expects the host class to have:
        avatar_window, avatar_canvas, avatar_photo,
        avatar_source_image, avatar_landmarks, face_puppet,
        avatar_gift_hype_until, avatar_anim_job,
        avatar_prompt_label, avatar_reply_label,
        anim_blink, anim_blink_closing, anim_blink_t, anim_blink_next,
        anim_gaze_x, anim_gaze_y, anim_gaze_tx, anim_gaze_ty, anim_gaze_next,
        anim_mouth, anim_mouth_osc_t,
        anim_breath_t, anim_head_x, anim_head_y,
        anim_last_frame_t,
        current_speaking_request_id, tts_enabled,
        root  (Tk root for after())
    """

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_avatar_source_image(self) -> None:
        if not PIL_AVAILABLE:
            self.avatar_source_image = None
            return
        for candidate in AVATAR_IMAGE_CANDIDATES:
            if candidate.exists():
                self.avatar_source_image = Image.open(candidate).convert("RGB")
                self.avatar_landmarks = self._detect_avatar_landmarks(self.avatar_source_image)
                if FACE_PUPPET_AVAILABLE and self.avatar_landmarks:
                    threading.Thread(target=self._build_face_puppet, daemon=True).start()
                return
        self.avatar_source_image = None
        self.avatar_landmarks = None

    def _build_face_puppet(self) -> None:
        """Build the Delaunay mesh puppet in a background thread (one-time)."""
        try:
            if self.avatar_source_image is None or self.avatar_landmarks is None:
                return
            portrait_np = np.array(self.avatar_source_image)
            pts = self.avatar_landmarks.get("points", [])
            if len(pts) < 100:
                return
            self.face_puppet = _FacePuppet(portrait_np, pts)
        except Exception as exc:
            print(f"FacePuppet build failed: {exc}")

    # ── Animation loop ────────────────────────────────────────────────────────

    def _schedule_avatar_animation(self) -> None:
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            return
        self._animate_avatar()

    def _animate_avatar(self) -> None:
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            self.avatar_anim_job = None
            return
        now = time.time()
        dt = min(now - self.anim_last_frame_t, 0.1) if self.anim_last_frame_t > 0 else 0.033
        self.anim_last_frame_t = now
        speaking = self.current_speaking_request_id is not None and self.tts_enabled
        hype     = now < self.avatar_gift_hype_until
        self._update_anim_blink(dt, now)
        self._update_anim_gaze(dt, now, speaking, hype)
        self._update_anim_mouth(dt, speaking, hype)
        self._update_anim_head(dt)
        self._render_avatar_frame(speaking=speaking)
        self.avatar_anim_job = self.root.after(33, self._animate_avatar)  # ~30 fps

    # ── Animation state machines ──────────────────────────────────────────────

    def _update_anim_blink(self, dt: float, now: float) -> None:
        if self.anim_blink_next == 0:
            self.anim_blink_next = now + random.uniform(1.5, 3.5)
        if self.anim_blink_closing:
            elapsed = now - self.anim_blink_t
            close_dur, hold_dur, open_dur = 0.07, 0.03, 0.11
            total = close_dur + hold_dur + open_dur
            if elapsed < close_dur:
                self.anim_blink = elapsed / close_dur
            elif elapsed < close_dur + hold_dur:
                self.anim_blink = 1.0
            elif elapsed < total:
                self.anim_blink = 1.0 - (elapsed - close_dur - hold_dur) / open_dur
            else:
                self.anim_blink = 0.0
                self.anim_blink_closing = False
                self.anim_blink_next = now + random.uniform(1.5, 4.0)
        elif now >= self.anim_blink_next:
            self.anim_blink_closing = True
            self.anim_blink_t = now

    def _update_anim_gaze(self, dt: float, now: float, speaking: bool, hype: bool) -> None:
        if self.anim_gaze_next == 0 or now >= self.anim_gaze_next:
            if hype:
                self.anim_gaze_tx   = random.uniform(-0.9, 0.9)
                self.anim_gaze_ty   = random.uniform(-0.4, 0.3)
                self.anim_gaze_next = now + random.uniform(0.25, 0.7)
            elif speaking:
                opts_x = [-0.5, -0.35, 0.0, 0.0, 0.35, 0.5]
                self.anim_gaze_tx   = random.choice(opts_x)
                self.anim_gaze_ty   = random.uniform(-0.2, 0.1)
                self.anim_gaze_next = now + random.uniform(0.8, 2.5)
            else:
                opts_x = [0.0, -0.7, 0.7, -0.55, 0.55, -0.4, 0.4, 0.0, -0.3, 0.3]
                self.anim_gaze_tx   = random.choice(opts_x)
                self.anim_gaze_ty   = random.uniform(-0.3, 0.15)
                self.anim_gaze_next = now + random.uniform(0.8, 2.5)
        speed = 4.5 if hype else (2.5 if speaking else 2.0)
        self.anim_gaze_x += (self.anim_gaze_tx - self.anim_gaze_x) * min(1.0, speed * dt)
        self.anim_gaze_y += (self.anim_gaze_ty - self.anim_gaze_y) * min(1.0, speed * dt)

    def _update_anim_mouth(self, dt: float, speaking: bool, hype: bool) -> None:
        self.anim_mouth_osc_t += dt
        if speaking or hype:
            scale = 1.3 if hype else 1.0
            osc = (
                math.sin(self.anim_mouth_osc_t * 7.3)  * 0.35
                + math.sin(self.anim_mouth_osc_t * 3.17) * 0.28
                + math.sin(self.anim_mouth_osc_t * 11.9) * 0.16
            ) * scale
            target = max(0.04, min(0.62, 0.32 + osc * 0.42))
        else:
            target = 0.0
        self.anim_mouth += (target - self.anim_mouth) * min(1.0, 14.0 * dt)

    def _update_anim_head(self, dt: float) -> None:
        self.anim_breath_t += dt
        tau = 2 * math.pi
        t = self.anim_breath_t
        self.anim_head_y = (
            math.sin(t * tau * 0.18) * 7.0
            + math.sin(t * tau * 0.33) * 3.0
        )
        self.anim_head_x = (
            math.sin(t * tau * 0.07) * 9.0
            + math.sin(t * tau * 0.14) * 4.0
        )

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render_avatar_frame(self, speaking: bool) -> None:
        if self.avatar_canvas is None or not self.avatar_canvas.winfo_exists():
            return
        self.avatar_canvas.delete("all")
        canvas_w = self.avatar_canvas.winfo_width()
        canvas_h = self.avatar_canvas.winfo_height()
        if canvas_w < 120 or canvas_h < 120:
            canvas_w = max(int(self.avatar_canvas.cget("width")), 320)
            canvas_h = max(int(self.avatar_canvas.cget("height")), 480)

        if not PIL_AVAILABLE:
            self.avatar_canvas.create_text(
                canvas_w / 2, canvas_h / 2,
                text="Pillow is not available for avatar rendering.",
                fill=TEXT_MAIN, font=("Segoe UI", 14), width=canvas_w - 40,
            )
            return

        if self.avatar_source_image is None:
            self.avatar_canvas.create_text(
                canvas_w / 2, canvas_h / 2 - 20,
                text=f"{HOST_NAME} portrait not found.", fill=TEXT_MAIN, font=("Segoe UI Semibold", 16),
            )
            self.avatar_canvas.create_text(
                canvas_w / 2, canvas_h / 2 + 20,
                text="Add portrait.png to the active profile folder.",
                fill=TEXT_MUTED, font=("Segoe UI", 12),
            )
            if self.avatar_prompt_label is not None:
                self.avatar_prompt_label.config(text="Prompt: image missing")
            if self.avatar_reply_label is not None:
                self.avatar_reply_label.config(
                    text="Add portrait.png to the active profile folder."
                )
            return

        frame = self._build_avatar_animation_frame(
            self.avatar_source_image.copy(), canvas_w, canvas_h, speaking
        )
        self.avatar_photo = ImageTk.PhotoImage(frame)
        self.avatar_canvas.create_image(canvas_w / 2, canvas_h / 2, image=self.avatar_photo)

    def _build_avatar_animation_frame(
        self, source: "Image.Image", canvas_w: int, canvas_h: int, speaking: bool
    ) -> "Image.Image":
        source_w, source_h = source.size
        using_puppet = self.face_puppet is not None

        if using_puppet:
            head_ry = self.anim_head_x / max(source_w * 0.3, 1.0)
            head_rx = self.anim_head_y / max(source_h * 0.3, 1.0)
            animated_arr = self.face_puppet.render(
                mouth_open=self.anim_mouth,
                blink=self.anim_blink,
                gaze_x=self.anim_gaze_x,
                gaze_y=self.anim_gaze_y,
                head_rx=head_rx,
                head_ry=head_ry,
            )
            source = Image.fromarray(animated_arr)

        cover_scale = max(canvas_w / max(source_w, 1), canvas_h / max(source_h, 1))
        target_w = max(int(source_w * cover_scale), 1)
        target_h = max(int(source_h * cover_scale), 1)
        fitted = source.resize((target_w, target_h))
        left  = max(0, (target_w - canvas_w) // 2)
        top   = max(0, (target_h - canvas_h) // 2)
        frame = fitted.crop((left, top, left + canvas_w, top + canvas_h))

        if MEDIAPIPE_AVAILABLE and (abs(self.anim_head_x) > 0.4 or abs(self.anim_head_y) > 0.4):
            dx, dy = int(round(self.anim_head_x)), int(round(self.anim_head_y))
            arr = np.array(frame)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            arr = cv2.warpAffine(arr, M, (arr.shape[1], arr.shape[0]),
                                 borderMode=cv2.BORDER_REPLICATE)
            frame = Image.fromarray(arr)

        if not using_puppet:
            transformed = self._transform_avatar_landmarks(target_w, target_h, left, top)
            self._apply_avatar_eye_gaze(frame, transformed)
            self._apply_avatar_blink(frame, transformed)
            self._apply_avatar_mouth_animation(frame, transformed)

        return frame

    # ── Pixel-level face manipulations ───────────────────────────────────────

    def _apply_avatar_eye_gaze(
        self,
        frame: "Image.Image",
        transformed: "dict[str, tuple[int,int,int,int]] | None",
    ) -> None:
        if not transformed:
            return
        gaze_x = int(round(self.anim_gaze_x * 5))
        gaze_y = int(round(self.anim_gaze_y * 2))
        if gaze_x == 0 and gaze_y == 0:
            return
        for box in [transformed.get("left_eye"), transformed.get("right_eye")]:
            if not box:
                continue
            left, top, right, bottom = box
            width  = right - left
            height = bottom - top
            if width < 8 or height < 8:
                continue
            pad    = max(abs(gaze_x) + 2, abs(gaze_y) + 2, 6)
            s_l    = max(0, left - pad);  s_t = max(0, top - pad)
            s_r    = min(frame.width, right + pad)
            s_b    = min(frame.height, bottom + pad)
            sample = frame.crop((s_l, s_t, s_r, s_b))
            inner_x = max(0, min(left - s_l + gaze_x, max(sample.width  - width,  0)))
            inner_y = max(0, min(top  - s_t + gaze_y, max(sample.height - height, 0)))
            shifted = sample.crop((inner_x, inner_y, inner_x + width, inner_y + height))
            frame.paste(shifted, (left, top))

    def _apply_avatar_blink(
        self,
        frame: "Image.Image",
        transformed: "dict[str, tuple[int,int,int,int]] | None",
    ) -> None:
        """Squeeze the eye region vertically using only actual photo pixels (no drawing)."""
        blink = self.anim_blink
        if blink < 0.02 or not transformed:
            return
        for key in ("left_eye", "right_eye"):
            box = transformed.get(key)
            if not box:
                continue
            left, top, right, bottom = box
            w, h = right - left, bottom - top
            if w < 4 or h < 4:
                continue
            patch     = frame.crop((left, top, right, bottom))
            visible_h = max(1, int(h * (1.0 - blink * 0.92)))
            lid_h     = h - visible_h
            squeezed  = patch.resize((w, visible_h), Image.BILINEAR)
            new_patch = Image.new("RGB", (w, h))
            if lid_h > 0:
                src_rows = max(1, h // 6)
                lid_src  = patch.crop((0, 0, w, src_rows)).resize((w, lid_h), Image.BILINEAR)
                new_patch.paste(lid_src, (0, 0))
            new_patch.paste(squeezed, (0, lid_h))
            frame.paste(new_patch, (left, top))

    def _apply_avatar_mouth_animation(
        self,
        frame: "Image.Image",
        transformed: "dict[str, tuple[int,int,int,int]] | None",
    ) -> None:
        """Open the mouth by splitting the lip seam and filling with seam pixels."""
        mouth_open = self.anim_mouth
        if mouth_open < 0.02 or not transformed or "mouth" not in transformed:
            return
        left, top, right, bottom = transformed["mouth"]
        w, h = right - left, bottom - top
        if w < 8 or h < 8:
            return
        patch        = frame.crop((left, top, right, bottom))
        max_open_px  = max(1, int(h * 0.45))
        open_px      = max(1, int(max_open_px * mouth_open))
        split_y      = max(1, int(h * 0.44))
        top_half     = patch.crop((0, 0, w, split_y))
        bot_half     = patch.crop((0, split_y, w, h))
        seam_rows    = max(1, min(2, split_y))
        gap_src      = patch.crop((0, split_y - seam_rows, w, split_y + seam_rows))
        gap_fill     = gap_src.resize((w, open_px), Image.BILINEAR)
        combined_h   = split_y + open_px + (h - split_y)
        combined     = Image.new("RGB", (w, combined_h))
        combined.paste(top_half,  (0, 0))
        combined.paste(gap_fill,  (0, split_y))
        combined.paste(bot_half,  (0, split_y + open_px))
        frame.paste(combined.resize((w, h), Image.BILINEAR), (left, top))

    # ── MediaPipe landmark helpers ────────────────────────────────────────────

    def _detect_avatar_landmarks(self, image: "Image.Image | None") -> "dict[str,Any] | None":
        if image is None or not MEDIAPIPE_AVAILABLE or not FACE_LANDMARKER_MODEL.exists():
            return None
        rgb      = np.array(image)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        options  = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL)),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
            result = landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        landmarks = result.face_landmarks[0]
        return {
            "image_size": image.size,
            "points": [(lm.x, lm.y, lm.z) for lm in landmarks],
        }

    def _transform_avatar_landmarks(
        self, target_w: int, target_h: int, left: int, top: int
    ) -> "dict[str, tuple[int,int,int,int]] | None":
        if not self.avatar_landmarks:
            return None
        points = self.avatar_landmarks.get("points")
        if not points:
            return None
        tp = [
            (int(p[0] * target_w) - left, int(p[1] * target_h) - top)
            for p in points
        ]
        return {
            "mouth":     self._points_to_box(tp, MOUTH_LANDMARKS,     pad_x=16, pad_y=12),
            "left_eye":  self._points_to_box(tp, LEFT_EYE_LANDMARKS,  pad_x=14, pad_y=10),
            "right_eye": self._points_to_box(tp, RIGHT_EYE_LANDMARKS, pad_x=14, pad_y=10),
        }

    @staticmethod
    def _points_to_box(
        points: "list[tuple[int,int]]",
        indices: "list[int]",
        pad_x: int,
        pad_y: int,
    ) -> "tuple[int,int,int,int] | None":
        selected = [points[i] for i in indices if 0 <= i < len(points)]
        if not selected:
            return None
        xs = [p[0] for p in selected];  ys = [p[1] for p in selected]
        return (
            max(min(xs) - pad_x, 0),
            max(min(ys) - pad_y, 0),
            max(max(xs) + pad_x, min(xs) - pad_x + 1),
            max(max(ys) + pad_y, min(ys) - pad_y + 1),
        )

    # ── Secondary-window text updater ─────────────────────────────────────────

    def _update_avatar_text(self, item: Any) -> None:
        if self.avatar_prompt_label is None or self.avatar_reply_label is None:
            return
        if getattr(item, "source", "") == "ambient":
            self.avatar_prompt_label.config(text="")
            self.avatar_reply_label.config(text="")
            return
        self.avatar_prompt_label.config(text=item.user_label)
        self.avatar_reply_label.config(text=item.prompt)
