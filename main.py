#!/usr/bin/env python3
"""
PixelCam -- click-to-measure camera tool for Raspberry Pi Camera Module 3 (IMX708).

Run:  python3 fablefeed.py

Controls
--------
  Left click   : place first point, then left click again to place second point
                 (hold SHIFT to snap to first point's axis)
  q            : snap second point to first point's nearest axis (after the fact)
  c            : start calibration (type the known length in the on-screen box,
                 ENTER, then place two points, then ENTER again to save)
  ENTER        : calibration: confirm length / save calibration
  scroll up    : zoom in at cursor
  scroll down  : zoom back out to full preview
  r            : rotate the feed 90 degrees (clears current points)
  x            : clear points
  ESC          : cancel calibration (if calibrating), otherwise quit
"""

import json
import math
import os

import cv2
import numpy as np
from picamera2 import Picamera2

try:
    from libcamera import controls as libcam_controls
except ImportError:
    libcam_controls = None

# ------------------------------ configuration -------------------------------

CAPTURE_SIZE = (4608, 2592)         # FULL native IMX708 resolution -- every pixel used
FALLBACK_WINDOW_SIZE = (1280, 720)  # only used if the screen size can't be detected
ROTATION = 0                        # 0 / 90 / 180 / 270 degrees (cycled at runtime with 'r')
ZOOM_STEP = 1.25                    # zoom factor per scroll-wheel click
MAX_SCALE = 32.0                    # max display pixels per frame pixel
BUFFER_COUNT = 2                    # full-res RGB buffers are ~36 MB each; keep this low
CAL_FILE = "pixelcam_calibration.json"
WINDOW_NAME = "PixelCam"

FONT = cv2.FONT_HERSHEY_SIMPLEX
VALID_NUM_CHARS = "0123456789."


def get_screen_size():
    """Detect desktop resolution so the fullscreen canvas maps 1:1 to screen pixels."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return FALLBACK_WINDOW_SIZE


class PixelCam:
    MEASURE, CAL_INPUT, CAL_POINTS = range(3)

    def __init__(self, window_size):
        self.win_w, self.win_h = window_size
        self.rotation = ROTATION % 360
        self.scale = None            # display px per frame px (None = fit-to-window)
        self.x0, self.y0 = 0.0, 0.0  # top-left of view rectangle, in frame coords
        self.map = None              # exact frame<->display mapping for the shown image
        self.fsize = None            # (w, h) of the (rotated) frame
        self.p1 = None               # points, in frame coords (used by measure AND calibrate)
        self.p2 = None
        self.cal_len_in = None       # confirmed calibration length (inches)
        self.cal_text = ""           # length currently being typed in the UI
        self.cal_msg = None          # calibration error/help message shown in the UI
        self.mils_per_px = None      # thousandths of an inch per (frame) pixel
        self.mode = self.MEASURE
        self.mouse = (0, 0)
        self.shift = False
        self.load_calibration()

    # ------------------------ calibration persistence -----------------------

    def load_calibration(self):
        if not os.path.exists(CAL_FILE):
            return
        try:
            with open(CAL_FILE) as f:
                data = json.load(f)
            if tuple(data.get("capture_size", ())) != tuple(CAPTURE_SIZE):
                print("WARNING: saved calibration used a different capture size; ignoring it. "
                      "Please recalibrate.")
                return
            self.mils_per_px = float(data["mils_per_px"])
            print(f"Loaded calibration: {self.mils_per_px:.4f} thousandths of an inch per pixel")
        except Exception as e:
            print(f"Could not load calibration: {e}")

    def save_calibration(self):
        with open(CAL_FILE, "w") as f:
            json.dump({"mils_per_px": self.mils_per_px,
                       "capture_size": list(CAPTURE_SIZE)}, f, indent=2)
        print(f"Saved calibration to {CAL_FILE}")

    # ---------------------------- calibration flow --------------------------

    def start_calibration(self):
        self.cal_text = ""
        self.cal_msg = None
        self.p1 = self.p2 = None
        self.mode = self.CAL_INPUT

    def cancel_calibration(self):
        self.p1 = self.p2 = None
        self.cal_msg = None
        self.mode = self.MEASURE

    def cal_input_key(self, key):
        """Keyboard handling while typing the calibration length in the UI."""
        if key in (13, 10):                                # ENTER: confirm length
            try:
                val = float(self.cal_text)
            except ValueError:
                self.cal_msg = "Please enter a valid number"
                return
            if val <= 0:
                self.cal_msg = "Length must be positive"
                return
            self.cal_len_in = val
            self.cal_msg = None
            self.p1 = self.p2 = None
            self.mode = self.CAL_POINTS
        elif key == 27:                                    # ESC: cancel
            self.cancel_calibration()
        elif key in (8, 127):                              # BACKSPACE
            self.cal_text = self.cal_text[:-1]
        elif key < 256 and chr(key) in VALID_NUM_CHARS and len(self.cal_text) < 10:
            self.cal_text += chr(key)

    def finish_calibration(self):
        """ENTER pressed while placing calibration points: compute and save."""
        if self.p1 is None or self.p2 is None:
            self.cal_msg = "Place both points before saving (left click twice)"
            return
        dist = math.dist(self.p1, self.p2)
        if dist < 2.0:
            self.cal_msg = "Points are too close together -- re-place them"
            return
        self.mils_per_px = self.cal_len_in * 1000.0 / dist
        self.cal_msg = None
        self.mode = self.MEASURE
        print(f"Calibrated: {dist:.2f} px over {self.cal_len_in} in "
              f"-> {self.mils_per_px:.4f} thousandths of an inch per pixel")
        self.save_calibration()

    # ------------------------------ view / zoom -----------------------------

    def update_view(self, fw, fh):
        win_w, win_h = self.win_w, self.win_h
        fit = min(win_w / fw, win_h / fh)
        if self.scale is None or self.scale < fit:
            self.scale = fit                       # minimum zoom = whole frame visible
        view_w = min(fw, win_w / self.scale)
        view_h = min(fh, win_h / self.scale)
        self.x0 = min(max(self.x0, 0.0), fw - view_w)
        self.y0 = min(max(self.y0, 0.0), fh - view_h)
        ix0, iy0 = int(math.floor(self.x0)), int(math.floor(self.y0))
        ix1 = min(fw, max(ix0 + 1, int(math.ceil(self.x0 + view_w))))
        iy1 = min(fh, max(iy0 + 1, int(math.ceil(self.y0 + view_h))))
        dw = min(win_w, max(1, int(round((ix1 - ix0) * self.scale))))
        dh = min(win_h, max(1, int(round((iy1 - iy0) * self.scale))))
        offx, offy = (win_w - dw) // 2, (win_h - dh) // 2
        sx, sy = dw / (ix1 - ix0), dh / (iy1 - iy0)  # EXACT scale of what is on screen
        self.map = (ix0, iy0, sx, sy, offx, offy, ix1, iy1, dw, dh)

    def render(self, frame):
        fh, fw = frame.shape[:2]
        self.fsize = (fw, fh)
        self.update_view(fw, fh)
        ix0, iy0, sx, sy, offx, offy, ix1, iy1, dw, dh = self.map
        crop = frame[iy0:iy1, ix0:ix1]
        # Zoomed in  -> NEAREST: every block on screen is exactly one real frame pixel.
        # Zoomed out -> AREA:    each screen pixel is the average of the real pixels it covers.
        interp = cv2.INTER_NEAREST if sx >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(crop, (dw, dh), interpolation=interp)
        canvas = np.zeros((self.win_h, self.win_w, 3), dtype=np.uint8)
        canvas[offy:offy + dh, offx:offx + dw] = resized
        return canvas

    def frame_to_disp(self, p):
        ix0, iy0, sx, sy, offx, offy, *_ = self.map
        return (int(round(offx + (p[0] - ix0) * sx)),
                int(round(offy + (p[1] - iy0) * sy)))

    def disp_to_frame(self, x, y):
        ix0, iy0, sx, sy, offx, offy, *_ = self.map
        fx = ix0 + (x - offx + 0.5) / sx
        fy = iy0 + (y - offy + 0.5) / sy
        fw, fh = self.fsize
        return (min(max(fx, 0.0), fw - 1e-6), min(max(fy, 0.0), fh - 1e-6))

    # ------------------------------ interaction -----------------------------

    @staticmethod
    def axis_snap(p1, p2):
        """Snap p2 onto the horizontal or vertical axis through p1 (whichever is nearer)."""
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if abs(dx) >= abs(dy):
            return (p2[0], p1[1])  # mostly horizontal -> kill the y difference
        return (p1[0], p2[1])      # mostly vertical   -> kill the x difference

    def live_second_point(self):
        """Where the second point would land if placed at the current cursor."""
        cur = self.disp_to_frame(*self.mouse)
        return self.axis_snap(self.p1, cur) if self.shift else cur

    def on_mouse(self, event, x, y, flags, param):
        self.shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
        self.mouse = (x, y)
        if self.map is None:
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:                                      # scroll up: zoom in at cursor
                fx, fy = self.disp_to_frame(x, y)
                self.scale = min(self.scale * ZOOM_STEP, MAX_SCALE)
                self.x0 = fx - x / self.scale
                self.y0 = fy - y / self.scale
            else:                                              # scroll down: back to full preview
                self.scale = None
                self.x0 = self.y0 = 0.0
            return
        if self.mode == self.CAL_INPUT:
            return  # keyboard-entry mode: ignore clicks
        # Identical point placement for MEASURE and CAL_POINTS (shift/q both work).
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.p1 is None or self.p2 is not None:
                self.p1, self.p2 = self.disp_to_frame(x, y), None
            else:
                fpt = self.disp_to_frame(x, y)
                self.p2 = self.axis_snap(self.p1, fpt) if self.shift else fpt

    # -------------------------------- drawing -------------------------------

    @staticmethod
    def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
        cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)

    def measurement_text(self, p1, p2):
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        dist_px = math.hypot(dx, dy)
        ang = -math.degrees(math.atan2(dy, dx))  # 0 = right, positive = counter-clockwise
        if self.mils_per_px is not None:
            inches = dist_px * self.mils_per_px / 1000.0
            return f"{inches:.3f} in | {dist_px:.1f} px | {ang:+.1f} deg"
        return f"{dist_px:.1f} px (uncalibrated) | {ang:+.1f} deg"

    def draw_cal_input(self, canvas):
        """On-screen panel for typing the calibration length."""
        w, h = 760, 150
        x0, y0 = (self.win_w - w) // 2, (self.win_h - h) // 2
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (40, 40, 40), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (0, 255, 255), 2)
        self.put_text(canvas, "CALIBRATION", (x0 + 20, y0 + 35), 0.8, (0, 255, 255), 2)
        self.put_text(canvas, "What length is the object you would like to measure with?",
                      (x0 + 20, y0 + 70), 0.6)
        self.put_text(canvas, "(inches -- please use something with an exact length, like a ruler)",
                      (x0 + 20, y0 + 95), 0.5, (180, 180, 180))
        self.put_text(canvas, f"> {self.cal_text}_  inches", (x0 + 20, y0 + 130),
                      0.8, (0, 255, 0), 2)

    def draw_hud(self, canvas):
        # --- FIXED screen-space HUD (never moves with zoom/pan) ---
        y = 30
        if self.mils_per_px is not None:
            self.put_text(canvas, f"{self.mils_per_px:.3f} thousandths of an inch per pixel",
                          (10, y), 0.8, (0, 255, 255), 2)
        else:
            self.put_text(canvas, "NOT CALIBRATED -- press 'c'", (10, y), 0.8, (0, 0, 255), 2)
        y += 32

        sx = self.map[2]
        if sx > 1.001:
            self.put_text(canvas, f"WARNING: DIGITAL ZOOM! ({sx:.1f}x past native pixels)",
                          (10, y), 0.7, (0, 0, 255), 2)
            y += 30

        placing = self.mode in (self.MEASURE, self.CAL_POINTS)
        line_color = (255, 0, 255) if self.mode == self.CAL_POINTS else (0, 255, 0)

        # Measurement readout: fixed top-left position, independent of zoom.
        cur = None
        if self.p1 is not None and placing:
            if self.p2 is not None:
                self.put_text(canvas, self.measurement_text(self.p1, self.p2),
                              (10, y), 0.75, line_color, 2)
            else:
                cur = self.live_second_point()
                self.put_text(canvas, self.measurement_text(self.p1, cur),
                              (10, y), 0.65, (200, 200, 200), 1)

        # Calibration error/help message
        if self.cal_msg:
            self.put_text(canvas, self.cal_msg, (10, self.win_h - 44), 0.6, (0, 0, 255), 2)

        # Instructions (fixed at the bottom)
        if self.mode == self.CAL_INPUT:
            msg = "Type the length | ENTER: confirm | BACKSPACE: delete | ESC: cancel"
        elif self.mode == self.CAL_POINTS:
            if self.p1 is None:
                msg = f"CALIBRATION ({self.cal_len_in} in): left-click the LEFT edge"
            elif self.p2 is None:
                msg = (f"CALIBRATION ({self.cal_len_in} in): left-click the RIGHT edge "
                       "(hold SHIFT to axis-snap)")
            else:
                msg = (f"CALIBRATION ({self.cal_len_in} in): ENTER: save calibration | "
                       "q: axis-snap | click to re-place | ESC: cancel")
        elif self.p1 is None:
            msg = "Left click to specify first point"
        elif self.p2 is None:
            msg = "Left click to specify second point (hold SHIFT to axis-snap)"
        else:
            msg = "q: axis-snap 2nd point | x: clear | click to re-place | ESC: quit"
        self.put_text(canvas, msg, (10, self.win_h - 12), 0.6, (255, 255, 255), 1)

        # --- Frame-anchored graphics (these SHOULD move with zoom/pan) ---
        if self.p1 is not None and placing:
            d1 = self.frame_to_disp(self.p1)
            if self.p2 is None and cur is not None:
                cv2.line(canvas, d1, self.frame_to_disp(cur), (160, 160, 160), 1, cv2.LINE_AA)
            elif self.p2 is not None:
                d2 = self.frame_to_disp(self.p2)
                cv2.line(canvas, d1, d2, line_color, 1, cv2.LINE_AA)
                cv2.drawMarker(canvas, d2, (0, 0, 255), cv2.MARKER_CROSS, 17, 1)
            cv2.drawMarker(canvas, d1, line_color, cv2.MARKER_CROSS, 17, 1)

        if self.mode == self.CAL_INPUT:
            self.draw_cal_input(canvas)


def main():
    picam2 = Picamera2()
    cfg = picam2.create_preview_configuration(
        main={"size": CAPTURE_SIZE, "format": "RGB888"},
        buffer_count=BUFFER_COUNT)
    picam2.configure(cfg)
    if libcam_controls is not None:
        try:
            picam2.set_controls({"AfMode": libcam_controls.AfModeEnum.Continuous})
        except Exception:
            pass  # no autofocus available; carry on
    picam2.start()

    app = PixelCam(get_screen_size())
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_GUI_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW_NAME, app.on_mouse)
    print(__doc__)

    try:
        while True:
            frame = picam2.capture_array()
            k = (app.rotation // 90) % 4
            if k:
                frame = np.ascontiguousarray(np.rot90(frame, k))
            canvas = app.render(frame)
            app.draw_hud(canvas)
            cv2.imshow(WINDOW_NAME, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:                                     # no key pressed
                continue
            if app.mode == app.CAL_INPUT:                      # typing mode owns the keyboard
                app.cal_input_key(key)
            elif key == 27:                                    # ESC
                if app.mode == app.CAL_POINTS:
                    app.cancel_calibration()
                else:
                    break
            elif key in (13, 10) and app.mode == app.CAL_POINTS:  # ENTER: save calibration
                app.finish_calibration()
            elif key == ord('c'):
                app.start_calibration()
            elif key == ord('q'):
                if app.p1 is not None and app.p2 is not None:
                    app.p2 = app.axis_snap(app.p1, app.p2)
            elif key == ord('x'):
                app.p1 = app.p2 = None
            elif key == ord('r'):
                app.rotation = (app.rotation + 90) % 360
                app.p1 = app.p2 = None
                app.scale = None
    finally:
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
