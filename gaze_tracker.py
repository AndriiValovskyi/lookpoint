import os
import sys
import ssl
import time
import urllib.request
import tkinter as tk
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def grab_model(path):
    if os.path.exists(path):
        return path
    print("pobieranie modelu twarzy, chwilkę...")
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(MODEL_URL, context=ctx) as resp:
            data = resp.read()
        with open(path, "wb") as f:
            f.write(data)
    except Exception:
        urllib.request.urlretrieve(MODEL_URL, path)
    print("model zapisano w", path)
    return path


def open_cam():
    if sys.platform.startswith("win"):
        c = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not c.isOpened():
            c = cv2.VideoCapture(0)
    else:
        c = cv2.VideoCapture(0)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return c


def get_eye_feats(lm):
    if len(lm) < 474:
        return None, 0.0

    w1 = abs(lm[133].x - lm[33].x)
    if w1 < 1e-6:
        w1 = 1e-6
    mid1_x = (lm[33].x + lm[133].x) / 2.0
    mid1_y = (lm[33].y + lm[133].y) / 2.0
    rx1 = (lm[468].x - mid1_x) / w1
    ry1 = (lm[468].y - mid1_y) / w1
    open1 = abs(lm[145].y - lm[159].y) / w1

    w2 = abs(lm[263].x - lm[362].x)
    if w2 < 1e-6:
        w2 = 1e-6
    mid2_x = (lm[362].x + lm[263].x) / 2.0
    mid2_y = (lm[362].y + lm[263].y) / 2.0
    rx2 = (lm[473].x - mid2_x) / w2
    ry2 = (lm[473].y - mid2_y) / w2
    open2 = abs(lm[374].y - lm[386].y) / w2

    rx = (rx1 + rx2) / 2.0
    ry = (ry1 + ry2) / 2.0
    openness = (open1 + open2) / 2.0

    inter_eye = abs(mid2_x - mid1_x)
    if inter_eye < 1e-6:
        inter_eye = 1e-6
    eye_cx = (mid1_x + mid2_x) / 2.0
    eye_cy = (mid1_y + mid2_y) / 2.0

    nose = lm[1]
    hx = nose.x
    hy = nose.y
    yaw_x = (hx - eye_cx) / inter_eye
    yaw_y = (hy - eye_cy) / inter_eye

    feat = np.array([1.0, rx, ry, rx * rx, ry * ry, rx * ry, hx, hy, yaw_x, yaw_y], dtype=np.float64)
    return feat, openness


def fit_gaze(samples_f, samples_xy):
    X = np.array(samples_f, dtype=np.float64)
    Y = np.array(samples_xy, dtype=np.float64)
    reg = 0.05 * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    A = X.T @ X + reg
    wx = np.linalg.solve(A, X.T @ Y[:, 0])
    wy = np.linalg.solve(A, X.T @ Y[:, 1])
    return wx, wy


def main():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = grab_model(os.path.join(base_dir, "face_landmarker.task"))

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)

    cap = open_cam()
    if not cap.isOpened():
        print("nie udało się otworzyć kamery, sprawdź uprawnienia")
        landmarker.close()
        return

    root = tk.Tk()
    root.title("LookPoint - Śledzenie wzroku")
    scr_w = root.winfo_screenwidth()
    scr_h = root.winfo_screenheight()

    state = {
        "mode": "cal",
        "cal_pts": [
            (0.5, 0.5),
            (0.1, 0.1),
            (0.5, 0.1),
            (0.9, 0.1),
            (0.9, 0.5),
            (0.9, 0.9),
            (0.5, 0.9),
            (0.1, 0.9),
            (0.1, 0.5),
        ],
        "cal_idx": 0,
        "grabbing": False,
        "cur_buf": [],
        "all_f": [],
        "all_xy": [],
        "wx": None,
        "wy": None,
        "gx": scr_w / 2.0,
        "gy": scr_h / 2.0,
        "trail": [],
        "fullscreen": True,
        "overlay": False,
        "start_t": time.time(),
        "last_ts": 0,
        "running": True,
    }

    try:
        root.attributes("-fullscreen", True)
    except Exception:
        root.geometry(f"{scr_w}x{scr_h}+0+0")

    canvas = tk.Canvas(root, bg="gray10", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)

    def quit_app(event=None):
        state["running"] = False
        try:
            cap.release()
        except Exception:
            pass
        try:
            landmarker.close()
        except Exception:
            pass
        root.destroy()

    def start_grab(event=None):
        if state["mode"] == "cal" and not state["grabbing"]:
            state["cur_buf"] = []
            state["grabbing"] = True

    def reset_cal(event=None):
        state["mode"] = "cal"
        state["cal_idx"] = 0
        state["grabbing"] = False
        state["cur_buf"] = []
        state["all_f"] = []
        state["all_xy"] = []
        state["wx"] = None
        state["wy"] = None
        state["trail"] = []
        if state["overlay"]:
            toggle_overlay()

    def toggle_full(event=None):
        state["fullscreen"] = not state["fullscreen"]
        try:
            root.attributes("-fullscreen", state["fullscreen"])
        except Exception:
            pass

    def toggle_overlay(event=None):
        state["overlay"] = not state["overlay"]
        try:
            if state["overlay"]:
                root.attributes("-fullscreen", False)
                state["fullscreen"] = False
                root.geometry(f"{scr_w}x{scr_h}+0+0")
                root.attributes("-topmost", True)
                root.attributes("-alpha", 0.35)
            else:
                root.attributes("-alpha", 1.0)
                root.attributes("-topmost", False)
                root.attributes("-fullscreen", True)
                state["fullscreen"] = True
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", quit_app)
    root.bind("<Escape>", quit_app)
    root.bind("<q>", quit_app)
    root.bind("<Q>", quit_app)
    root.bind("<space>", start_grab)
    root.bind("<Button-1>", start_grab)
    root.bind("<c>", reset_cal)
    root.bind("<C>", reset_cal)
    root.bind("<f>", toggle_full)
    root.bind("<F>", toggle_full)
    root.bind("<o>", toggle_overlay)
    root.bind("<O>", toggle_overlay)

    def tick():
        if not state["running"]:
            return

        ok, frame = cap.read()
        feat = None
        openness = 0.0

        if ok and frame is not None:
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((time.time() - state["start_t"]) * 1000)
            if ts <= state["last_ts"]:
                ts = state["last_ts"] + 1
            state["last_ts"] = ts

            res = landmarker.detect_for_video(mp_img, ts)
            if res.face_landmarks:
                feat, openness = get_eye_feats(res.face_landmarks[0])

        canvas.delete("all")
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 50:
            cw = scr_w
        if ch < 50:
            ch = scr_h

        face_ok = feat is not None and openness > 0.14

        if state["mode"] == "cal":
            idx = state["cal_idx"]
            tx_n, ty_n = state["cal_pts"][idx]
            tx = tx_n * cw
            ty = ty_n * ch

            if state["grabbing"] and face_ok:
                state["cur_buf"].append(feat)
                if len(state["cur_buf"]) >= 18:
                    for item in state["cur_buf"]:
                        state["all_f"].append(item)
                        state["all_xy"].append([tx_n, ty_n])
                    state["grabbing"] = False
                    state["cal_idx"] += 1
                    if state["cal_idx"] >= len(state["cal_pts"]):
                        wx, wy = fit_gaze(state["all_f"], state["all_xy"])
                        state["wx"] = wx
                        state["wy"] = wy
                        state["mode"] = "track"

            ring_col = "yellow" if state["grabbing"] else "red"
            r = 22 if state["grabbing"] else 18
            canvas.create_oval(tx - r, ty - r, tx + r, ty + r, fill=ring_col, outline="white", width=2)
            canvas.create_oval(tx - 4, ty - 4, tx + 4, ty + 4, fill="white", outline="")

            if state["grabbing"]:
                pct = int((len(state["cur_buf"]) / 18.0) * 100)
                msg = f"Punkt {idx + 1}/{len(state['cal_pts'])} - Patrz dalej... {pct}%"
            else:
                msg = f"Punkt {idx + 1}/{len(state['cal_pts'])} - Patrz na czerwoną kropkę i naciśnij SPACJĘ (lub kliknij)"

            status = "Wykryto twarz" if face_ok else "Nie wykryto twarzy (spójrz w kamerę)"
            status_col = "lime green" if face_ok else "orange red"

            canvas.create_text(cw / 2, 30, text=msg, fill="white", font=("Arial", 16, "bold"))
            canvas.create_text(cw / 2, 60, text=status, fill=status_col, font=("Arial", 13))
            canvas.create_text(cw / 2, ch - 25, text="Q lub Esc aby wyjść", fill="gray70", font=("Arial", 11))

        else:
            for gx in range(1, 4):
                xline = cw * (gx / 4.0)
                canvas.create_line(xline, 0, xline, ch, fill="gray22", dash=(4, 6))
            for gy in range(1, 4):
                yline = ch * (gy / 4.0)
                canvas.create_line(0, yline, cw, yline, fill="gray22", dash=(4, 6))

            if face_ok and state["wx"] is not None:
                pred_x = float(np.dot(feat, state["wx"]))
                pred_y = float(np.dot(feat, state["wy"]))
                if pred_x < 0.0:
                    pred_x = 0.0
                if pred_x > 1.0:
                    pred_x = 1.0
                if pred_y < 0.0:
                    pred_y = 0.0
                if pred_y > 1.0:
                    pred_y = 1.0

                target_px = pred_x * cw
                target_py = pred_y * ch

                dx = target_px - state["gx"]
                dy = target_py - state["gy"]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > 8.0:
                    alpha = 0.28 if dist < 120.0 else 0.45
                    state["gx"] = state["gx"] + alpha * dx
                    state["gy"] = state["gy"] + alpha * dy

                state["trail"].append((state["gx"], state["gy"]))
                if len(state["trail"]) > 18:
                    state["trail"].pop(0)

            for i, pt in enumerate(state["trail"]):
                tr = 3 + int(i * 0.4)
                canvas.create_oval(pt[0] - tr, pt[1] - tr, pt[0] + tr, pt[1] + tr, fill="cyan", outline="")

            gx = state["gx"]
            gy = state["gy"]
            canvas.create_oval(gx - 18, gy - 18, gx + 18, gy + 18, outline="lime green", width=3)
            canvas.create_oval(gx - 5, gy - 5, gx + 5, gy + 5, fill="lime green", outline="")
            canvas.create_line(gx - 26, gy, gx + 26, gy, fill="lime green", width=1)
            canvas.create_line(gx, gy - 26, gx, gy + 26, fill="lime green", width=1)

            scr_px = int((gx / cw) * scr_w)
            scr_py = int((gy / ch) * scr_h)
            info = f"Patrzysz na: ({scr_px}, {scr_py})   |   C: kalibracja   O: nakładka   F: pełny ekran   Q/Esc: wyjście"
            canvas.create_text(cw / 2, 24, text=info, fill="white", font=("Arial", 13, "bold"))

            if not face_ok:
                canvas.create_text(cw / 2, 54, text="Zgubiono twarz lub mrugnięcie...", fill="orange red", font=("Arial", 12))

        root.after(15, tick)

    root.after(50, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
