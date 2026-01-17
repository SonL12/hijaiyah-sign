# app_ui.py
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import threading
import time
import uuid
import os
import pickle
import queue

import numpy as np
import cv2

# ====== Optional / soft deps for features ======
try:
    import mediapipe as mp
except Exception as e:
    mp = None

try:
    from gtts import gTTS
    TTS_OK = True
except Exception:
    TTS_OK = False

try:
    from playsound import playsound
    PLAYSOUND_OK = True
except Exception:
    PLAYSOUND_OK = False


# ================== CONFIG / LABELS ===================
ID_TO_CHAR = {0:'ا', 1:'ب', 2:'ت', 3:'ث', 4:'ج', 5:'ح', 6:'خ', 7:'د', 8:'ذ', 9:'ر',
    10:'ز', 11:'س', 12:'ش', 13:'ص', 14:'ض', 15:'ط', 16:'ظ', 17:'ع', 18:'غ',
    19:'ف', 20:'ق', 21:'ك', 22:'ل', 23:'م', 24:'ن', 25:'و', 26:'هـ', 27:'لا',
    28:'ء',29:'ي'} #{i: chr(ord('ا') + i) for i in range(29)}  # 0->A ... 25->Z
DEFAULT_CAMERA_INDEX = 0


class TTSWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self._running = True

    def run(self):
        while self._running:
            item = self.q.get()
            if item is None:
                break
            text = str(item).strip()
            if not text:
                self.q.task_done()
                continue

            if TTS_OK and PLAYSOUND_OK:
                filename = f"tts_{uuid.uuid4().hex}.mp3"
                try:
                    tts = gTTS(text=text, lang='ar')
                    tts.save(filename)
                    playsound(filename)
                except Exception as e:
                    print("[TTS] error:", e)
                finally:
                    try:
                        os.remove(filename)
                    except Exception:
                        pass
            else:
                # fallback: tidak ada TTS/playsound
                print("[TTS] (fallback) ->", text)
            self.q.task_done()

    def speak(self, text: str):
        self.q.put(text)

    def stop(self):
        self._running = False
        self.q.put(None)


class SignApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Classifier - Tkinter")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # States
        self.running = False
        self.draw_landmarks = tk.BooleanVar(value=True)
        self.enable_tts = tk.BooleanVar(value=True)
        self.show_bbox = tk.BooleanVar(value=True)

        self.conf_thresh = tk.DoubleVar(value=0.70)
        self.cooldown_sec = tk.DoubleVar(value=1.0)
        self.repeat_every = tk.DoubleVar(value=3.0)

        self.last_spoken = None
        self.last_spoken_time = 0.0
        self.no_hands_reset_frames = 10
        self.no_hands_counter = 0

        self.pred_var = tk.StringVar(value="-")
        self.conf_var = tk.StringVar(value="-")
        self.fps_var = tk.StringVar(value="-")

        self.cam_index = tk.IntVar(value=DEFAULT_CAMERA_INDEX)

        # Threads/objects
        self.capture_thread = None
        self.cap = None
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.latest_vis = None
        self.tts = TTSWorker()
        self.tts.start()

        # MediaPipe
        if mp is None:
            messagebox.showerror("Error", "mediapipe belum terpasang. `pip install mediapipe`")
            self.root.destroy()
            return

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Model
        try:
            with open('model.p', 'rb') as f:
                model_dict = pickle.load(f)
            self.model = model_dict['model']
        except Exception as e:
            messagebox.showerror("Error", f"Gagal muat model.p: {e}")
            self.root.destroy()
            return

        self.build_ui()
        self.update_preview_loop()

    # ---------------- UI ----------------
    def build_ui(self):
        s = ttk.Style()
        s.configure("TLabel", font=("Segoe UI", 20))
        s.configure("TButton", font=("Segoe UI", 18, "bold"))
        s.configure("TCheckbutton", font=("Segoe UI", 18))
        s.configure("TLabelframe.Label", font=("Segoe UI", 20, "bold"))

        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        # LEFT: video canvas
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=3)
        main.rowconfigure(0, weight=1)

        self.canvas = tk.Label(left, background="#111")
        self.canvas.pack(fill="both", expand=True)

        # RIGHT: controls
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="ns", padx=(10, 0))
        main.columnconfigure(1, weight=0)

        # Prediction panel
        pred_frame = ttk.LabelFrame(right, text="Prediction")
        pred_frame.pack(fill="x", pady=6)
        ttk.Label(pred_frame, text="Char:").grid(row=0, column=0, sticky="w")
        ttk.Label(pred_frame, textvariable=self.pred_var, font=("Segoe UI", 16, "bold")).grid(row=0, column=1, sticky="e")
        ttk.Label(pred_frame, text="Confidence:").grid(row=1, column=0, sticky="w")
        ttk.Label(pred_frame, textvariable=self.conf_var).grid(row=1, column=1, sticky="e")
        ttk.Label(pred_frame, text="FPS:").grid(row=2, column=0, sticky="w")
        ttk.Label(pred_frame, textvariable=self.fps_var).grid(row=2, column=1, sticky="e")

        # Controls
        ctrl = ttk.LabelFrame(right, text="Controls")
        ctrl.pack(fill="x", pady=6)

        ttk.Label(ctrl, text="Camera index:").grid(row=0, column=0, sticky="w")
        cam_entry = ttk.Spinbox(ctrl, from_=0, to=10, width=5, textvariable=self.cam_index)
        cam_entry.grid(row=0, column=1, sticky="e")

        start_btn = ttk.Button(ctrl, text="Start", command=self.start_camera)
        stop_btn = ttk.Button(ctrl, text="Stop", command=self.stop_camera)
        snap_btn = ttk.Button(ctrl, text="Save Snapshot", command=self.save_snapshot)
        start_btn.grid(row=1, column=0, pady=4, sticky="ew")
        stop_btn.grid(row=1, column=1, pady=4, sticky="ew")
        snap_btn.grid(row=2, column=0, columnspan=2, pady=4, sticky="ew")

        # Options
        opt = ttk.LabelFrame(right, text="Options")
        opt.pack(fill="x", pady=6)
        ttk.Checkbutton(opt, text="Draw landmarks", variable=self.draw_landmarks).pack(anchor="w")
        ttk.Checkbutton(opt, text="Show bbox+label", variable=self.show_bbox).pack(anchor="w")
        ttk.Checkbutton(opt, text="Enable TTS", variable=self.enable_tts).pack(anchor="w")

        # Thresholds
        th = ttk.LabelFrame(right, text="Thresholds")
        th.pack(fill="x", pady=6)

        self._add_slider(th, "Conf. Threshold", self.conf_thresh, 0.3, 0.99, 0.01, row=0, fmt="{:.2f}")
        self._add_slider(th, "Cooldown (sec)", self.cooldown_sec, 0.2, 3.0, 0.1, row=1, fmt="{:.1f}")
        self._add_slider(th, "Repeat every (sec)", self.repeat_every, 1.0, 8.0, 0.5, row=2, fmt="{:.1f}")

        # Footer
        footer = ttk.Frame(right)
        footer.pack(fill="x", pady=(10, 0))
        ttk.Button(footer, text="Test TTS", command=self.test_tts).pack(side="left", padx=(0, 6))
        ttk.Button(footer, text="Quit", command=self.on_close).pack(side="right")

    def _add_slider(self, parent, label, var, frm, to, step, row, fmt="{:.2f}"):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        s = ttk.Scale(parent, from_=frm, to=to, orient="horizontal", variable=var)
        s.grid(row=row, column=1, sticky="ew", padx=4)
        parent.columnconfigure(1, weight=1)
        val_label = ttk.Label(parent, width=6)
        val_label.grid(row=row, column=2, sticky="e")

        def updater(*_):
            try:
                val_label.config(text=fmt.format(var.get()))
            except Exception:
                pass
        var.trace_add("write", lambda *_: updater())
        updater()

    # ------------- Camera control -------------
    def start_camera(self):
        if self.running:
            return
        idx = int(self.cam_index.get())
        self.cap = cv2.VideoCapture(idx)
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Error", f"Tidak bisa membuka kamera index {idx}")
            self.cap = None
            return
        self.running = True
        self.capture_thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.capture_thread.start()

    def stop_camera(self):
        self.running = False
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def save_snapshot(self):
        with self.frame_lock:
            frame = self.latest_vis.copy() if self.latest_vis is not None else None
        if frame is None:
            messagebox.showwarning("Info", "Belum ada frame untuk disimpan.")
            return
        fpath = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg;*.jpeg"), ("All Files", "*.*")]
        )
        if not fpath:
            return
        try:
            cv2.imwrite(fpath, frame)
            messagebox.showinfo("Saved", f"Gambar disimpan: {os.path.basename(fpath)}")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal menyimpan: {e}")

    def test_tts(self):
        if not self.enable_tts.get():
            messagebox.showinfo("TTS", "TTS dimatikan.")
            return
        if not (TTS_OK and PLAYSOUND_OK):
            messagebox.showwarning("TTS", "gTTS/playsound belum siap. `pip install gTTS playsound==1.2.2`")
            return
        self.tts.speak("Tes suara dari aplikasi")

    # ------------- Processing / Inference -------------
    def features_from_results(self, results, W, H):
        """
        Bangun vektor fitur mirip dengan kode kamu:
        - 21*2 untuk left (x,y) ter-normalisasi min
        - 21*2 untuk right
        - delta (wrist_right - wrist_left) (x,y)
        Total 42+42+2 = 86 fitur
        """
        left_hand = None
        right_hand = None
        if results.multi_hand_landmarks and results.multi_handedness:
            for i, hand_info in enumerate(results.multi_handedness):
                hand_type = hand_info.classification[0].label
                if hand_type == 'Left':
                    left_hand = results.multi_hand_landmarks[i]
                elif hand_type == 'Right':
                    right_hand = results.multi_hand_landmarks[i]

        data_aux = []

        # Left
        if left_hand:
            lx = [lm.x for lm in left_hand.landmark]
            ly = [lm.y for lm in left_hand.landmark]
            min_x, min_y = min(lx), min(ly)
            for lm in left_hand.landmark:
                data_aux.append(lm.x - min_x)
                data_aux.append(lm.y - min_y)
        else:
            data_aux.extend([0.0] * 42)

        # Right
        if right_hand:
            rx = [lm.x for lm in right_hand.landmark]
            ry = [lm.y for lm in right_hand.landmark]
            min_x, min_y = min(rx), min(ry)
            for lm in right_hand.landmark:
                data_aux.append(lm.x - min_x)
                data_aux.append(lm.y - min_y)
        else:
            data_aux.extend([0.0] * 42)

        # delta wrists
        dx, dy = 0.0, 0.0
        if left_hand and right_hand:
            left_wrist = left_hand.landmark[0]
            right_wrist = right_hand.landmark[0]
            dx = right_wrist.x - left_wrist.x
            dy = right_wrist.y - left_wrist.y
        data_aux.extend([dx, dy])

        return np.asarray(data_aux, dtype=np.float32).reshape(1, -1), left_hand, right_hand

    def draw_overlay(self, frame_bgr, results, W, H, label_text=None):
        if results.multi_hand_landmarks:
            # bbox
            if self.show_bbox.get():
                xs = [lm.x for hand in results.multi_hand_landmarks for lm in hand.landmark]
                ys = [lm.y for hand in results.multi_hand_landmarks for lm in hand.landmark]
                x1 = max(0, int(min(xs) * W) - 20)
                y1 = max(0, int(min(ys) * H) - 20)
                x2 = min(W - 1, int(max(xs) * W) + 20)
                y2 = min(H - 1, int(max(ys) * H) + 20)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 0, 0), 3)

                if label_text:
                    cv2.putText(frame_bgr, label_text, (x1, max(0, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)

            # landmarks
            if self.draw_landmarks.get():
                for hand in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(frame_bgr, hand, self.mp_hands.HAND_CONNECTIONS)

    def maybe_tts(self, char, conf):
        if not self.enable_tts.get():
            return
        now = time.time()
        can_repeat = (now - self.last_spoken_time) >= float(self.repeat_every.get())
        if (char != self.last_spoken) or can_repeat:
            # Ucapkan huruf saja (netral)
            self.tts.speak(f"Huruf {char}")
            self.last_spoken = char
            self.last_spoken_time = now

    def predict_char(self, feat):
        predicted_character = '?'
        best_conf = 0.0
        try:
            proba = self.model.predict_proba(feat)[0]
            best_idx = int(np.argmax(proba))
            best_conf = float(proba[best_idx])
            raw_class = self.model.classes_[best_idx]
            try:
                raw_class_int = int(raw_class)
                predicted_character = ID_TO_CHAR.get(raw_class_int, str(raw_class))
            except Exception:
                predicted_character = str(raw_class)
        except Exception:
            try:
                pred = self.model.predict(feat)[0]
                raw_class_int = int(pred)
                predicted_character = ID_TO_CHAR.get(raw_class_int, str(pred))
            except Exception:
                predicted_character = "?"
            best_conf = 1.0
        return predicted_character, best_conf

    def capture_loop(self):
        prev = time.time()
        frames = 0
        fps = 0.0

        while self.running and self.cap and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break

            H, W = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.hands.process(rgb)

            # reset anti-spam jika lama tak ada tangan
            if results.multi_hand_landmarks and results.multi_handedness:
                self.no_hands_counter = 0
            else:
                self.no_hands_counter += 1
                if self.no_hands_counter >= self.no_hands_reset_frames:
                    self.last_spoken = None

            feat, left_hand, right_hand = self.features_from_results(results, W, H)

            label_text = None
            pred_char, pred_conf = "?", 0.0
            if results.multi_hand_landmarks:
                pred_char, pred_conf = self.predict_char(feat)
                if pred_conf >= float(self.conf_thresh.get()):
                    label_text = f"{pred_char} ({int(pred_conf*100)}%)"
                    self.maybe_tts(pred_char, pred_conf)

            vis = frame.copy()
            self.draw_overlay(vis, results, W, H, label_text)

            with self.frame_lock:
                self.latest_frame = frame
                self.latest_vis = vis

            # UI small stats
            self.pred_var.set(pred_char if label_text else "-")
            self.conf_var.set(f"{pred_conf:.2f}" if label_text else "-")

            frames += 1
            now = time.time()
            if now - prev >= 1.0:
                fps = frames / (now - prev)
                frames = 0
                prev = now
                self.fps_var.set(f"{fps:.1f}")

        # release done in stop_camera()

    def update_preview_loop(self):
        # called by Tkinter every ~30ms
        img = None
        with self.frame_lock:
            if self.latest_vis is not None:
                bgr = self.latest_vis
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Ambil ukuran label canvas
                canvas_w = self.canvas.winfo_width()
                canvas_h = self.canvas.winfo_height()

                # Resize frame sesuai ukuran canvas
                if canvas_w > 0 and canvas_h > 0:
                    rgb = cv2.resize(rgb, (canvas_w, canvas_h))

                img = Image.fromarray(rgb)
        if img is not None:
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.imgtk = imgtk
            self.canvas.configure(image=imgtk)
        else:
            # placeholder text
            self.canvas.configure(text="Klik Start untuk menyalakan kamera", fg="#ddd", font=("Segoe UI", 20))

        self.root.after(30, self.update_preview_loop)

    def on_close(self):
        try:
            self.stop_camera()
        except Exception:
            pass
        try:
            self.tts.stop()
        except Exception:
            pass
        self.root.after(150, self.root.destroy)


def main():
    root = tk.Tk()
    # Sedikit styling
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    s = ttk.Style(root)
    try:
        s.theme_use("clam")
    except Exception:
        pass

    app = SignApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()