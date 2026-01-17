# inference_classifier.py
import pickle
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from queue import Queue
import os
import uuid

# ========= MUAT MODEL =========
with open('model.p', 'rb') as f:
    model_dict = pickle.load(f)
model = model_dict['model']

# ========= INISIALISASI KAMERA & MEDIAPIPE =========
cap = cv2.VideoCapture(0)  # ganti 1/2 jika perlu
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ========= LABEL (SESUAIKAN DENGAN TRAINING) =========
id_to_char = {
    0:'ا', 1:'ب', 2:'ت', 3:'ث', 4:'ج', 5:'ح', 6:'خ', 7:'د', 8:'ذ', 9:'ر',
    10:'ز', 11:'س', 12:'ش', 13:'ص', 14:'ض', 15:'ط', 16:'ظ', 17:'ع', 18:'غ',
    19:'ف', 20:'ق', 21:'ك', 22:'ل', 23:'م', 24:'ن', 25:'و', 26:'هـ', 27:'لا',
    28:'ء',29:'ي'
}

# ========= TTS ONLINE (gTTS) =========
from gtts import gTTS
from playsound import playsound

tts_queue = Queue()

def tts_worker():
    """Worker supaya TTS tidak menghambat loop kamera."""
    while True:
        text = tts_queue.get()
        if text is None:
            break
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
            tts_queue.task_done()

tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

def speak(text: str):
    """Tambahkan teks ke antrian untuk diucapkan."""
    if text and text.strip():
        tts_queue.put(text.strip())

# ========= PARAMETER ANTI-SPAM & REPEAT =========
# TURUNKAN NILAI INI JIKA KOTAK TIDAK MUNCUL, NAIKKAN JIKA TERLALU SERING SALAH TEBAK
CONF_THRESH = 0.70
COOLDOWN_SEC = 1.0
REPEAT_EVERY_SEC = 3.0
NO_HANDS_RESET_FRAMES = 10

last_spoken = None
last_spoken_time = 0.0
no_hands_counter = 0

# ========= LOOP UTAMA =========
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Gagal mengambil frame.")
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False

    results = hands.process(frame_rgb)
    frame.flags.writeable = True

    left_hand_landmarks, right_hand_landmarks = None, None

    if results.multi_hand_landmarks and results.multi_handedness:
        no_hands_counter = 0
        for i, hand_info in enumerate(results.multi_handedness):
            hand_type = hand_info.classification[0].label
            if hand_type == 'Left':
                left_hand_landmarks = results.multi_hand_landmarks[i]
                mp_drawing.draw_landmarks(frame, left_hand_landmarks, mp_hands.HAND_CONNECTIONS)
            elif hand_type == 'Right':
                right_hand_landmarks = results.multi_hand_landmarks[i]
                mp_drawing.draw_landmarks(frame, right_hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        no_hands_counter += 1
        if no_hands_counter >= NO_HANDS_RESET_FRAMES:
            last_spoken = None

    data_aux = []
    if left_hand_landmarks:
        x_ = [lm.x for lm in left_hand_landmarks.landmark]
        y_ = [lm.y for lm in left_hand_landmarks.landmark]
        min_x, min_y = min(x_), min(y_)
        for lm in left_hand_landmarks.landmark:
            data_aux.append(lm.x - min_x)
            data_aux.append(lm.y - min_y)
    else:
        data_aux.extend([0.0] * 42)

    if right_hand_landmarks:
        x_ = [lm.x for lm in right_hand_landmarks.landmark]
        y_ = [lm.y for lm in right_hand_landmarks.landmark]
        min_x, min_y = min(x_), min(y_)
        for lm in right_hand_landmarks.landmark:
            data_aux.append(lm.x - min_x)
            data_aux.append(lm.y - min_y)
    else:
        data_aux.extend([0.0] * 42)

    delta_x, delta_y = 0.0, 0.0
    if left_hand_landmarks and right_hand_landmarks:
        left_wrist = left_hand_landmarks.landmark[0]
        right_wrist = right_hand_landmarks.landmark[0]
        delta_x = right_wrist.x - left_wrist.x
        delta_y = right_wrist.y - left_wrist.y
    data_aux.append(delta_x)
    data_aux.append(delta_y)

    if results.multi_hand_landmarks:
        feat = np.asarray(data_aux).reshape(1, -1)
        predicted_character = '?'
        best_conf = 0.0

        try:
            proba = model.predict_proba(feat)[0]
            best_idx = int(np.argmax(proba))
            best_conf = float(proba[best_idx])
            raw_class = model.classes_[best_idx]
            try:
                raw_class_int = int(raw_class)
                if raw_class_int in id_to_char:
                    predicted_character = id_to_char[raw_class_int]
                else:
                    predicted_character = str(raw_class)
            except:
                predicted_character = str(raw_class)
        except Exception as e:
            # Fallback jika model tidak mendukung predict_proba
            try:
                pred = model.predict(feat)[0]
                raw_class_int = int(pred)
                if raw_class_int in id_to_char:
                    predicted_character = id_to_char[raw_class_int]
                else:
                    predicted_character = str(pred)
            except:
                 predicted_character = str(pred)
            best_conf = 1.0  # Anggap 100% yakin jika tidak ada proba

        # [DEBUG] Tampilkan skor keyakinan di terminal. Hapus jika sudah tidak perlu.
        print(f"Prediksi: {predicted_character}, Keyakinan: {best_conf:.2f}")

        # HANYA TAMPILKAN & BICARA JIKA KEYAKINAN CUKUP TINGGI
        if best_conf >= CONF_THRESH:
            # Gambar bbox & label
            all_landmarks = results.multi_hand_landmarks
            xs = [lm.x for hand in all_landmarks for lm in hand.landmark]
            ys = [lm.y for hand in all_landmarks for lm in hand.landmark]
            x1 = max(0, int(min(xs) * W) - 20)
            y1 = max(0, int(min(ys) * H) - 20)
            x2 = min(W - 1, int(max(xs) * W) + 20)
            y2 = min(H - 1, int(max(ys) * H) + 20)

            label_show = f"{predicted_character} ({best_conf*100:.0f}%)"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(
                frame, label_show, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3, cv2.LINE_AA
            )

            # TTS trigger dengan cooldown & repeat
            now = time.time()
            can_repeat = (now - last_spoken_time) >= REPEAT_EVERY_SEC
            if (predicted_character != last_spoken) or can_repeat:
                speak(f"{predicted_character}")
                last_spoken = predicted_character
                last_spoken_time = now

    cv2.imshow('frame', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('t'):
        speak("Tes suara online")

# ========= BERESKAN =========
cap.release()
cv2.destroyAllWindows()
tts_queue.put(None)
tts_thread.join(timeout=2.0)