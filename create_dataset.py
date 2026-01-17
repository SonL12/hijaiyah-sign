import os
import pickle
import mediapipe as mp
import cv2

# --- Inisialisasi MediaPipe Hands ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3)

# --- Path ke Folder Data ---
DATA_DIR = './data'

# --- List untuk Menampung Data dan Label ---
data = []
labels = []

print("Memulai pemrosesan dataset...")

# --- Loop Utama untuk Membaca Setiap Gambar ---
for dir_ in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, dir_)
    if not os.path.isdir(class_dir):
        continue

    print(f'Memproses kelas: {dir_}')
    for img_path in os.listdir(class_dir):
        img_full_path = os.path.join(class_dir, img_path)
        img = cv2.imread(img_full_path)
        if img is None:
            print(f"Peringatan: Gagal membaca gambar {img_full_path}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # --- Logika Inti untuk Membuat Fitur ---
        left_hand_landmarks, right_hand_landmarks = None, None

        if results.multi_hand_landmarks and results.multi_handedness:
            for i, hand_info in enumerate(results.multi_handedness):
                hand_type = hand_info.classification[0].label
                if hand_type == 'Left':
                    left_hand_landmarks = results.multi_hand_landmarks[i]
                elif hand_type == 'Right':
                    right_hand_landmarks = results.multi_hand_landmarks[i]

        data_aux = []

        # Fitur BENTUK Tangan KIRI (42 Fitur)
        if left_hand_landmarks:
            x_ = [lm.x for lm in left_hand_landmarks.landmark]
            y_ = [lm.y for lm in left_hand_landmarks.landmark]
            min_x, min_y = min(x_), min(y_)
            for lm in left_hand_landmarks.landmark:
                data_aux.append(lm.x - min_x)
                data_aux.append(lm.y - min_y)
        else:
            data_aux.extend([0.0] * 42)

        # Fitur BENTUK Tangan KANAN (42 Fitur)
        if right_hand_landmarks:
            x_ = [lm.x for lm in right_hand_landmarks.landmark]
            y_ = [lm.y for lm in right_hand_landmarks.landmark]
            min_x, min_y = min(x_), min(y_)
            for lm in right_hand_landmarks.landmark:
                data_aux.append(lm.x - min_x)
                data_aux.append(lm.y - min_y)
        else:
            data_aux.extend([0.0] * 42)

        # Fitur HUBUNGAN Antar Tangan (2 Fitur)
        delta_x, delta_y = 0.0, 0.0
        if left_hand_landmarks and right_hand_landmarks:
            left_wrist = left_hand_landmarks.landmark[0]
            right_wrist = right_hand_landmarks.landmark[0]
            delta_x = right_wrist.x - left_wrist.x
            delta_y = right_wrist.y - left_wrist.y

        data_aux.append(delta_x)
        data_aux.append(delta_y)

        data.append(data_aux)
        labels.append(dir_)

# --- Simpan ke File Pickle ---
print("Menyimpan data ke data.pickle...")
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("Selesai!")