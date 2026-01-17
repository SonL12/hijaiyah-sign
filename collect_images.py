import os
import cv2

# --- PENGATURAN UTAMA (HANYA UBAH BAGIAN INI) ---
# Tentukan kelas/folder mana yang ingin Anda rekam datanya.
# Ganti angka di bawah ini sesuai kebutuhan.
# Misalnya, jika ingin merekam huruf 'C' yang ada di folder 2, tulis 2.
CLASS_TO_COLLECT = 29  # <-- UBAH ANGKA INI
# --------------------------------------------------

# --- Pengaturan Tambahan ---
DATA_DIR = './data'
dataset_size = 100  # Jumlah gambar per kelas

# --- Inisialisasi Kamera ---
cap = cv2.VideoCapture(0)  # Coba ganti ke 1 atau 2 jika kamera tidak muncul
if not cap.isOpened():
    print("Error: Tidak bisa membuka kamera.")
    exit()

# --- Membuat Folder Kelas ---
class_dir = os.path.join(DATA_DIR, str(CLASS_TO_COLLECT))
if not os.path.exists(class_dir):
    os.makedirs(class_dir)
    print(f"Folder '{class_dir}' berhasil dibuat.")

print(f"Mengumpulkan data untuk kelas {CLASS_TO_COLLECT}...")

# --- Proses Pengambilan Gambar ---

# Tampilkan pesan "Ready"
while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal mengambil frame, coba lagi...")
        continue
    cv2.putText(frame, f'Kelas {CLASS_TO_COLLECT}: Siap? Tekan "Q"!', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imshow('frame', frame)
    if cv2.waitKey(25) == ord('q'):
        break

# Hitung jumlah file yang sudah ada untuk melanjutkan, bukan mengulang
try:
    counter = len(os.listdir(class_dir))
except FileNotFoundError:
    counter = 0

print(f"Memulai dari gambar ke-{counter}...")

# Pengambilan gambar
while counter < dataset_size:
    ret, frame = cap.read()
    if not ret:
        continue

    cv2.imshow('frame', frame)
    cv2.waitKey(25)  # Jeda agar gambar tidak terlalu mirip
    cv2.imwrite(os.path.join(class_dir, f'{counter}.jpg'), frame)

    counter += 1
    print(f'Kelas {CLASS_TO_COLLECT}: Gambar {counter}/{dataset_size}')

print(f"\nPengumpulan data untuk kelas {CLASS_TO_COLLECT} selesai.")
cap.release()
cv2.destroyAllWindows()