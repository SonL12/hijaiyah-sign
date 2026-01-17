import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# --- Memuat Dataset ---
print("Memuat dataset...")
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

# Mengubah data menjadi format numpy array
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# --- Membagi Data ---
# Membagi data menjadi data latih dan data uji (80% latih, 20% uji)
# stratify=labels memastikan proporsi kelas di data latih dan uji sama
print("Membagi data...")
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# --- Melatih Model ---
model = RandomForestClassifier()

print("Melatih model...")
model.fit(x_train, y_train)

# --- Mengevaluasi Model ---
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f'{score * 100:.2f}% sampel berhasil diklasifikasikan dengan benar!')

# --- Menyimpan Model ---
print("Menyimpan model ke model.p...")
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Selesai!")