"""CNN fase pertumbuhan selada.
Pemakaian:
    python index.py cek               hitung jumlah foto per fase
    python index.py train             latih model dari folder dataset/
    python index.py predict foto.jpg  analisis satu foto
    python index.py serve             API di http://localhost:5000 (dipakai halaman HTML)
"""
import json
import os
import sys
import time
import urllib.request
 
import cv2
import numpy as np
 
# ===================== KONFIGURASI =====================
IMG_SIZE = (128, 128)
BATCH = 16
EPOCHS = 30
DATASET_DIR = "dataset"
MODEL_PATH = "selada_cnn.keras"
CLASS_NAMES = ["masa_pertumbuhan", "mendekati_panen", "siap_panen"]
CLASS_LABELS = {
    "masa_pertumbuhan": "Masa Pertumbuhan",
    "mendekati_panen": "Mendekati Panen",
    "siap_panen": "Siap Panen",
}
PX_PER_CM = 40      # kalibrasi: berapa piksel = 1 cm (sama dengan CNN_SCALE di HTML)
T1_CM, T2_CM = 6, 9
 
# Firebase Realtime Database (shared project)
FIREBASE_DB_URL = "https://selada-a9428-default-rtdb.asia-southeast1.firebasedatabase.app"  # ambang lebar daun: >=6 cm mendekati panen, >=9 cm siap panen
 
# ===================== FIREBASE =====================
FIREBASE_NODE = "-P56DmqHVTCP5FIhZ7R5"
FIREBASE_BASE_URL = f"{FIREBASE_DB_URL}/{FIREBASE_NODE}"
 
def firebase_put(path, payload):
    """Simpan data ke Firebase Realtime Database via REST PUT."""
    url = f"{FIREBASE_BASE_URL}/{path.strip('/')} .json".replace(" ", "")
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="PUT", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))
 
def firebase_post(path, payload):
    """Tambah record baru dengan ID otomatis Firebase."""
    url = f"{FIREBASE_BASE_URL}/{path.strip('/')} .json".replace(" ", "")
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))
 
def save_cnn_firebase(hasil, filename=None):
    """Simpan hasil CNN ke cnn/terakhir dan cnn/riwayat."""
    payload = dict(hasil)
    payload["filename"] = filename or "-"
    payload["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    firebase_put("cnn/terakhir", payload)
    return firebase_post("cnn/riwayat", payload)
 
 
# ===================== MODEL CNN =====================
# Fase dikenali dari BENTUK & TAMPILAN tanaman (bukan dari ukuran piksel), jadi tidak bergantung jarak foto.
# Augmentasi RandomZoom lebar sengaja dipakai supaya model belajar mengenali selada dari dekat maupun jauh.
def build_model(num_classes=3):
    from tensorflow.keras import layers, models
 
    model = models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        layers.Rescaling(1.0 / 255),
        # augmentasi (aktif hanya saat training)
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom((-0.4, 0.3)),   # diperlebar (sebelumnya 0.1): simulasi foto dekat / jauh
        layers.RandomBrightness(0.15),
 
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
 
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
 
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
 
        layers.Conv2D(256, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
 
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
 
 
def cek_dataset():
    """Hitung jumlah foto per fase. Return dict {kelas: jumlah}."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    jumlah = {}
    for c in CLASS_NAMES:
        d = os.path.join(DATASET_DIR, c)
        jumlah[c] = len([f for f in os.listdir(d) if f.lower().endswith(exts)]) if os.path.isdir(d) else 0
    return jumlah
 
 
def train():
    import tensorflow as tf
 
    jumlah = cek_dataset()
    for c, n in jumlah.items():
        print(f"  {c:18s} {n} foto" + ("   <-- kurang, tambah minimal 30-50" if n < 30 else ""))
    if min(jumlah.values()) == 0:
        sys.exit(f"Folder '{DATASET_DIR}/<fase>/' belum lengkap. Struktur: {DATASET_DIR}/{{{','.join(CLASS_NAMES)}}}/foto.jpg")
 
    common = dict(
        directory=DATASET_DIR, labels="inferred", label_mode="int",
        class_names=CLASS_NAMES, image_size=IMG_SIZE, batch_size=BATCH,
        validation_split=0.2, seed=42,
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", **common)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
 
    # bobot kelas: fase yang fotonya sedikit tidak diabaikan
    total = sum(jumlah.values())
    class_weight = {i: total / (len(CLASS_NAMES) * max(1, jumlah[c])) for i, c in enumerate(CLASS_NAMES)}
 
    model = build_model(len(CLASS_NAMES))
    model.summary()
 
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, class_weight=class_weight)
    model.save(MODEL_PATH)
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"Model tersimpan: {MODEL_PATH} | akurasi validasi: {acc * 100:.1f}%")
 
 
_model = None
 
 
def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            return None
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model
 
 
def cnn_predict(bgr):
    """Persen per fase dari model CNN, atau None jika model belum dilatih (tidak ada angka karangan)."""
    model = get_model()
    if model is None:
        return None
    rgb = cv2.cvtColor(cv2.resize(bgr, IMG_SIZE), cv2.COLOR_BGR2RGB)
    p = model.predict(rgb[None].astype("float32"), verbose=0)[0] * 100
    return {CLASS_LABELS[c]: round(float(v), 1) for c, v in zip(CLASS_NAMES, p)}
 
 
# ===================== VALIDASI: APAKAH INI SELADA? =====================
def is_lettuce(bgr):
    """Cek sederhana warna hijau daun (batas longgar supaya bibit kecil tetap terbaca). Return None jika lolos."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    green = (h >= 33) & (h <= 85) & (s >= 56) & (v >= 51)
    ratio = green.mean()
    if ratio < 0.004:
        return f"Daun hijau hampir tidak terdeteksi ({ratio * 100:.1f}% area gambar)."
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(green.astype(np.uint8), np.ones((13, 13), np.uint8)))
    if n <= 1 or st[1:, cv2.CC_STAT_AREA].max() < 250:
        return "Bentuk daun tidak terdeteksi."
    return None
 
 
def analyze(bgr):
    reason = is_lettuce(bgr)
    if reason:
        return {"selada": False, "alasan": reason}
    cnn = cnn_predict(bgr)
    if cnn is None:
        return {"selada": True, "model": False,
                "alasan": "Model CNN belum dilatih (jalankan: python index.py train)"}
    fase = max(cnn, key=cnn.get)
    return {"selada": True, "model": True, "fase": fase, "keyakinan": cnn[fase], "probabilitas": cnn}
 
 
def read_image_bytes(data):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File bukan gambar valid")
    return img
 
 
def _push(hasil, filename):
    """Kirim hasil ke Firebase; gagal kirim tidak menghentikan program."""
    try:
        save_cnn_firebase(hasil, filename)
        return True
    except Exception as e:
        print(f"[firebase] gagal mengirim: {e}", file=sys.stderr)
        return False
 
 
# ===================== API FLASK =====================
def serve():
    from flask import Flask, jsonify, request
    from flask_cors import CORS
 
    app = Flask(__name__)
    CORS(app)  # izinkan HTML (file:// atau server lain) memanggil API ini
 
    @app.get("/health")
    def health():
        return jsonify({"ok": True, "model": os.path.exists(MODEL_PATH)})
 
    @app.post("/predict")
    def predict():
        f = request.files.get("file")
        if f is None:
            return jsonify({"error": "kirim gambar di field 'file'"}), 400
        try:
            img = read_image_bytes(f.read())
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        hasil = analyze(img)
        if hasil.get("selada") and hasil.get("model"):
            hasil["firebase"] = _push(hasil, f.filename or "")
        return jsonify(hasil)
 
    app.run(host="0.0.0.0", port=5000)
 
 
# ===================== CLI =====================
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "cek":
        for c, n in cek_dataset().items():
            print(f"{c:18s} {n} foto")
    elif cmd == "train":
        train()
    elif cmd == "predict" and len(sys.argv) > 2:
        with open(sys.argv[2], "rb") as fh:
            hasil = analyze(read_image_bytes(fh.read()))
        print(json.dumps(hasil, indent=2, ensure_ascii=False))
    elif cmd == "serve":
        serve()
    else:
        print(__doc__)
 
