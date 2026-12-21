import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

# 1. Önceki adımda kaydedilen CV_32F öznitelik matrisi ve CV_32S etiket vektörünü yükle
data = np.load("/content/features_caltech101.npz")
X_train = data["X_train"].astype(np.float32)   # CV_32F
y_train = data["y_train"].astype(np.int32)     # CV_32S
X_test = data["X_test"].astype(np.float32)     # CV_32F
y_test = data["y_test"].astype(np.int32).flatten()
CLASSES = list(data["classes"])

# -------------------------------------------------------------------------
# GEÇEN HAFTAKİ GÖREV: İki öznitelik vektörü arasındaki yakınlık ölçütü
# -------------------------------------------------------------------------
def cosine_similarity(v1, v2, eps=1e-8):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2 + eps)

# -------------------------------------------------------------------------
# BU HAFTAKİ GÖREV: Kendi En Yakın Komşu (KNN) Sınıflandırıcımız
# -------------------------------------------------------------------------
def custom_knn_predict(X_tr, y_tr, X_te, k=3):
    y_tr_flat = y_tr.flatten()
    preds = []

    for i in range(len(X_te)):
        test_vec = X_te[i]
        similarities = np.array([cosine_similarity(tr_vec, test_vec) for tr_vec in X_tr])
        nearest_idx = np.argsort(similarities)[::-1][:k]
        nearest_labels = y_tr_flat[nearest_idx]

        values, counts = np.unique(nearest_labels, return_counts=True)
        max_count = np.max(counts)
        tied_classes = values[counts == max_count]

        if len(tied_classes) == 1:
            preds.append(tied_classes[0])
        else:
            for lbl in nearest_labels:
                if lbl in tied_classes:
                    preds.append(lbl)
                    break

    return np.array(preds, dtype=np.int32)

# -------------------------------------------------------------------------
# OpenCV KNearest kontrolü (yoksa eşdeğer Öklid KNN kullan)
# -------------------------------------------------------------------------
use_cv_knn = False
knn_cv = None

if hasattr(cv2.ml, "KNearest_create"):
    knn_cv = cv2.ml.KNearest_create()
    use_cv_knn = True
elif hasattr(cv2.ml, "KNearest"):
    knn_cv = cv2.ml.KNearest.create()
    use_cv_knn = True

if use_cv_knn:
    knn_cv.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    ref_name = "cv::ml::KNearest"
else:
    ref_name = "KNearest (Öklid-Ref)"
    print("Not: Özel cv2 derlemesinde ml.KNearest Python bağı yok; eşdeğer Öklid KNN kullanılıyor.\n")

# -------------------------------------------------------------------------
# k = 1, 3, 5 için Karşılaştırma
# -------------------------------------------------------------------------
k_values = [1, 3, 5]
custom_accs = []
ref_accs = []
best_k = None
best_acc = -1
best_preds_custom = None
best_preds_ref = None

print(f"{'k':<4} | {'Kendi KNN (Kosinüs) %':<23} | {ref_name + ' %':<22} | {'Tahmin Uyumu %':<16} | {'Süre (Kendi / Ref)'}")
print("-" * 94)

for k in k_values:
    # Kendi KNN (Kosinüs Benzerliği)
    t0 = time.time()
    y_pred_custom = custom_knn_predict(X_train, y_train, X_test, k=k)
    t_custom = (time.time() - t0) * 1000  # ms

    # Referans KNN (OpenCV veya eşdeğer Öklid)
    t0 = time.time()
    if use_cv_knn:
        _, results, _, _ = knn_cv.findNearest(X_test, k)
        y_pred_ref = results.flatten().astype(np.int32)
    else:
        clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        clf.fit(X_train, y_train.flatten())
        y_pred_ref = clf.predict(X_test).astype(np.int32)
    t_ref = (time.time() - t0) * 1000  # ms

    acc_custom = accuracy_score(y_test, y_pred_custom) * 100
    acc_ref = accuracy_score(y_test, y_pred_ref) * 100
    agreement = np.mean(y_pred_custom == y_pred_ref) * 100

    custom_accs.append(acc_custom)
    ref_accs.append(acc_ref)

    if acc_custom > best_acc:
        best_acc = acc_custom
        best_k = k
        best_preds_custom = y_pred_custom
        best_preds_ref = y_pred_ref

    print(f"{k:<4} | {acc_custom:<23.2f} | {acc_ref:<22.2f} | {agreement:<16.2f} | {t_custom:.1f} ms / {t_ref:.1f} ms")

# -------------------------------------------------------------------------
# Görsel Çıktı: Doğruluk Grafiği + En İyi k için Karışıklık Matrisleri
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

x = np.arange(len(k_values))
width = 0.35
b1 = axes[0].bar(x - width/2, custom_accs, width, label="Kendi KNN (Kosinüs)", color="#4C72B0")
b2 = axes[0].bar(x + width/2, ref_accs, width, label=ref_name, color="#DD8452")
axes[0].set_title("Doğruluk Karşılaştırması (k = 1, 3, 5)")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"k={k}" for k in k_values])
axes[0].set_ylabel("Doğruluk (%)")
axes[0].set_ylim(0, 108)
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

for bar in b1 + b2:
    h = bar.get_height()
    axes[0].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h),
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

for ax, preds, title in [
    (axes[1], best_preds_custom, f"Kendi KNN - Kosinüs (k={best_k})"),
    (axes[2], best_preds_ref, f"{ref_name} (k={best_k})")
]:
    cm = confusion_matrix(y_test, preds)
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="white" if cm[r, c] > cm.max()/2 else "black", fontsize=9)

plt.tight_layout()
plt.show()



Not: Özel cv2 derlemesinde ml.KNearest Python bağı yok; eşdeğer Öklid KNN kullanılıyor.

k    | Kendi KNN (Kosinüs) %   | KNearest (Öklid-Ref) % | Tahmin Uyumu %   | Süre (Kendi / Ref)
----------------------------------------------------------------------------------------------
1    | 68.24                   | 68.24                  | 100.00           | 736.3 ms / 99.1 ms
3    | 67.57                   | 66.89                  | 87.84            | 755.7 ms / 28.7 ms
5    | 67.57                   | 68.92                  | 92.57            | 771.4 ms / 27.6 ms

