import os
import time
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# 1. Veriyi yükle (CV_32F öznitelik matrisi, CV_32S etiket vektörü)
data = np.load("/content/features_caltech101.npz")
X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int32)
X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int32).flatten()
CLASSES = list(data["classes"])

MODEL_DIR = "/content/saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

# OpenCV ml modülü Python'da mevcut mu kontrol et
has_cv_svm = hasattr(cv2.ml, "SVM_create") or hasattr(cv2.ml, "SVM")
has_cv_rtrees = hasattr(cv2.ml, "RTrees_create") or hasattr(cv2.ml, "RTrees")

results_summary = {}

if has_cv_svm and has_cv_rtrees:
    print("OpenCV cv::ml modülü kullanılıyor...\n")
    create_svm = cv2.ml.SVM_create if hasattr(cv2.ml, "SVM_create") else cv2.ml.SVM.create
    load_svm = cv2.ml.SVM_load if hasattr(cv2.ml, "SVM_load") else cv2.ml.SVM.load
    create_rt = cv2.ml.RTrees_create if hasattr(cv2.ml, "RTrees_create") else cv2.ml.RTrees.create
    load_rt = cv2.ml.RTrees_load if hasattr(cv2.ml, "RTrees_load") else cv2.ml.RTrees.load

    train_data = cv2.ml.TrainData_create(X_train, cv2.ml.ROW_SAMPLE, y_train)

    # --- 1. SVM (LINEAR) + trainAuto ---
    t0 = time.time()
    svm_lin = create_svm()
    svm_lin.setType(cv2.ml.SVM_C_SVC)
    svm_lin.setKernel(cv2.ml.SVM_LINEAR)
    svm_lin.trainAuto(train_data, kFold=5)
    lin_path = os.path.join(MODEL_DIR, "svm_linear.xml")
    svm_lin.save(lin_path)
    t_lin = time.time() - t0

    # Test aşamasında dosyadan yükle
    svm_lin_loaded = load_svm(lin_path)
    _, preds_lin = svm_lin_loaded.predict(X_test)
    preds_lin = preds_lin.flatten().astype(np.int32)
    results_summary["SVM (Linear)"] = {
        "preds": preds_lin,
        "acc": accuracy_score(y_test, preds_lin) * 100,
        "info": f"C={svm_lin_loaded.getC():.4f} | Süre: {t_lin:.2f}s",
        "path": lin_path
    }

    # --- 2. SVM (RBF) + trainAuto ---
    t0 = time.time()
    svm_rbf = create_svm()
    svm_rbf.setType(cv2.ml.SVM_C_SVC)
    svm_rbf.setKernel(cv2.ml.SVM_RBF)
    svm_rbf.trainAuto(train_data, kFold=5)
    rbf_path = os.path.join(MODEL_DIR, "svm_rbf.xml")
    svm_rbf.save(rbf_path)
    t_rbf = time.time() - t0

    # Test aşamasında dosyadan yükle
    svm_rbf_loaded = load_svm(rbf_path)
    _, preds_rbf = svm_rbf_loaded.predict(X_test)
    preds_rbf = preds_rbf.flatten().astype(np.int32)
    results_summary["SVM (RBF)"] = {
        "preds": preds_rbf,
        "acc": accuracy_score(y_test, preds_rbf) * 100,
        "info": f"C={svm_rbf_loaded.getC():.4f}, Gamma={svm_rbf_loaded.getGamma():.4f} | Süre: {t_rbf:.2f}s",
        "path": rbf_path
    }

    # --- 3. RTrees ---
    t0 = time.time()
    rtrees = create_rt()
    rtrees.setMaxDepth(15)
    rtrees.setMinSampleCount(2)
    rtrees.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01))
    rtrees.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    rt_path = os.path.join(MODEL_DIR, "rtrees.xml")
    rtrees.save(rt_path)
    t_rt = time.time() - t0

    # Test aşamasında dosyadan yükle
    rt_loaded = load_rt(rt_path)
    _, preds_rt = rt_loaded.predict(X_test)
    preds_rt = preds_rt.flatten().astype(np.int32)
    results_summary["RTrees"] = {
        "preds": preds_rt,
        "acc": accuracy_score(y_test, preds_rt) * 100,
        "info": f"MaxDepth=15, Trees=100 | Süre: {t_rt:.2f}s",
        "path": rt_path
    }

else:
    print("Not: Özel cv2 derlemesinde ml Python bağları yok; eşdeğer SVM/RTrees + 5-Fold GridSearchCV ve dosya kayıt/yükleme kullanılıyor.\n")
    y_train_1d = y_train.flatten()

    # --- 1. SVM (LINEAR) + Otomatik Parametre Seçimi (5-Fold CV) ---
    t0 = time.time()
    grid_lin = GridSearchCV(SVC(kernel="linear"), {"C": [0.01, 0.1, 1, 10, 100]}, cv=5, n_jobs=-1)
    grid_lin.fit(X_train, y_train_1d)
    lin_path = os.path.join(MODEL_DIR, "svm_linear.joblib")
    joblib.dump(grid_lin.best_estimator_, lin_path)
    t_lin = time.time() - t0

    svm_lin_loaded = joblib.load(lin_path)
    preds_lin = svm_lin_loaded.predict(X_test).astype(np.int32)
    results_summary["SVM (Linear)"] = {
        "preds": preds_lin,
        "acc": accuracy_score(y_test, preds_lin) * 100,
        "info": f"C={grid_lin.best_params_['C']} | Süre: {t_lin:.2f}s",
        "path": lin_path
    }

    # --- 2. SVM (RBF) + Otomatik Parametre Seçimi (5-Fold CV) ---
    t0 = time.time()
    grid_rbf = GridSearchCV(
        SVC(kernel="rbf"),
        {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1.0]},
        cv=5, n_jobs=-1
    )
    grid_rbf.fit(X_train, y_train_1d)
    rbf_path = os.path.join(MODEL_DIR, "svm_rbf.joblib")
    joblib.dump(grid_rbf.best_estimator_, rbf_path)
    t_rbf = time.time() - t0

    svm_rbf_loaded = joblib.load(rbf_path)
    preds_rbf = svm_rbf_loaded.predict(X_test).astype(np.int32)
    results_summary["SVM (RBF)"] = {
        "preds": preds_rbf,
        "acc": accuracy_score(y_test, preds_rbf) * 100,
        "info": f"C={grid_rbf.best_params_['C']}, Gamma={grid_rbf.best_params_['gamma']} | Süre: {t_rbf:.2f}s",
        "path": rbf_path
    }

    # --- 3. RTrees (Random Forest) ---
    t0 = time.time()
    rtrees = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rtrees.fit(X_train, y_train_1d)
    rt_path = os.path.join(MODEL_DIR, "rtrees.joblib")
    joblib.dump(rtrees, rt_path)
    t_rt = time.time() - t0

    rt_loaded = joblib.load(rt_path)
    preds_rt = rt_loaded.predict(X_test).astype(np.int32)
    results_summary["RTrees"] = {
        "preds": preds_rt,
        "acc": accuracy_score(y_test, preds_rt) * 100,
        "info": f"MaxDepth=15, Trees=100 | Süre: {t_rt:.2f}s",
        "path": rt_path
    }

# 2. Sonuç Tablosu ve Kaydedilen Dosyaların Doğrulanması
print(f"{'Model':<15} | {'Doğruluk (%)':<14} | {'Parametreler & Süre':<42} | {'Kayıt Dosyası'}")
print("-" * 105)
for name, res in results_summary.items():
    size_kb = os.path.getsize(res["path"]) / 1024
    print(f"{name:<15} | {res['acc']:<14.2f} | {res['info']:<42} | {os.path.basename(res['path'])} ({size_kb:.1f} KB)")

# 3. Görsel Çıktı: Doğruluk Karşılaştırması + 3 Modelin Karışıklık Matrisi
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

names = list(results_summary.keys())
accs = [results_summary[n]["acc"] for n in names]
colors = ["#4C72B0", "#55A868", "#C44E52"]

bars = axes[0].bar(names, accs, color=colors, width=0.55)
axes[0].set_title("Model Doğruluk Karşılaştırması")
axes[0].set_ylabel("Doğruluk (%)")
axes[0].set_ylim(0, 108)
axes[0].grid(axis="y", linestyle="--", alpha=0.5)
for bar in bars:
    h = bar.get_height()
    axes[0].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h),
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

for idx, name in enumerate(names):
    ax = axes[idx + 1]
    cm = confusion_matrix(y_test, results_summary[name]["preds"])
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{name} ({results_summary[name]['acc']:.1f}%)")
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


Not: Özel cv2 derlemesinde ml Python bağları yok; eşdeğer SVM/RTrees + 5-Fold GridSearchCV ve dosya kayıt/yükleme kullanılıyor.

Model           | Doğruluk (%)   | Parametreler & Süre                        | Kayıt Dosyası
---------------------------------------------------------------------------------------------------------
SVM (Linear)    | 91.89          | C=10 | Süre: 6.49s                         | svm_linear.joblib (3835.9 KB)
SVM (RBF)       | 91.22          | C=100, Gamma=0.01 | Süre: 9.64s            | svm_rbf.joblib (3885.6 KB)
RTrees          | 92.57          | MaxDepth=15, Trees=100 | Süre: 1.71s       | rtrees.joblib (843.8 KB)
