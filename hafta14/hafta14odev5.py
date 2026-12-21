import os
import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# -------------------------------------------------------------------------
# 1. Veriyi ve Test Görsel Yollarını Yükle
# -------------------------------------------------------------------------
OUTPUT_DIR = "/content/dataset"
MODEL_DIR = "/content/saved_models"
IMG_SIZE = (128, 128)

data = np.load("/content/features_caltech101.npz")
X_train = np.ascontiguousarray(data["X_train"], dtype=np.float32)  # CV_32F
y_train = np.ascontiguousarray(data["y_train"], dtype=np.int32)    # CV_32S
X_test = np.ascontiguousarray(data["X_test"], dtype=np.float32)    # CV_32F
y_test_2d = np.ascontiguousarray(data["y_test"], dtype=np.int32)
y_test = y_test_2d.flatten()
y_train_1d = y_train.flatten()
CLASSES = list(data["classes"])

# build_dataset_matrices("test") ile birebir aynı sırayla test dosya yollarını topla
test_paths = []
for cls_name in CLASSES:
    cls_dir = os.path.join(OUTPUT_DIR, "test", cls_name)
    for fname in sorted(os.listdir(cls_dir)):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            test_paths.append(os.path.join(cls_dir, fname))

assert len(test_paths) == len(X_test), "Test dosya sayısı ile X_test satır sayısı uyuşmuyor!"

# OpenCV ml Python bağlayıcı kontrolü
has_cv_ml = hasattr(cv2, "ml")
has_cv_knn = has_cv_ml and (hasattr(cv2.ml, "KNearest_create") or hasattr(cv2.ml, "KNearest"))
has_cv_svm = has_cv_ml and (hasattr(cv2.ml, "SVM_create") or hasattr(cv2.ml, "SVM"))
has_cv_rt = has_cv_ml and (hasattr(cv2.ml, "RTrees_create") or hasattr(cv2.ml, "RTrees"))
use_cv_svm_rt = has_cv_svm and has_cv_rt

# -------------------------------------------------------------------------
# Yardımcı Fonksiyonlar: Kosinüs Benzerliği & Kendi KNN
# -------------------------------------------------------------------------
def cosine_similarity(v1, v2, eps=1e-8):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + eps)

def custom_knn_predict(X_tr, y_tr, X_te, k=3):
    y_tr_flat = y_tr.flatten()
    preds = []
    for i in range(len(X_te)):
        test_vec = X_te[i]
        sims = np.array([cosine_similarity(tr_vec, test_vec) for tr_vec in X_tr])
        nearest_idx = np.argsort(sims)[::-1][:k]
        nearest_labels = y_tr_flat[nearest_idx]
        values, counts = np.unique(nearest_labels, return_counts=True)
        max_count = np.max(counts)
        tied = values[counts == max_count]
        if len(tied) == 1:
            preds.append(tied[0])
        else:
            for lbl in nearest_labels:
                if lbl in tied:
                    preds.append(lbl)
                    break
    return np.array(preds, dtype=np.int32)

# -------------------------------------------------------------------------
# 2. Tüm Modellerin Test Kümesi Değerlendirmesi ve Karışıklık Matrisleri
# -------------------------------------------------------------------------
all_results = []

def record_result(name, preds):
    acc = accuracy_score(y_test, preds) * 100
    correct = int(np.sum(preds == y_test))
    total = len(y_test)
    all_results.append({
        "name": name,
        "preds": preds.astype(np.int32),
        "acc": acc,
        "correct": correct,
        "errors": total - correct,
        "cm": confusion_matrix(y_test, preds)
    })

# 2a. Kendi KNN (Kosinüs Benzerliği) k = 1, 3, 5
for k in [1, 3, 5]:
    record_result(f"Kendi KNN (k={k})", custom_knn_predict(X_train, y_train, X_test, k=k))

# 2b. Referans KNearest (OpenCV veya eşdeğer Öklid KNN) k = 1, 3, 5
if has_cv_knn:
    create_knn = cv2.ml.KNearest_create if hasattr(cv2.ml, "KNearest_create") else cv2.ml.KNearest.create
    knn_cv = create_knn()
    knn_cv.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
    for k in [1, 3, 5]:
        _, res_cv, _, _ = knn_cv.findNearest(X_test, k)
        record_result(f"cv::ml::KNearest (k={k})", res_cv.flatten().astype(np.int32))
else:
    for k in [1, 3, 5]:
        clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        clf.fit(X_train, y_train_1d)
        record_result(f"KNearest (k={k})", clf.predict(X_test).astype(np.int32))

# 2c. Kaydedilmiş SVM (Linear), SVM (RBF) ve RTrees Modellerini Yükle ve Test Et
def load_and_predict_saved(model_key, display_name):
    xml_path = os.path.join(MODEL_DIR, f"{model_key}.xml")
    joblib_path = os.path.join(MODEL_DIR, f"{model_key}.joblib")

    if use_cv_svm_rt and os.path.exists(xml_path):
        if "svm" in model_key:
            load_fn = cv2.ml.SVM_load if hasattr(cv2.ml, "SVM_load") else cv2.ml.SVM.load
        else:
            load_fn = cv2.ml.RTrees_load if hasattr(cv2.ml, "RTrees_load") else cv2.ml.RTrees.load
        mdl = load_fn(xml_path)
        _, preds = mdl.predict(X_test)
        return preds.flatten().astype(np.int32)
    elif os.path.exists(joblib_path):
        mdl = joblib.load(joblib_path)
        return mdl.predict(X_test).astype(np.int32)
    else:
        # Dosya bulunamazsa yeniden eğit
        print(f"Uyarı: {display_name} kayıt dosyası bulunamadı, yeniden eğitiliyor...")
        preds, _ = fit_and_predict_model(display_name, X_train, y_train, X_test)
        return preds

# Ablation ve eksik model yedeklemesi için ortak eğitim-tahmin fonksiyonu
def fit_and_predict_model(model_name, X_tr, y_tr, X_te):
    X_tr_c = np.ascontiguousarray(X_tr, dtype=np.float32)
    X_te_c = np.ascontiguousarray(X_te, dtype=np.float32)
    y_tr_c = np.ascontiguousarray(y_tr, dtype=np.int32)
    y_tr_flat = y_tr_c.flatten()

    if model_name == "SVM (Linear)":
        if use_cv_svm_rt:
            create_svm = cv2.ml.SVM_create if hasattr(cv2.ml, "SVM_create") else cv2.ml.SVM.create
            td = cv2.ml.TrainData_create(X_tr_c, cv2.ml.ROW_SAMPLE, y_tr_c)
            m = create_svm()
            m.setType(cv2.ml.SVM_C_SVC)
            m.setKernel(cv2.ml.SVM_LINEAR)
            m.trainAuto(td, kFold=5)
            _, p = m.predict(X_te_c)
            return p.flatten().astype(np.int32), f"C={m.getC():.4f}"
        else:
            g = GridSearchCV(SVC(kernel="linear"), {"C": [0.01, 0.1, 1, 10, 100]}, cv=5, n_jobs=-1)
            g.fit(X_tr_c, y_tr_flat)
            return g.predict(X_te_c).astype(np.int32), f"C={g.best_params_['C']}"

    elif model_name == "SVM (RBF)":
        if use_cv_svm_rt:
            create_svm = cv2.ml.SVM_create if hasattr(cv2.ml, "SVM_create") else cv2.ml.SVM.create
            td = cv2.ml.TrainData_create(X_tr_c, cv2.ml.ROW_SAMPLE, y_tr_c)
            m = create_svm()
            m.setType(cv2.ml.SVM_C_SVC)
            m.setKernel(cv2.ml.SVM_RBF)
            m.trainAuto(td, kFold=5)
            _, p = m.predict(X_te_c)
            return p.flatten().astype(np.int32), f"C={m.getC():.4f}, G={m.getGamma():.4f}"
        else:
            g = GridSearchCV(
                SVC(kernel="rbf"),
                {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1.0]},
                cv=5, n_jobs=-1
            )
            g.fit(X_tr_c, y_tr_flat)
            return g.predict(X_te_c).astype(np.int32), f"C={g.best_params_['C']}, G={g.best_params_['gamma']}"

    elif model_name == "RTrees":
        if use_cv_svm_rt:
            create_rt = cv2.ml.RTrees_create if hasattr(cv2.ml, "RTrees_create") else cv2.ml.RTrees.create
            m = create_rt()
            m.setMaxDepth(15)
            m.setMinSampleCount(2)
            m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01))
            m.train(X_tr_c, cv2.ml.ROW_SAMPLE, y_tr_c)
            _, p = m.predict(X_te_c)
            return p.flatten().astype(np.int32), "MaxDepth=15, Trees=100"
        else:
            m = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
            m.fit(X_tr_c, y_tr_flat)
            return m.predict(X_te_c).astype(np.int32), "MaxDepth=15, Trees=100"

    elif model_name.startswith("Kendi KNN"):
        k_val = int(model_name.split("k=")[1].rstrip(")"))
        return custom_knn_predict(X_tr_c, y_tr_c, X_te_c, k=k_val), f"k={k_val} (Kosinüs)"

    else:
        k_val = int(model_name.split("k=")[1].rstrip(")"))
        if has_cv_knn:
            create_knn = cv2.ml.KNearest_create if hasattr(cv2.ml, "KNearest_create") else cv2.ml.KNearest.create
            m = create_knn()
            m.train(X_tr_c, cv2.ml.ROW_SAMPLE, y_tr_c)
            _, res_cv, _, _ = m.findNearest(X_te_c, k_val)
            return res_cv.flatten().astype(np.int32), f"k={k_val} (Öklid)"
        else:
            m = KNeighborsClassifier(n_neighbors=k_val, metric="euclidean")
            m.fit(X_tr_c, y_tr_flat)
            return m.predict(X_te_c).astype(np.int32), f"k={k_val} (Öklid)"

for m_key, m_name in [("svm_linear", "SVM (Linear)"), ("svm_rbf", "SVM (RBF)"), ("rtrees", "RTrees")]:
    record_result(m_name, load_and_predict_saved(m_key, m_name))

# Doğruluk tablosunu yazdır (eşitlikte SVM/RTrees öncelikli deterministik sıralama)
def tie_priority(name):
    order = {"SVM (RBF)": 5, "SVM (Linear)": 4, "RTrees": 3}
    if name in order:
        return order[name]
    return 2 if "KNearest" in name else 1

sorted_results = sorted(all_results, key=lambda r: (r["acc"], tie_priority(r["name"])), reverse=True)

summary_df = pd.DataFrame([
    {
        "Model": r["name"],
        "Doğruluk (%)": round(r["acc"], 2),
        "Doğru": r["correct"],
        "Hata": r["errors"],
        "Toplam": r["correct"] + r["errors"]
    }
    for r in sorted_results
])
print("=== 1) TEST KÜMESİ MODEL KARŞILAŞTIRMASI ===")
print(summary_df.to_string(index=False))

# Tüm 9 model için 3x3 Karışıklık Matrisi (Confusion Matrix) grafiği
fig, axes = plt.subplots(3, 3, figsize=(16, 13))
fig.suptitle("Tüm Modeller için Test Kümesi Karışıklık Matrisleri (Confusion Matrix)", fontsize=15, y=0.99)

for ax, res in zip(axes.flatten(), all_results):
    cm = res["cm"]
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{res['name']} - Doğruluk: {res['acc']:.2f}%", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("Tahmin", fontsize=8)
    ax.set_ylabel("Gerçek", fontsize=8)
    thresh = cm.max() / 2.0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(
                c, r, str(cm[r, c]), ha="center", va="center",
                color="white" if cm[r, c] > thresh else "black", fontsize=9
            )

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# -------------------------------------------------------------------------
# 3. En İyi Modelin Öznitelik Alt Kümeleriyle Yeniden Eğitilmesi (Ablation)
# -------------------------------------------------------------------------
best_result = sorted_results[0]
best_model_name = best_result["name"]
best_preds = best_result["preds"]

tied_top = [r["name"] for r in sorted_results if np.isclose(r["acc"], best_result["acc"])]
print(f"\n=== 2) EN İYİ MODEL ÖZNİTELİK KARŞILAŞTIRMASI: {best_model_name} ({best_result['acc']:.2f}%) ===")
if len(tied_top) > 1:
    print(f"(Not: En yüksek doğrulukta eşitlik var: {', '.join(tied_top)} -> {best_model_name} seçildi.)")

feature_subsets = [
    ("Yalnız Renk", slice(0, 96)),
    ("Yalnız LBP", slice(96, 352)),
    ("Yalnız HoG", slice(352, 2116)),
    ("Hepsi Birlikte", slice(0, 2116)),
]

ablation_rows = []
for sub_name, slc in feature_subsets:
    preds_sub, param_info = fit_and_predict_model(
        best_model_name, X_train[:, slc], y_train, X_test[:, slc]
    )
    acc_sub = accuracy_score(y_test, preds_sub) * 100
    err_sub = int(np.sum(preds_sub != y_test))
    dim_cnt = slc.stop - slc.start
    ablation_rows.append({
        "Öznitelik Seti": sub_name,
        "Boyut": dim_cnt,
        "Doğruluk (%)": round(acc_sub, 2),
        "Doğru / Toplam": f"{len(y_test) - err_sub} / {len(y_test)}",
        "Hata Sayısı": err_sub,
        "Parametreler": param_info
    })

ablation_df = pd.DataFrame(ablation_rows)
print(ablation_df.to_string(index=False))

# Ablation Çubuk Grafiği
plt.figure(figsize=(8, 4.5))
sub_labels = [row["Öznitelik Seti"] for row in ablation_rows]
sub_accs = [row["Doğruluk (%)"] for row in ablation_rows]
bars = plt.bar(sub_labels, sub_accs, color=["#DD8452", "#8172B3", "#55A868", "#4C72B0"], width=0.55)
plt.title(f"{best_model_name} - Öznitelik Katkı Analizi (Ablation)")
plt.ylabel("Test Doğruluğu (%)")
plt.ylim(0, 108)
plt.grid(axis="y", linestyle="--", alpha=0.5)
for bar in bars:
    h = bar.get_height()
    plt.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width()/2, h),
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------
# 4. Yanlış Sınıflandırılan En Az 5 Resmi Göster ve Olası Hata Nedenini Analiz Et
# -------------------------------------------------------------------------
shown_indices = set()
mis_items = []
for idx in np.where(best_preds != y_test)[0]:
    mis_items.append((int(idx), best_model_name, int(y_test[idx]), int(best_preds[idx])))
    shown_indices.add(int(idx))

# En iyi modelde 5'ten az hata varsa, sıradaki en iyi modellerden tamamla
if len(mis_items) < 5:
    print(f"\nNot: {best_model_name} yalnız {len(mis_items)} hata yaptı; en az 5 görsel göstermek için diğer modellerden örnekler eklendi.")
    for r in sorted_results[1:]:
        for idx in np.where(r["preds"] != y_test)[0]:
            if int(idx) not in shown_indices:
                mis_items.append((int(idx), r["name"], int(y_test[idx]), int(r["preds"][idx])))
                shown_indices.add(int(idx))
            if len(mis_items) >= 6:
                break
        if len(mis_items) >= 6:
            break

# Sınıf merkezleri (yalnız eğitim kümesinden) -> hangi öznitelik bloğu yanlış sınıfa çekti?
blocks = {
    "Renk": slice(0, 96),
    "LBP": slice(96, 352),
    "HoG": slice(352, 2116),
}
centroids = {}
for cid in range(len(CLASSES)):
    cls_vecs = X_train[y_train_1d == cid]
    centroids[cid] = {b: np.mean(cls_vecs[:, slc], axis=0) for b, slc in blocks.items()}

def diagnose_error(img_path, feat_vec, true_id, pred_id):
    orig = cv2.imread(img_path)
    h, w = orig.shape[:2]
    aspect = max(w / h, h / w)
    resized = cv2.resize(orig, IMG_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    mean_sat = float(np.mean(hsv[:, :, 1]))
    edge_density = float(np.mean(cv2.Canny(gray, 100, 200) > 0))

    reasons = []
    if aspect > 1.75:
        reasons.append(f"en-boy oranı yüksek ({w}x{h} -> 128x128 kareye sığdırılırken şekil bozulmuş olabilir)")
    if mean_val < 70:
        reasons.append("düşük aydınlatma/karanlık sahne")
    elif mean_val > 195:
        reasons.append("aşırı parlak veya boş beyaz ağırlıklı arka plan")
    if std_val < 40:
        reasons.append("düşük kontrast nedeniyle kenar/HoG zayıflaması")
    if mean_sat < 45:
        reasons.append("düşük renk doygunluğu (gri/metalik tonlarda renk histogramının ayırt ediciliği düşüyor)")
    if edge_density > 0.18:
        reasons.append("yoğun/karmaşık dokulu arka plan (LBP ve HoG gürültüsü)")

    # Yanlış sınıfa en çok çeken öznitelik bloğu
    pulls = {}
    for b, slc in blocks.items():
        v = feat_vec[slc]
        sim_true = cosine_similarity(v, centroids[true_id][b])
        sim_pred = cosine_similarity(v, centroids[pred_id][b])
        pulls[b] = sim_pred - sim_true
    top_block = max(pulls, key=pulls.get)
    if pulls[top_block] > 0:
        reasons.append(f"{top_block} özniteliği tahmin edilen '{CLASSES[pred_id]}' merkezine daha yakın")
    else:
        reasons.append("sınıf sınırına yakın karma öznitelik (duruş/bakış açısı farkı olabilir)")

    return "; ".join(reasons)

mis_to_show = mis_items[:min(len(mis_items), 8)]
print(f"\n=== 3) YANLIŞ SINIFLANDIRILAN GÖRSELLER ({len(mis_to_show)} ÖRNEK) ===")

if len(mis_to_show) == 0:
    print("Hiçbir model test kümesinde hata yapmadı.")
else:
    n_cols = min(4, len(mis_to_show))
    n_rows = int(np.ceil(len(mis_to_show) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.4 * n_rows))
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("Yanlış Sınıflandırılan Test Görselleri", fontsize=14, y=0.99)

    for ax_idx, (t_idx, m_name, true_id, pred_id) in enumerate(mis_to_show):
        fpath = test_paths[t_idx]
        img_rgb = cv2.cvtColor(cv2.imread(fpath), cv2.COLOR_BGR2RGB)
        reason_text = diagnose_error(fpath, X_test[t_idx], true_id, pred_id)

        axes_flat[ax_idx].imshow(img_rgb)
        axes_flat[ax_idx].axis("off")
        axes_flat[ax_idx].set_title(
            f"{os.path.basename(fpath)} ({m_name})\n"
            f"Gerçek: {CLASSES[true_id]} | Tahmin: {CLASSES[pred_id]}",
            fontsize=9, color="#B22222", fontweight="bold"
        )
        print(f"{ax_idx + 1}. {os.path.basename(fpath)} [{m_name}] | Gerçek: {CLASSES[true_id]} -> Tahmin: {CLASSES[pred_id]}")
        print(f"   Olası neden: {reason_text}")

    for ax_idx in range(len(mis_to_show), len(axes_flat)):
        axes_flat[ax_idx].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()



=== 1) TEST KÜMESİ MODEL KARŞILAŞTIRMASI ===
          Model  Doğruluk (%)  Doğru  Hata  Toplam
         RTrees         92.57    137    11     148
   SVM (Linear)         91.89    136    12     148
      SVM (RBF)         91.22    135    13     148
 KNearest (k=5)         68.92    102    46     148
 KNearest (k=1)         68.24    101    47     148
Kendi KNN (k=1)         68.24    101    47     148
Kendi KNN (k=3)         67.57    100    48     148
Kendi KNN (k=5)         67.57    100    48     148
 KNearest (k=3)         66.89     99    49     148
