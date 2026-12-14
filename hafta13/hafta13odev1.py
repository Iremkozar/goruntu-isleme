import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Görseli Colab'a yükle (dosya dizinde yoksa yükleme penceresi açılır)
img_name = "images-4.jpeg"
if not os.path.exists(img_name):
    from google.colab import files
    print(f"'{img_name}' bulunamadı, lütfen dosyayı seçin:")
    uploaded = files.upload()
    if uploaded:
        img_name = next(iter(uploaded.keys()))

img_bgr = cv2.imread(img_name)
if img_bgr is None:
    raise FileNotFoundError(f"Görüntü okunamadı: {img_name}")

h_img, w_img = img_bgr.shape[:2]
print(f"Yüklenen görüntü: {img_name} | Boyut (W x H): {w_img} x {h_img}")


def roi_histogram_to_feature_vector(
    img: np.ndarray,
    roi_xywh: tuple[int, int, int, int],
    bins: int = 16,
    color_space: str = "HSV",
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    ROI bölgesinden kanal bazlı renk histogramı çıkarır ve 1D öznitelik vektörü döndürür.
    """
    x, y, w, h = roi_xywh
    x0 = max(0, min(x, w_img - 1))
    y0 = max(0, min(y, h_img - 1))
    x1 = max(x0 + 1, min(x + w, w_img))
    y1 = max(y0 + 1, min(y + h, h_img))

    roi = img[y0:y1, x0:x1]

    cs = color_space.upper()
    if cs == "HSV":
        converted = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ch_labels = ["H", "S", "V"]
        ranges = [[0, 180], [0, 256], [0, 256]]
    elif cs == "RGB":
        converted = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        ch_labels = ["R", "G", "B"]
        ranges = [[0, 256], [0, 256], [0, 256]]
    else:
        converted = roi
        ch_labels = ["B", "G", "R"]
        ranges = [[0, 256], [0, 256], [0, 256]]

    hist_dict = {}
    vec_parts = []

    for ch_idx, label in enumerate(ch_labels):
        h_ch = cv2.calcHist(
            images=[converted],
            channels=[ch_idx],
            mask=None,
            histSize=[bins],
            ranges=ranges[ch_idx],
        ).flatten().astype(np.float32)

        if normalize:
            s = float(np.sum(h_ch))
            if s > 0:
                h_ch = h_ch / s

        hist_dict[label] = h_ch
        vec_parts.append(h_ch)

    # Kanalları uç uca ekleyerek tek boyutlu öznitelik vektörü oluştur
    feature_vector = np.concatenate(vec_parts).astype(np.float32)
    return feature_vector, roi, hist_dict


# 2. Örnek ROI seçimi (sağ-orta bölümdeki kırmızı biber / yeşil-mor sebze bölgesi)
roi_box = (
    int(w_img * 0.56),
    int(h_img * 0.36),
    int(w_img * 0.18),
    int(h_img * 0.42),
)
bins_per_ch = 16

feat_vec, roi_crop, ch_hists = roi_histogram_to_feature_vector(
    img=img_bgr,
    roi_xywh=roi_box,
    bins=bins_per_ch,
    color_space="HSV",
    normalize=True,
)

print(f"Seçilen ROI (x, y, w, h): {roi_box}")
print(f"Öznitelik vektörü boyutu : {feat_vec.shape} (toplam {feat_vec.size} eleman)")
print(f"Kanal başına L1 toplamı  : {[round(float(np.sum(v)), 4) for v in ch_hists.values()]}")
print(f"İlk 16 değer (H kanalı)  :\n{np.round(feat_vec[:16], 4)}")

# 3. Görselleştirme
vis = img_bgr.copy()
rx, ry, rw, rh = roi_box
cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
cv2.putText(
    vis, "ROI", (rx, max(16, ry - 6)),
    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA
)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
axes[0].set_title("Görsel ve Seçilen ROI")
axes[0].axis("off")

axes[1].imshow(cv2.cvtColor(roi_crop, cv2.COLOR_BGR2RGB))
axes[1].set_title(f"Kırpılan ROI ({roi_crop.shape[1]}x{roi_crop.shape[0]})")
axes[1].axis("off")

axes[2].bar(np.arange(feat_vec.size), feat_vec, width=0.8, color="seagreen")
axes[2].axvline(bins_per_ch - 0.5, color="crimson", linestyle="--", linewidth=1, label="H / S")
axes[2].axvline(2 * bins_per_ch - 0.5, color="darkorange", linestyle="--", linewidth=1, label="S / V")
axes[2].set_title(f"1D Renk Histogramı Vektörü ({feat_vec.size} Eleman)")
axes[2].set_xlabel("Vektör İndeksi (H: 0-15, S: 16-31, V: 32-47)")
axes[2].set_ylabel("Normalize Yoğunluk")
axes[2].legend(fontsize=8)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("gorev1_roi_histogram_vektor.png", dpi=180, bbox_inches="tight")
plt.show()
