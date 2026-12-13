import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Fikstur_A görüntüsünü yükle
img_path = "fikstur_A.png" if os.path.exists("fikstur_A.png") else "fikstur_A.jpg"
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError("fikstur_A.png / fikstur_A.jpg bulunamadı.")

# 2. Şablonu yükle (yoksa fikstur_A'daki ilk doğru yönlü (100, 100) cebinden 68x68 kırp)
if os.path.exists("sablon_parca.png"):
    tmpl = cv2.imread("sablon_parca.png")
else:
    cx0, cy0 = 100, 100
    w_s, h_s = 68, 68
    tmpl = img[cy0 - h_s // 2 : cy0 + h_s // 2, cx0 - w_s // 2 : cx0 + w_s // 2].copy()

h_t, w_t = tmpl.shape[:2]

# 3. OpenCV'deki 6 şablon eşleştirme yöntemi
methods = [
    ("TM_CCOEFF", cv2.TM_CCOEFF),
    ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED),
    ("TM_CCORR", cv2.TM_CCORR),
    ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED),
    ("TM_SQDIFF", cv2.TM_SQDIFF),
    ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED),
]

results_info = []

fig_maps, axes_maps = plt.subplots(1, 6, figsize=(24, 4.0))
fig_boxes, axes_boxes = plt.subplots(2, 3, figsize=(15, 9))

for idx, (name, method) in enumerate(methods):
    res = cv2.matchTemplate(img, tmpl, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    # SQDIFF türlerinde minimum skor en iyi eşleşmedir; diğerlerinde maksimum skor
    if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        best_loc, best_score = min_loc, min_val
    else:
        best_loc, best_score = max_loc, max_val

    top_left = best_loc
    bottom_right = (top_left[0] + w_t, top_left[1] + h_t)
    center_xy = (top_left[0] + w_t // 2, top_left[1] + h_t // 2)
    results_info.append((name, best_score, top_left, center_xy))

    # Skor haritasını görselleştirmek için 0-255 aralığına ölçekle
    score_vis = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    axes_maps[idx].imshow(score_vis, cmap="jet")
    axes_maps[idx].scatter(
        best_loc[0], best_loc[1],
        s=55, facecolors="none", edgecolors="white", linewidths=1.5
    )
    axes_maps[idx].set_title(f"{name}\nSkor: {best_score:.3f}", fontsize=9)
    axes_maps[idx].axis("off")

    # Tespit edilen konumu orijinal görüntü üzerinde işaretle
    vis = img.copy()
    cv2.rectangle(vis, top_left, bottom_right, (0, 255, 0), 2)
    cv2.circle(vis, center_xy, 4, (0, 0, 255), -1)
    axes_boxes.flat[idx].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axes_boxes.flat[idx].set_title(f"{name} | Merkez: {center_xy}")
    axes_boxes.flat[idx].axis("off")

fig_maps.tight_layout()
fig_maps.savefig("gorev1_6_skor_haritasi.png", dpi=200, bbox_inches="tight")
fig_boxes.tight_layout()
fig_boxes.savefig("gorev1_tespit_kutulari.png", dpi=200, bbox_inches="tight")
plt.show()

print("\n--- Yöntem Sonuç Özeti ---")
for name, sc, tl, cen in results_info:
    print(f"{name:<18} | Skor: {sc:12.4f} | Sol-Üst: {tl} | Merkez: {cen}")




--- Yöntem Sonuç Özeti ---
TM_CCOEFF          | Skor: 29652516.0000 | Sol-Üst: (176, 66) | Merkez: (210, 100)
TM_CCOEFF_NORMED   | Skor:       0.9986 | Sol-Üst: (66, 286) | Merkez: (100, 320)
TM_CCORR           | Skor: 256355648.0000 | Sol-Üst: (396, 176) | Merkez: (430, 210)
TM_CCORR_NORMED    | Skor:       0.9998 | Sol-Üst: (66, 286) | Merkez: (100, 320)
TM_SQDIFF          | Skor:   83981.0000 | Sol-Üst: (66, 286) | Merkez: (100, 320)
TM_SQDIFF_NORMED   | Skor:       0.0003 | Sol-Üst: (66, 286) | Merkez: (100, 320)
