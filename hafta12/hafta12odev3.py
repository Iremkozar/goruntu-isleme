import os
import glob
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt


def resolve_path(patterns):
    for p in patterns:
        if os.path.exists(p):
            return p
        matches = glob.glob(f"/content/**/{p}", recursive=True)
        if matches:
            return matches[0]
    return None


def my_ssd(img_gray: np.ndarray, tmpl_gray: np.ndarray) -> np.ndarray:
    """
    Bellek dostu SSD hesabı:
    sum((W - T)^2) = sum(W^2) - 2 * sum(W * T) + sum(T^2)
    """
    img_f = img_gray.astype(np.float32)
    tmpl_f = tmpl_gray.astype(np.float32)
    h_t, w_t = tmpl_f.shape

    win_sq_sum = cv2.boxFilter(
        img_f * img_f,
        ddepth=cv2.CV_64F,
        ksize=(w_t, h_t),
        normalize=False,
        borderType=cv2.BORDER_ISOLATED,
    )
    cross_sum = cv2.filter2D(
        img_f.astype(np.float64),
        ddepth=cv2.CV_64F,
        kernel=tmpl_f.astype(np.float64),
        borderType=cv2.BORDER_ISOLATED,
    )
    tmpl_sq_sum = float(np.sum(tmpl_f.astype(np.float64) ** 2))

    out_h = img_f.shape[0] - h_t + 1
    out_w = img_f.shape[1] - w_t + 1
    y0, x0 = h_t // 2, w_t // 2
    w2_valid = win_sq_sum[h_t - 1 : h_t - 1 + out_h, w_t - 1 : w_t - 1 + out_w]
    c_valid = cross_sum[y0 : y0 + out_h, x0 : x0 + out_w]

    ssd_map = np.maximum(w2_valid - 2.0 * c_valid + tmpl_sq_sum, 0.0)
    return ssd_map.astype(np.float32)


def my_ncc(img_gray: np.ndarray, tmpl_gray: np.ndarray) -> np.ndarray:
    """
    Bellek dostu sıfır-ortalamalı normalize korelasyon (ZNCC / TM_CCOEFF_NORMED eşdeğeri).
    """
    img_f = img_gray.astype(np.float64)
    tmpl_f = tmpl_gray.astype(np.float64)
    h_t, w_t = tmpl_f.shape
    n_pix = float(h_t * w_t)

    t_centered = tmpl_f - np.mean(tmpl_f)
    t_norm = np.linalg.norm(t_centered) + 1e-12

    out_h = img_f.shape[0] - h_t + 1
    out_w = img_f.shape[1] - w_t + 1
    y0, x0 = h_t // 2, w_t // 2

    win_sum = cv2.boxFilter(
        img_f, ddepth=cv2.CV_64F, ksize=(w_t, h_t), normalize=False, borderType=cv2.BORDER_ISOLATED
    )
    win_sq_sum = cv2.boxFilter(
        img_f * img_f, ddepth=cv2.CV_64F, ksize=(w_t, h_t), normalize=False, borderType=cv2.BORDER_ISOLATED
    )
    cross_tc = cv2.filter2D(
        img_f, ddepth=cv2.CV_64F, kernel=t_centered, borderType=cv2.BORDER_ISOLATED
    )

    s1 = win_sum[h_t - 1 : h_t - 1 + out_h, w_t - 1 : w_t - 1 + out_w]
    s2 = win_sq_sum[h_t - 1 : h_t - 1 + out_h, w_t - 1 : w_t - 1 + out_w]
    num = cross_tc[y0 : y0 + out_h, x0 : x0 + out_w]

    var_sum = np.maximum(s2 - (s1 * s1) / n_pix, 0.0)
    w_norm = np.sqrt(var_sum) + 1e-12

    ncc_map = num / (w_norm * t_norm)
    return np.clip(ncc_map, -1.0, 1.0).astype(np.float32)


def benchmark_fn(fn, runs: int = 20):
    _ = fn()  # warm-up
    t0 = time.perf_counter()
    out = None
    for _ in range(runs):
        out = fn()
    avg_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    return out, avg_ms


# 1. Görüntü ve şablonu yükle
path_b = resolve_path(["fikstur_B.png", "fikstur_B.jpg"])
if path_b is None:
    raise FileNotFoundError("fikstur_B.png veya fikstur_B.jpg bulunamadı.")

bgr_b = cv2.imread(path_b)
gray_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2GRAY)

path_tmpl = resolve_path(["sablon_parca.png"])
if path_tmpl is not None:
    tmpl_g = cv2.imread(path_tmpl, cv2.IMREAD_GRAYSCALE)
else:
    path_a = resolve_path(["fikstur_A.png", "fikstur_A.jpg"])
    if path_a is None:
        raise FileNotFoundError("sablon_parca.png bulunamadı ve yedek için fikstur_A da yok.")
    gray_a = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
    cx0, cy0, w_s, h_s = 100, 100, 68, 68
    tmpl_g = gray_a[cy0 - h_s // 2 : cy0 + h_s // 2, cx0 - w_s // 2 : cx0 + w_s // 2].copy()

h_t, w_t = tmpl_g.shape[:2]
gray_b_32f = gray_b.astype(np.float32)
tmpl_g_32f = tmpl_g.astype(np.float32)

# 2. Süre ve piksel farkı kıyaslaması
ssd_mine, t_my_ssd = benchmark_fn(lambda: my_ssd(gray_b, tmpl_g), runs=20)
ssd_cv, t_cv_ssd = benchmark_fn(lambda: cv2.matchTemplate(gray_b_32f, tmpl_g_32f, cv2.TM_SQDIFF), runs=20)

ncc_mine, t_my_ncc = benchmark_fn(lambda: my_ncc(gray_b, tmpl_g), runs=20)
ncc_cv, t_cv_ncc = benchmark_fn(lambda: cv2.matchTemplate(gray_b_32f, tmpl_g_32f, cv2.TM_CCOEFF_NORMED), runs=20)

ssd_diff = np.abs(ssd_mine - ssd_cv)
ncc_diff = np.abs(ncc_mine - ncc_cv)

print("=== SÜRE VE PİKSEL FARKI KIYASLAMASI (fikstur_B) ===")
print(
    f"SSD  -> my_ssd: {t_my_ssd:7.3f} ms | cv.TM_SQDIFF: {t_cv_ssd:6.4f} ms | "
    f"MaxFark: {np.max(ssd_diff):.4f} | MAE: {np.mean(ssd_diff):.4f}"
)
print(
    f"NCC  -> my_ncc: {t_my_ncc:7.3f} ms | cv.TM_CCOEFF_NORMED: {t_cv_ncc:6.4f} ms | "
    f"MaxFark: {np.max(ncc_diff):.6f} | MAE: {np.mean(ncc_diff):.6f}"
)

# 3. fikstur_B üzerinde en iyi konumları bulma
_, min_val_ssd, min_loc_ssd, _ = cv2.minMaxLoc(ssd_mine)
_, max_val_ncc, _, max_loc_ncc = cv2.minMaxLoc(ncc_mine)

print(
    f"\nfikstur_B En İyi Eşleşme (my_ssd) -> Sol-Üst: {min_loc_ssd}, "
    f"Merkez: ({min_loc_ssd[0] + w_t // 2}, {min_loc_ssd[1] + h_t // 2}), MinSSD: {min_val_ssd:.1f}"
)
print(
    f"fikstur_B En İyi Eşleşme (my_ncc) -> Sol-Üst: {max_loc_ncc}, "
    f"Merkez: ({max_loc_ncc[0] + w_t // 2}, {max_loc_ncc[1] + h_t // 2}), MaxNCC: {max_val_ncc:.4f}"
)

# 4. Görselleştirme
vis_ssd = bgr_b.copy()
cv2.rectangle(vis_ssd, min_loc_ssd, (min_loc_ssd[0] + w_t, min_loc_ssd[1] + h_t), (0, 0, 255), 2)

vis_ncc = bgr_b.copy()
cv2.rectangle(vis_ncc, max_loc_ncc, (max_loc_ncc[0] + w_t, max_loc_ncc[1] + h_t), (0, 255, 0), 2)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

axes[0, 0].imshow(cv2.cvtColor(vis_ssd, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title(f"my_ssd En İyi Konum: {min_loc_ssd}")
axes[0, 0].axis("off")

axes[0, 1].imshow(cv2.cvtColor(vis_ncc, cv2.COLOR_BGR2RGB))
axes[0, 1].set_title(f"my_ncc En İyi Konum: {max_loc_ncc} (Skor={max_val_ncc:.3f})")
axes[0, 1].axis("off")

axes[1, 0].imshow(cv2.normalize(ssd_mine, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cmap="jet")
axes[1, 0].set_title(f"my_ssd Haritası ({t_my_ssd:.1f} ms)")
axes[1, 0].axis("off")

axes[1, 1].imshow(cv2.normalize(ncc_mine, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cmap="jet")
axes[1, 1].set_title(f"my_ncc Haritası ({t_my_ncc:.1f} ms)")
axes[1, 1].axis("off")

plt.tight_layout()
plt.savefig("gorev3_my_ssd_vs_my_ncc.png", dpi=180, bbox_inches="tight")
plt.show()


=== SÜRE VE PİKSEL FARKI KIYASLAMASI (fikstur_B) ===
SSD  -> my_ssd:  22.652 ms | cv.TM_SQDIFF: 11.8148 ms | MaxFark: 34452412.0000 | MAE: 5686225.0000
NCC  -> my_ncc:  55.212 ms | cv.TM_CCOEFF_NORMED: 23.4861 ms | MaxFark: 0.796287 | MAE: 0.033359

fikstur_B En İyi Eşleşme (my_ssd) -> Sol-Üst: (682, 8), Merkez: (716, 42), MinSSD: 58004152.0
fikstur_B En İyi Eşleşme (my_ncc) -> Sol-Üst: (286, 63), Merkez: (320, 97), MaxNCC: 1.0000
