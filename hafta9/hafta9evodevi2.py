import os
from google.colab import files

# Seçenek A: Bilgisayarından kaggle.json yüklemek istersen aşağıdaki iki satırı aç
# uploaded = files.upload()
# os.makedirs("/root/.kaggle", exist_ok=True)
# os.replace("kaggle.json", "/root/.kaggle/kaggle.json")
# os.chmod("/root/.kaggle/kaggle.json", 0o600)

# Seçenek B: Doğrudan ortam değişkeni olarak tanımlamak istersen:
os.environ["KAGGLE_USERNAME"] = "KAGGLE_KULLANICI_ADIN"
os.environ["KAGGLE_KEY"] = "KAGGLE_API_KEYIN"

!pip install -q kaggle
!mkdir -p /content/traffic_signs_data
!kaggle datasets download -d tabishalam0/traffic-signs-dataset-germany-uk-usa -p /content/traffic_signs_data --unzip
!ls -la /content/traffic_signs_data | head -n 20





import os
import glob
import cv2
import numpy as np
from matplotlib import pyplot as plt

DATASET_ROOT = "/content/traffic_signs_data"


def build_red_color_masks(bgr_img: np.ndarray):
    """HSV, LAB ve YCrCb renk uzaylarında kırmızı bölge maskeleri üretir."""
    smooth = cv2.GaussianBlur(bgr_img, (5, 5), 0)

    # 1. HSV renk uzayı (OpenCV H: 0..180, S: 0..255, V: 0..255)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    hsv_m1 = cv2.inRange(hsv, np.array([0, 85, 55], dtype=np.uint8),
                              np.array([12, 255, 255], dtype=np.uint8))
    hsv_m2 = cv2.inRange(hsv, np.array([168, 85, 55], dtype=np.uint8),
                              np.array([180, 255, 255], dtype=np.uint8))
    hsv_red = cv2.bitwise_or(hsv_m1, hsv_m2)

    # 2. LAB renk uzayı ('A' kanalı > 140 kırmızı yönünü vurgular)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    _, a_chan, _ = cv2.split(lab)
    _, lab_red = cv2.threshold(a_chan, 140, 255, cv2.THRESH_BINARY)

    # 3. YCrCb renk uzayı ('Cr' kanalı > 142 kırmızı krominansını vurgular)
    ycrcb = cv2.cvtColor(smooth, cv2.COLOR_BGR2YCrCb)
    _, cr_chan, _ = cv2.split(ycrcb)
    _, ycrcb_red = cv2.threshold(cr_chan, 142, 255, cv2.THRESH_BINARY)

    # Çoklu renk uzayı birleşimi (HSV + (LAB VEYA YCrCb))
    chrom_red = cv2.bitwise_or(lab_red, ycrcb_red)
    combined_red = cv2.bitwise_and(hsv_red, chrom_red)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_red = cv2.morphologyEx(combined_red, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined_red = cv2.morphologyEx(combined_red, cv2.MORPH_OPEN, kernel, iterations=1)

    return combined_red, hsv_red, lab_red, ycrcb_red


def detect_red_circles_on_image(bgr_img: np.ndarray):
    """Hough Çember Dönüşümü ile kırmızı çemberleri tespit eder."""
    h, w = bgr_img.shape[:2]
    work_img = bgr_img.copy()

    # Küçük trafik işareti görsellerinde Hough kararlılığı için ölçekleme
    if max(h, w) < 180:
        scale = 220.0 / max(h, w)
        work_img = cv2.resize(work_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    red_mask, hsv_red, lab_red, ycrcb_red = build_red_color_masks(work_img)
    hough_input = cv2.GaussianBlur(red_mask, (7, 7), 1.5)

    min_dim = min(work_img.shape[:2])
    circles = cv2.HoughCircles(
        hough_input,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_dim // 4),
        param1=100,
        param2=20,
        minRadius=max(10, min_dim // 8),
        maxRadius=max(30, min_dim // 2),
    )

    vis = work_img.copy()
    valid_circles = []

    if circles is not None:
        yy, xx = np.ogrid[:work_img.shape[0], :work_img.shape[1]]
        for cx, cy, r in np.around(circles[0, :]).astype(int):
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            # Çember çevresindeki halka bölgesinde kırmızı maske yoğunluğu
            ring = (dist >= r * 0.72) & (dist <= r * 1.08)
            red_ratio = float(np.mean(red_mask[ring] > 0)) if np.any(ring) else 0.0

            if red_ratio >= 0.30:
                valid_circles.append((cx, cy, r, red_ratio))
                cv2.circle(vis, (cx, cy), r, (0, 255, 0), 2)
                cv2.circle(vis, (cx, cy), 2, (255, 255, 0), 3)
                cv2.putText(
                    vis, f"r={r} ({red_ratio:.2f})",
                    (max(5, cx - r), max(16, cy - r - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA
                )

    return vis, red_mask, valid_circles


def collect_images(root_dir: str, limit: int = 100):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.ppm", "*.bmp")
    files_list = []
    for ext in exts:
        files_list.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    return sorted(files_list)[:limit]


image_paths = collect_images(DATASET_ROOT, limit=120)
print(f"Bulunan görsel sayısı (ilk 120): {len(image_paths)}")

matched_samples = []
for p in image_paths:
    img = cv2.imread(p)
    if img is None:
        continue
    vis, mask, found = detect_red_circles_on_image(img)
    if found:
        matched_samples.append((os.path.basename(p), vis, mask, found))
    if len(matched_samples) >= 4:
        break

print(f"Kırmızı çember tespit edilen örnek sayısı: {len(matched_samples)}")

if matched_samples:
    fig, axes = plt.subplots(len(matched_samples), 2, figsize=(10, 3.5 * len(matched_samples)))
    if len(matched_samples) == 1:
        axes = [axes]

    for idx, (name, vis, mask, found) in enumerate(matched_samples):
        axes[idx][0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[idx][0].set_title(f"{name} - Tespit ({len(found)} çember)")
        axes[idx][0].axis("off")

        axes[idx][1].imshow(mask, cmap="gray")
        axes[idx][1].set_title("HSV + LAB/YCrCb Kırmızı Maske")
        axes[idx][1].axis("off")

    plt.tight_layout()
    plt.show()
else:
    print("İlk örneklerde çember bulunamadı; param2 veya minRadius/maxRadius eşiklerini ayarlayabilirsin.")
