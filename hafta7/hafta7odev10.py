import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Görseli Yükleme ve 2'nin Katına Ayarlama
image_files = [f for f in os.listdir('.') if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if len(image_files) > 0:
    img = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    next_h = 2 ** int(np.ceil(np.log2(h)))
    next_w = 2 ** int(np.ceil(np.log2(w)))
    image = cv2.resize(img, (next_w, next_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
else:
    image = np.zeros((256, 256), dtype=np.float32)
    image[64:192, 64:192] = 200

# 2. 2D FFT ve Merkezleme
f_transform = np.fft.fft2(image)
f_shift = np.fft.fftshift(f_transform)
rows, cols = image.shape
crow, ccol = rows // 2, cols // 2

# Filtre Maskelerini Oluşturma Yardımcı Fonksiyonları
def create_low_pass_mask(shape, radius):
    mask = np.zeros(shape, dtype=np.float32)
    y, x = np.ogrid[:shape[0], :shape[1]]
    mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
    mask[mask_area] = 1.0
    return mask

def create_high_pass_mask(shape, radius):
    return 1.0 - create_low_pass_mask(shape, radius)

def create_band_pass_mask(shape, r_inner, r_outer):
    mask = np.zeros(shape, dtype=np.float32)
    y, x = np.ogrid[:shape[0], :shape[1]]
    dist_from_center = (x - ccol)**2 + (y - crow)**2
    mask_area = (dist_from_center >= r_inner**2) & (dist_from_center <= r_outer**2)
    mask[mask_area] = 1.0
    return mask

def create_band_reject_mask(shape, r_inner, r_outer):
    return 1.0 - create_band_pass_mask(shape, r_inner, r_outer)

# Maskeleri tanımlama (Örn: Düşük geçiren için yarıçap=30, Bant için iç=20, dış=60)
lp_mask = create_low_pass_mask((rows, cols), radius=30)
hp_mask = create_high_pass_mask((rows, cols), radius=30)
bp_mask = create_band_pass_mask((rows, cols), r_inner=20, r_outer=60)
br_mask = create_band_reject_mask((rows, cols), r_inner=20, r_outer=60)

# Filtreleri Uygulama ve IDFT (Ters Fourier) Alma
def apply_filter(f_shift, mask):
    filtered_shift = f_shift * mask
    f_ishift = np.fft.ifftshift(filtered_shift)
    img_back = np.fft.ifft2(f_ishift)
    return np.clip(np.abs(img_back), 0, 255)

img_lp = apply_filter(f_shift, lp_mask)
img_hp = apply_filter(f_shift, hp_mask)
img_bp = apply_filter(f_shift, bp_mask)
img_br = apply_filter(f_shift, br_mask)

# 3. Görselleştirme
plt.figure(figsize=(14, 10))

plt.subplot(2, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Orijinal Görsel")
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(img_lp, cmap='gray')
plt.title("Alçak Geçiren (Low-Pass)")
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(img_hp, cmap='gray')
plt.title("Yüksek Geçiren (High-Pass)")
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(img_bp, cmap='gray')
plt.title("Bant Geçiren (Band-Pass)")
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(img_br, cmap='gray')
plt.title("Bant Söndüren (Band-Reject)")
plt.axis('off')

plt.tight_layout()
plt.show()
