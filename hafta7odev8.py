import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Görüntüyü Yükleme ve 2'nin Katına Ayarlama
img_path = image_filename # Bir önceki adımda yüklediğimiz görsel değişkeni
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    # Eğer dosya adı bulunamazsa alternatif olarak arayalım
    import os
    image_files = [f for f in os.listdir('.') if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    img = cv2.imread(image_files[0], cv2.IMREAD_GRAYSCALE)

h, w = img.shape
next_h = 2 ** int(np.ceil(np.log2(h)))
next_w = 2 ** int(np.ceil(np.log2(w)))
original_img = cv2.resize(img, (next_w, next_h), interpolation=cv2.INTER_CUBIC)

# 2. Gürültü Ekleme Fonksiyonları
def add_gaussian_noise(image, mean=0.0, var=0.01):
    """Görüntüye Gauss gürültüsü ekler."""
    image_float = image.astype(np.float32) / 255.0
    sigma = np.sqrt(var)
    gauss = np.random.normal(mean, sigma, image.shape)
    noisy = image_float + gauss
    noisy = np.clip(noisy, 0.0, 1.0)
    return (noisy * 255).astype(np.uint8)

def add_salt_and_pepper_noise(image, salt_prob=0.02, pepper_prob=0.02):
    """Görüntüye Tuz ve Biber (Salt & Pepper) gürültüsü ekler."""
    noisy = image.copy()
    # Salt (Beyaz noktalar - 255)
    num_salt = np.ceil(salt_prob * image.size)
    coords = [np.randint(0, i - 1, int(num_salt)) for i in image.shape]
    noisy[tuple(coords)] = 255
    
    # Pepper (Siyah noktalar - 0)
    num_pepper = np.ceil(pepper_prob * image.size)
    coords = [np.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    noisy[tuple(coords)] = 0
    return noisy

# Güvenli rastgele koordinat seçimi için salt&pepper alternatifi (NumPy uyumlu)
def add_salt_and_pepper_safe(image, amount=0.05):
    output = image.copy()
    mask = np.random.rand(*image.shape)
    output[mask < amount / 2] = 0        # Pepper (Siyah)
    output[mask > 1 - amount / 2] = 255  # Salt (Beyaz)
    return output

# Gürültülü görüntüleri üretelim
gaussian_noisy_img = add_gaussian_noise(original_img, mean=0.0, var=0.02)
sp_noisy_img = add_salt_and_pepper_safe(original_img, amount=0.06)

# 3. 2D DFT ve Harmonik Matris Hesaplama Fonksiyonu
def get_harmonic_spectrum(image):
    f_transform = np.fft.fft2(image.astype(np.float32))
    f_shift = np.fft.fftshift(f_transform)
    return np.log(1.0 + np.abs(f_shift))

spec_original = get_harmonic_spectrum(original_img)
spec_gaussian = get_harmonic_spectrum(gaussian_noisy_img)
spec_sp = get_harmonic_spectrum(sp_noisy_img)

# 4. Sonuçları Görselleştirme ve Kıyaslama
plt.figure(figsize=(15, 10))

# --- Orijinal ---
plt.subplot(3, 2, 1)
plt.imshow(original_img, cmap='gray')
plt.title("Orijinal Görsel", fontsize=11)
plt.axis('off')

plt.subplot(3, 2, 2)
plt.imshow(spec_original, cmap='magma')
plt.title("Orijinal Harmonik Matrisi (Spektrum)", fontsize=11)
plt.colorbar(label='Log(Genlik)')

# --- Gauss Gürültülü ---
plt.subplot(3, 2, 3)
plt.imshow(gaussian_noisy_img, cmap='gray')
plt.title("Gauss Gürültülü Görsel (var=0.02)", fontsize=11)
plt.axis('off')

plt.subplot(3, 2, 4)
plt.imshow(spec_gaussian, cmap='magma')
plt.title("Gauss Gürültülü Harmonik Matrisi", fontsize=11)
plt.colorbar(label='Log(Genlik)')

# --- Salt & Pepper Gürültülü ---
plt.subplot(3, 2, 5)
plt.imshow(sp_noisy_img, cmap='gray')
plt.title("Salt & Pepper Gürültülü Görsel (oran=0.06)", fontsize=11)
plt.axis('off')

plt.subplot(3, 2, 6)
plt.imshow(spec_sp, cmap='magma')
plt.title("Salt & Pepper Gürültülü Harmonik Matrisi", fontsize=11)
plt.colorbar(label='Log(Genlik)')

plt.tight_layout()
plt.show()
