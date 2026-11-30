import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# 1. Görüntüyü Colab'e yükle ve gri (tek kanallı) olarak aç
print("Lütfen düşük kontrastlı bir resim yükleyin:")
uploaded = files.upload()
image_name = list(uploaded.keys())[0]

gray_img = cv2.imread(image_name, cv2.IMREAD_GRAYSCALE)
h, w = gray_img.shape

# ==========================================
# YÖNTEM 1: OpenCV Hazır CLAHE Fonksiyonu
# ==========================================
# clipLimit: Kontrast artış sınırlandırması, tileGridSize: Grid boyutu (ör: 8x8)
clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
opencv_clahe_img = clahe_obj.apply(gray_img)


# ==========================================
# YÖNTEM 2: Hazır Fonksiyonsuz Sıfırdan CLAHE Algoritması
# ==========================================
def manual_clahe(img, tile_size=8, clip_limit=2.0):
    height, width = img.shape
    # 1. Görüntüyü gridlere bölme boyutlarını hesapla
    # Grid sayıları (satır ve sütun bazlı kaç parça olacağı)
    n_rows = int(np.ceil(height / tile_size))
    n_cols = int(np.ceil(width / tile_size))
    
    # Padding / Boyut tamamlama (grid boyutuna tam oturması için)
    # Şimdilik basitçe matris boyutunu grid katına yuvarlayalım veya sınır kontrolü yapalım.
    # Daha temiz bir yaklaşım için her tile'ın sınırlarını dinamik belirleyelim:
    
    # Adım A: Her tile (blok) için Clip edilmiş Histogram ve CDF (LUT) hesaplama
    # Her tile için bir dönüşüm tablosu (LUT) saklayacağız.
    lut_grid = {}
    
    for r in range(n_rows):
        for c in range(n_cols):
            r_start = r * tile_size
            r_min = min(r_start, height)
            r_end = min((r + 1) * tile_size, height)
            
            c_start = c * tile_size
            c_min = min(c_start, width)
            c_end = min((c + 1) * tile_size, width)
            
            # Tile içindeki pikselleri al
            tile = img[r_min:r_end, c_min:c_end]
            tile_pixels = tile.size
            
            # 256-değerli Histogram çıkar
            hist = [0] * 256
            for y in range(tile.shape[0]):
                for x in range(tile.shape[1]):
                    hist[tile[y, x]] += 1
            
            # --- CLIPPING (Kontrast Sınırlandırma) ---
            if clip_limit > 0:
                # Gerçek clip limitini piksel sayısına oranla hesapla
                actual_clip_limit = max(1, int(clip_limit * (tile_pixels / 256.0)))
                excess = 0
                for i in range(256):
                    if hist[i] > actual_clip_limit:
                        excess += (hist[i] - actual_clip_limit)
                        hist[i] = actual_clip_limit
                
                # Artan (kesilen) pikselleri tüm binlere eşit dağıt
                increment = excess // 256
                remainder = excess % 256
                for i in range(256):
                    hist[i] += increment
                for i in range(remainder):
                    hist[i + (256 - remainder) // 2] += 1 # Basit dağıtım
            
            # --- CDF ve Eşitleme (LUT) Hesaplama ---
            cdf = [0] * 256
            cdf[0] = hist[0]
            for i in range(1, 256):
                cdf[i] = cdf[i - 1] + hist[i]
                
            cdf_min = 0
            for val in cdf:
                if val > 0:
                    cdf_min = val
                    break
                    
            lut = [0] * 256
            denominator = tile_pixels - cdf_min
            for i in range(256):
                if denominator > 0:
                    normalized = ((cdf[i] - cdf_min) / denominator) * 255.0
                    lut[i] = int(round(normalized))
                else:
                    lut[i] = i
            lut_grid[(r, c)] = lut

    # Adım B: Bilinear Interpolation (Çift Doğrusal İnterpolasyon) ile Blokları Birleştirme
    # Bu adım bloklar arasındaki sert keskinlik çizgilerini yok eder.
    output_img = np.zeros((height, width), dtype=np.uint8)
    
    for i in range(height):
        for j in range(width):
            # Hangi tile merkezleri arasında kaldığını bul
            # Grid merkez koordinatları
            r_idx = (i - tile_size / 2.0) / tile_size
            c_idx = (j - tile_size / 2.0) / tile_size
            
            r0 = int(np.floor(r_idx))
            c0 = int(np.floor(c_idx))
            r1 = r0 + 1
            c1 = c0 + 1
            
            pixel_val = img[i, j]
            
            # Sınır kontrolleri (Kenar pikselleri için)
            if r0 < 0: r0 = 0; r1 = 0
            if r1 >= n_rows: r0 = n_rows - 1; r1 = n_rows - 1
            if c0 < 0: c0 = 0; c1 = 0
            if c1 >= n_cols: c0 = n_cols - 1; c1 = n_cols - 1
            
            # Eğer tam merkezlerde veya köşe durumlardaysak interpolasyon ağırlıkları
            if r0 == r1:
                r_wt = 0.0
            else:
                r_wt = (i - (r0 * tile_size + tile_size / 2.0)) / tile_size
                r_wt = np.clip(r_wt, 0.0, 1.0)
                
            if c0 == c1:
                c_wt = 0.0
            else:
                c_wt = (j - (c0 * tile_size + tile_size / 2.0)) / tile_size
                c_wt = np.clip(c_wt, 0.0, 1.0)
                
            # 4 komşu tile'ın LUT değerlerini al
            val_r0_c0 = lut_grid.get((r0, c0), lut_grid[(0,0)])[pixel_val]
            val_r0_c1 = lut_grid.get((r0, c1), lut_grid[(0,0)])[pixel_val]
            val_r1_c0 = lut_grid.get((r1, c0), lut_grid[(0,0)])[pixel_val]
            val_r1_c1 = lut_grid.get((r1, c1), lut_grid[(0,0)])[pixel_val]
            
            # Çift doğrusal interpolasyon formülü
            top = val_r0_c0 * (1 - c_wt) + val_r0_c1 * c_wt
            bottom = val_r1_c0 * (1 - c_wt) + val_r1_c1 * c_wt
            final_val = top * (1 - r_wt) + bottom * r_wt
            
            output_img[i, j] = int(np.clip(final_val, 0, 255))
            
    return output_img

print("Manuel CLAHE hesaplanıyor (resim boyutuna göre birkaç saniye sürebilir)...")
manual_clahe_img = manual_clahe(gray_img, tile_size=16, clip_limit=2.0)
print("-> Manuel CLAHE tamamlandı!")


# ==========================================
# 3. Sonuçları Görselleştirme ve Karşılaştırma
# ==========================================
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray_img, cmap='gray', vmin=0, vmax=255)
plt.title('Orijinal Görüntü')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(opencv_clahe_img, cmap='gray', vmin=0, vmax=255)
plt.title('OpenCV Hazır CLAHE')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(manual_clahe_img, cmap='gray', vmin=0, vmax=255)
plt.title('Manuel Yazılan CLAHE')
plt.axis('off')

plt.tight_layout()
plt.show()
