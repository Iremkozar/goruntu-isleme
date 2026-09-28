import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from google.colab.patches import cv2_imshow
from google.colab import files

# 1. Resim Yükleme (Eğer yüklemediyseniz)
print("Lütfen işlemek istediğiniz resmi yükleyin:")
uploaded = files.upload()
filename = list(uploaded.keys())[0]

# Görüntüyü doğrudan tek kanallı (siyah-beyaz / grayscale) okuyoruz
img_gray = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

# 2. İşleme Fonksiyonu (Her bir şerit/parça üzerinde çalışır)
def process_chunk_pixels(chunk, brightness_offset, target_bits):
    h, w = chunk.shape
    processed_chunk = np.zeros((h, w), dtype=np.uint8)
    
    # İstenen bit derinliğine göre maske ve kaydırma miktarı hesaplama
    shift = 8 - target_bits
    mask = 0xFF << shift
    
    # Piksel tabanlı döngü (Her satır ve sütunu tek tek geziyoruz)
    for i in range(h):
        for j in range(w):
            val = int(chunk[i, j])
            
            # A) Parlaklık ayarı (Taşmaları önlemek için np.clip sınırlandırmasıyla)
            val = np.clip(val + brightness_offset, 0, 255)
            
            # B) Bit derinliği ile oynama (Kuantalama / 6-bit, 4-bit vb. etkisi)
            val = val & mask
            
            processed_chunk[i, j] = np.uint8(val)
            
    return processed_chunk

# 3. Paralel Yönetim Fonksiyonu (Resmi N parçaya böler)
def parallel_image_processing(image, num_threads, brightness_offset, target_bits):
    h, w = image.shape
    chunk_height = h // num_threads
    
    chunks = []
    for i in range(num_threads):
        start_y = i * chunk_height
        # Son parça kalan küsurat piksellerini de alsın
        end_y = (i + 1) * chunk_height if i < num_threads - 1 else h
        chunks.append((start_y, end_y, image[start_y:end_y, :]))
        
    def worker(chunk_info):
        start_y, end_y, data = chunk_info
        res_chunk = process_chunk_pixels(data, brightness_offset, target_bits)
        return start_y, end_y, res_chunk

    output_image = image.copy()
    print(f"Görüntü {num_threads} çekirdeğe (thread) bölünüp paralel işleniyor...")
    
    # Thread havuzu ile eşzamanlı çalıştırma
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        results = executor.map(worker, chunks)
        
    for start_y, end_y, res_chunk in results:
        output_image[start_y:end_y, :] = res_chunk
        
    return output_image

# --- PARAMETRELER ---
N_threads = 4          # Kaç çekirdeğe/parçaya bölüneceği
parlaklik_farki = 30   # Parlaklık artışı (+) veya azalışı (-)
hedef_bit = 6          # Bit derinliği (Örn: 6-bit -> 64 farklı ton)

# 4. İşlemi Başlat
islenmis_img = parallel_image_processing(img_gray, N_threads, parlaklik_farki, hedef_bit)

# 5. Kaydet ve Göster
cv2.imwrite('paralel_islenmis_siyah_beyaz.jpg', islenmis_img)
print("İşlem tamamlandı ve kaydedildi!")

print("\n--- Orijinal Siyah-Beyaz Görüntü ---")
cv2_imshow(img_gray)

print(f"\n--- {N_threads} Çekirdekte İşlenmiş ({hedef_bit}-Bit & Parlaklık Ayarlı) Görüntü ---")
cv2_imshow(islenmis_img)
