import cv2
import numpy as np
from google.colab.patches import cv2_imshow

# Önceki adımda yüklediğimiz 'img' (gri tonlamalı) matrisinin olduğunu varsayıyoruz.
# Eğer yeni çalıştırıyorsanız, dosya yükleme adımını buradan önce yapabilirsiniz:
# from google.colab import files
# uploaded = files.upload()
# img = cv2.imread(list(uploaded.keys())[0], cv2.IMREAD_GRAYSCALE)

h, w = img.shape

# --- 1. FARKLI BİT DERİNLİKLERİNE DÜŞÜRME (Bit-depth Reduction) ---
# Bit maskeleme yöntemiyle bitleri sıfırlayalım:
def set_bit_depth(image, target_bits):
    # Kaç bit silinecek?
    shift = 8 - target_bits
    # Maske oluştur (Örn: 4 bit için 11110000 -> 0xF0)
    mask = 0xFF << shift
    # Mantıksal VE (AND) işlemi ile istenmeyen düşük bitleri sıfırla
    return cv2.bitwise_and(image, mask)

img_4bit = set_bit_depth(img, 4) # 16 Ton
img_2bit = set_bit_depth(img, 2) # 4 Ton
img_1bit = set_bit_depth(img, 1) # 2 Ton (Sadece 0 ve 255)

print("--- Farklı Bit Derinlikleri ---")
print("4-Bit Hali (16 Ton):")
cv2_imshow(img_4bit)

print("2-Bit Hali (4 Ton):")
cv2_imshow(img_2bit)

print("1-Bit Hali (Siyah-Beyaz Eşiklenmiş):")
cv2_imshow(img_1bit)


# --- 2. BİT DÜZLEMLERİ (BIT PLANES) ---
# 8 bitlik her pikselin içinde 8 ayrı katman (bit) saklanır. 
# En yüksek bit (Bit 7) genel resmi ve büyük ışık/gölge geçişlerini tutar,
# en düşük bit (Bit 0) ise genellikle sadece gürültü (noise) taşır.

print("\n--- Bit Düzlemleri (Bit 0'dan Bit 7'ye) ---")
# Her bir bit katmanını tek tek çekip görselleştirelim (255 ile çarpıyoruz ki ekranda görünsün)
for bit_index in range(8):
    # İlgili bit değerini çek (0 veya 1) ve görünür kılmak için 255 ile çarp
    bit_plane = ((img >> bit_index) & 1) * 255
    bit_plane = bit_plane.astype(np.uint8)
    
    print(f"Bit {bit_index} Düzlemi:")
    cv2_imshow(bit_plane)
    
