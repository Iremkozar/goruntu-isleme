# 3x3 Sobel ve Prewitt Operatörlerinin Karşılaştırması

## 1. Amaç ve Ön İşleme
Bu çalışmada, ön yumuşatma için Gauss filtresi (`5x5`, $\sigma = 1.0$) uygulanan gri tonlamalı görüntüler üzerinde $3\times3$ **Sobel** ve **Prewitt** kenar algılama operatörlerinin yatay ve dikey yanıtları incelenmiştir. Ön yumuşatma adımının temel amacı, birinci türev tabanlı kenar operatörlerinin yüksek frekanslı piksel gürültüsüne verdiği sahte kenar tepkilerini azaltmaktır.

## 2. Çekirdek (Kernel) Yapıları
Her iki operatör de yatay ve dikey yönlerde yoğunluk gradyanını yaklaşık olarak hesaplar; ancak merkez satır/sütun ağırlıklarında ayrışır:

* **Prewitt Operatörü (Eşit Ağırlıklı):**
  $$P_x = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \qquad P_y = \begin{bmatrix} -1 & -1 & -1 \\ 0 & 0 & 0 \\ 1 & 1 & 1 \end{bmatrix}$$
* **Sobel Operatörü (Merkez Ağırlıklı):**
  $$S_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad S_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

## 3. Gözlemlenen Farklar ve Değerlendirme

| Kriter | 3x3 Prewitt | 3x3 Sobel |
| :--- | :--- | :--- |
| **Merkez Ağırlıklandırma** | Yok (tüm satır/sütun elemanları $\pm 1$ veya $0$) | Var (merkez piksel hattında $\pm 2$ ağırlık) |
| **Gürültü Hassasiyeti** | Merkez ağırlıklandırma olmadığı için gürültüye karşı daha hassas | Merkez satır/sütuna verilen ekstra ağırlık sayesinde gürültüye daha dirençli |
| **Kenar Tepki Şiddeti** | Daha hafif/düzgün kenar yanıtı | Özellikle belirgin kenar hatlarında daha güçlü ve vurgulu yanıt |
| **İnce Detay Koruması** | İnce yapılarda eşit ağırlıkla sade gradyan | Güçlü sınırları öne çıkarırken çok ince dokularda hafif kalınlaşma eğilimi |
| **Hesaplama Maliyeti** | Çok düşük (basit $3\times3$ çarpma-toplama) | Çok düşük (pratikte Sobel ile aynı mertebede) |

## 4. Sonuç
Gauss ön yumuşatmasıyla birlikte kullanıldığında hem **Sobel** hem de **Prewitt** operatörleri yatay ve dikey kenar geçişlerini başarılı biçimde ortaya çıkarır. **Prewitt**, eşit ağırlıklı basit türev yaklaşımı sunarken; **Sobel**, merkez ağırlıklandırması sayesinde pratik görüntülerde gürültü bastırma ve kenar belirginliği açısından bir adım öne çıkar.
