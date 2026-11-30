================================================================================
BILGISAYARLI GORU OZNITELIK CIKARICILARI KARSILASTIRMA RAPORU
(FAST, BRIEF, ORB, HOG, SIFT, LBP, Color Histogram)
================================================================================

1. OZET KARSILASTIRMA TABLOSU
--------------------------------------------------------------------------------
Yontem      | Odak Noktasi            | Olcek / Donme   | Hiz         
--------------------------------------------------------------------------------
FAST        | Kose noktalari          | Yok / Yok       | Cok yuksek  
BRIEF       | Ikili yama farki        | Yok / Yok       | Cok yuksek  
ORB         | Yonlu FAST + rBRIEF     | Kismi / Var     | Yuksek      
HOG         | Gradyan yonelimleri     | Kismi / Kismi   | Orta        
SIFT        | DoG anahtar noktalari   | Guclu / Guclu   | Dusuk       
LBP         | Piksel komsuluk dokusu  | Yok / Kismi     | Yuksek      
Color Hist. | Renk dagilimi           | Yok / Guclu     | Cok yuksek  
--------------------------------------------------------------------------------

2. AVANTAJ VE DEZAVANTAJLAR
--------------------------------------------------------------------------------
* FAST (Features from Accelerated Segment Test)
  [+] Gercek zamanli uygulamalarda cok yuksek kose tespit hizi.
  [-] Tanimlayicisi (descriptor) yoktur; gurultuye hassastir.

* BRIEF (Binary Robust Independent Elementary Features)
  [+] Dusuk bellek kullanimi, Hamming mesafesi ile cok hizli eslestirme.
  [-] Donme ve olcek degisimlerine karsi duyarlidir.

* ORB (Oriented FAST and Rotated BRIEF)
  [+] Hizli, patent kisiti olmayan, donmeye dayanikli hibrit yapi.
  [-] Olcek ve perspektif degisimlerinde SIFT kadar guclu degildir.

* HOG (Histogram of Oriented Gradients)
  [+] Nesne dis hatlari, sekil ve kenar yapisini yakalamada cok basarilidir.
  [-] Hesaplama maliyeti ortadir; buyuk donme acilarinda zayiflar.

* SIFT (Scale-Invariant Feature Transform)
  [+] Olcek, donme ve aydinlatma degisimlerinde en yuksek kararliligi sunar.
  [-] Hesaplama maliyeti yuksektir (yavas); 128-boyutlu float vektor uretir.

* LBP (Local Binary Patterns)
  [+] Yerel doku analizinde hizli ve monotonik isik degisimlerine direnclidir.
  [-] Global sekil bilgisini yakalamaz; duz/homojen alanlarda gurultuden etkilenir.

* Color Histogram (Renk Histogrami)
  [+] Cok hizlidir; nesne dondugunde renk dagilimi buyuk olcude korunur.
  [-] Konumsal (uzaysal) bilgiyi tamamen kaybeder; ortam isigina duyarlidir.

3. HIZLI SECIM REHBERI
--------------------------------------------------------------------------------
- Hizli takip ve gercek zamanli eslestirme : ORB veya FAST + BRIEF
- Olcek ve donme dayanikliligi            : SIFT
- Nesne sekli ve kontur tespiti           : HOG
- Yuzey ve doku analizi                   : LBP
- Hizli renk dagilimi ozetleme            : Color Histogram
================================================================================
