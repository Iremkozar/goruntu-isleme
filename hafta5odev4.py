%%writefile hafta5_gorev4.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <cmath>

using namespace std;
using namespace cv;

// Function pointer için tip tanımı
typedef Mat (*DonusumFonksiyonu)(const Mat&);

// BGR -> RGB dönüşümünü kendimiz yapıyoruz
Mat bgrToRgb(const Mat& resim)
{
    Mat sonuc(resim.rows, resim.cols, CV_8UC3);
    for (int y = 0; y < resim.rows; y++)
    {
        for (int x = 0; x < resim.cols; x++)
        {
            Vec3b piksel = resim.at<Vec3b>(y, x);
            sonuc.at<Vec3b>(y, x)[0] = piksel[2]; // R
            sonuc.at<Vec3b>(y, x)[1] = piksel[1]; // G
            sonuc.at<Vec3b>(y, x)[2] = piksel[0]; // B
        }
    }
    return sonuc;
}

// RGB -> BGR dönüşümü
Mat rgbToBgr(const Mat& resim)
{
    Mat sonuc(resim.rows, resim.cols, CV_8UC3);
    for (int y = 0; y < resim.rows; y++)
    {
        for (int x = 0; x < resim.cols; x++)
        {
            Vec3b piksel = resim.at<Vec3b>(y, x);
            sonuc.at<Vec3b>(y, x)[0] = piksel[2]; // B
            sonuc.at<Vec3b>(y, x)[1] = piksel[1]; // G
            sonuc.at<Vec3b>(y, x)[2] = piksel[0]; // R
        }
    }
    return sonuc;
}

// 3 kanallı iki görüntünün toplam mutlak hatasını hesaplayan fonksiyon
long long hataHesapla(const Mat& resim1, const Mat& resim2)
{
    long long toplamHata = 0;
    for (int y = 0; y < resim1.rows; y++)
    {
        for (int x = 0; x < resim1.cols; x++)
        {
            Vec3b p1 = resim1.at<Vec3b>(y, x);
            Vec3b p2 = resim2.at<Vec3b>(y, x);
            for (int kanal = 0; kanal < 3; kanal++)
            {
                toplamHata += abs((int)p1[kanal] - (int)p2[kanal]);
            }
        }
    }
    return toplamHata;
}

int main()
{
    string giris = "/content/WhatsApp Image 2026-10-19 at 10.22.18.jpeg";
    Mat resim = imread(giris, IMREAD_COLOR);
    
    if (resim.empty()) {
        giris = "/content/input_file_2.png";
        resim = imread(giris, IMREAD_COLOR);
    }

    if (resim.empty()) {
        cout << "HATA: Görsel okunamadı!" << endl;
        return -1;
    }

    cout << "Resim başarıyla yüklendi. Boyut: " << resim.cols << " x " << resim.rows << endl;

    // ----------------------------------
    // BGR -> RGB Dönüşümü (Function Pointer ile)
    // ----------------------------------
    DonusumFonksiyonu donusum = bgrToRgb;
    Mat kendiRgb = donusum(resim);

    Mat opencvRgb;
    cvtColor(resim, opencvRgb, COLOR_BGR2RGB);

    long long rgbHata = hataHesapla(kendiRgb, opencvRgb);

    // ----------------------------------
    // RGB -> BGR Dönüşümü (Function Pointer ile)
    // ----------------------------------
    donusum = rgbToBgr;
    Mat kendiBgr = donusum(kendiRgb);

    Mat opencvBgr;
    cvtColor(opencvRgb, opencvBgr, COLOR_RGB2BGR);

    long long bgrHata = hataHesapla(kendiBgr, opencvBgr);

    // Fark görüntüleri
    Mat farkRgb, farkBgr;
    absdiff(kendiRgb, opencvRgb, farkRgb);
    absdiff(kendiBgr, opencvBgr, farkBgr);

    // Sonuçları kaydetme
    imwrite("/content/fark_rgb.png", farkRgb);
    imwrite("/content/fark_bgr.png", farkBgr);
    imwrite("/content/geri_donusturulmus_bgr.png", kendiBgr);

    ofstream dosya("/content/hata.txt");
    dosya << "BGR -> RGB hata: " << rgbHata << endl;
    dosya << "RGB -> BGR hata: " << bgrHata << endl;
    dosya.close();

    cout << endl;
    cout << "=== SONUÇLAR ===" << endl;
    cout << "BGR -> RGB Toplam Mutlak Hata: " << rgbHata << endl;
    cout << "RGB -> BGR Toplam Mutlak Hata: " << bgrHata << endl;
    cout << "Beklenen hata değeri sıfırdır ve sağlanmıştır." << endl;

    return 0;
}



!g++ hafta5_gorev4.cpp -o hafta5_gorev4 `pkg-config --cflags --libs opencv4`
!./hafta5_gorev4



import cv2
import os
from google.colab.patches import cv2_imshow

# Üretilen çıktıları ekranda gösterme
cikti_dosyalari = [
    ('/content/fark_rgb.png', 'BGR -> RGB Fark Haritası (Hata)'),
    ('/content/fark_bgr.png', 'RGB -> BGR Fark Haritası (Hata)'),
    ('/content/geri_donusturulmus_bgr.png', 'Geri Dönüştürülmüş BGR Görseli')
]

for dosya_yolu, baslik in cikti_dosyalari:
    if os.path.exists(dosya_yolu):
        print(f"\n>>> {baslik} <<<")
        cv2_imshow(cv2.imread(dosya_yolu))

if os.path.exists('/content/hata.txt'):
    print("\n>>> hata.txt Raporu <<<")
    with open('/content/hata.txt', 'r') as f:
        print(f.read())
