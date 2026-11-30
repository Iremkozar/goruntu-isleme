%%writefile /content/bin_histogram_map.cpp
#include <iostream>
#include <array>
#include <algorithm>
#include <opencv2/opencv.hpp>

cv::Mat computeDominantBinImage(const cv::Mat& gray, int n) {
    CV_Assert(!gray.empty() && gray.type() == CV_8UC1);
    CV_Assert(n >= 1 && n % 2 == 1);

    int rows = gray.rows;
    int cols = gray.cols;
    int half = n / 2;

    cv::Mat out = cv::Mat::zeros(rows, cols, CV_8UC1);

    for (int y = 0; y < rows; ++y) {
        uchar* outRow = out.ptr<uchar>(y);
        int yStart = std::max(0, y - half);
        int yEnd   = std::min(rows - 1, y + half);

        for (int x = 0; x < cols; ++x) {
            int xStart = std::max(0, x - half);
            int xEnd   = std::min(cols - 1, x + half);

            std::array<int, 8> hist = {0, 0, 0, 0, 0, 0, 0, 0};

            // n x n komsuluktaki pikseller icin 8-seleli (32'lik araliklar) histogram
            for (int wy = yStart; wy <= yEnd; ++wy) {
                const uchar* rowPtr = gray.ptr<uchar>(wy);
                for (int wx = xStart; wx <= xEnd; ++wx) {
                    int binId = static_cast<int>(rowPtr[wx]) / 32; // 0..7
                    binId = std::clamp(binId, 0, 7);
                    hist[binId]++;
                }
            }

            // En yuksek degerli sele ID'sini (0..7) bul
            int bestBin = 0;
            int maxCount = hist[0];
            for (int b = 1; b < 8; ++b) {
                if (hist[b] > maxCount) {
                    maxCount = hist[b];
                    bestBin = b;
                }
            }

            // Sele ID'sini 32 ile carp ve cikti pikseline yaz (0..224)
            outRow[x] = static_cast<uchar>(bestBin * 32);
        }
    }

    return out;
}

int main() {
    // Arşivden çıkan .ppm dosyasını veya yüklediğiniz bir resmi okuyun
    cv::Mat gray = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        gray = cv::imread("/content/input.png", cv::IMREAD_GRAYSCALE);
    }
    if (gray.empty()) {
        std::cerr << "HATA: Goruntu bulunamadi! (/content/scene1.row3.col1.ppm veya /content/input.png)" << std::endl;
        return 1;
    }

    int n = 7; // n x n komsuluk boyutu (orn. 3, 5, 7, 11)
    cv::Mat result = computeDominantBinImage(gray, n);

    cv::imwrite("/content/dominant_bin_x32.png", result);
    std::cout << "TAMAM: /content/dominant_bin_x32.png kaydedildi (n=" << n << ")." << std::endl;
    return 0;
}




%%bash
set -e
cd /content

if [ ! -f scene1.row3.col1.ppm ] && [ -f scene1.row3.col1.ppm.zip ]; then
    unzip -o scene1.row3.col1.ppm.zip
fi

if ! pkg-config --exists opencv4 2>/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libopencv-dev
fi

g++ -O3 -std=c++17 /content/bin_histogram_map.cpp -o /content/bin_histogram_map $(pkg-config --cflags --libs opencv4)
/content/bin_histogram_map




import cv2
import numpy as np
from matplotlib import pyplot as plt

out_img = cv2.imread("/content/dominant_bin_x32.png", cv2.IMREAD_GRAYSCALE)
assert out_img is not None, "dominant_bin_x32.png bulunamadı."

print("Çıktıdaki benzersiz parlaklık değerleri:", np.unique(out_img))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].imshow(out_img, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("8-Sele Baskın ID x 32 (Gri Ton)")
axes[0].axis("off")

axes[1].imshow(out_img, cmap="jet", vmin=0, vmax=224)
axes[1].set_title("Sele Seviyeleri (0..224)")
axes[1].axis("off")

plt.tight_layout()
plt.show()                                                                                  
