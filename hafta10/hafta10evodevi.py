from google.colab import files

uploaded = files.upload()
print("Yüklenen dosyalar:", list(uploaded.keys()))


%%bash
set -e
cd /content

# Zaten .ppm varsa tekrar açmaya gerek kalmasın; yoksa zip'i bulup aç
if [ ! -f scene1.row3.col1.ppm ]; then
    ZIP1=$(ls -t scene1.row3.col1.ppm*.zip 2>/dev/null | head -n 1)
    test -n "$ZIP1" || { echo "HATA: scene1.row3.col1.ppm*.zip bulunamadi!"; exit 1; }
    unzip -o "$ZIP1"
fi

if [ ! -f scene1.row3.col3.ppm ]; then
    ZIP3=$(ls -t scene1.row3.col3.ppm*.zip 2>/dev/null | head -n 1)
    test -n "$ZIP3" || { echo "HATA: scene1.row3.col3.ppm*.zip bulunamadi!"; exit 1; }
    unzip -o "$ZIP3"
fi

if ! pkg-config --exists opencv4 2>/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libopencv-dev
fi

cat << 'EOF' > /content/sparse_stereo.cpp
#include <iostream>
#include <limits>
#include <cmath>
#include <opencv2/opencv.hpp>

cv::Mat computeSparseDisparity(const cv::Mat& left, const cv::Mat& right,
                               const cv::Mat& edgeMask,
                               int maxDisparity = 64, int blockSize = 7) {
    CV_Assert(!left.empty() && !right.empty() && !edgeMask.empty());
    CV_Assert(left.size() == right.size() && left.size() == edgeMask.size());

    int rows = left.rows;
    int cols = left.cols;
    int half = blockSize / 2;

    cv::Mat sparseDisp(rows, cols, CV_32F, cv::Scalar(-1.0f));

    for (int y = half; y < rows - half; ++y) {
        const uchar* eRow = edgeMask.ptr<uchar>(y);
        float* dRow = sparseDisp.ptr<float>(y);

        for (int x = half; x < cols - half; ++x) {
            if (eRow[x] == 0) {
                continue;
            }

            long long bestCost = std::numeric_limits<long long>::max();
            int bestDisp = 0;

            int upperD = std::min(maxDisparity, x - half);
            for (int d = 0; d <= upperD; ++d) {
                int xRight = x - d;
                long long sad = 0;

                for (int wy = -half; wy <= half; ++wy) {
                    const uchar* lPtr = left.ptr<uchar>(y + wy);
                    const uchar* rPtr = right.ptr<uchar>(y + wy);

                    for (int wx = -half; wx <= half; ++wx) {
                        int diff = static_cast<int>(lPtr[x + wx]) -
                                   static_cast<int>(rPtr[xRight + wx]);
                        sad += std::abs(diff);
                    }
                }

                if (sad < bestCost) {
                    bestCost = sad;
                    bestDisp = d;
                }
            }

            dRow[x] = static_cast<float>(bestDisp);
        }
    }

    return sparseDisp;
}

int main() {
    cv::Mat left = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_GRAYSCALE);
    cv::Mat right = cv::imread("/content/scene1.row3.col3.ppm", cv::IMREAD_GRAYSCALE);

    if (left.empty() || right.empty()) {
        std::cerr << "HATA: .ppm dosyalari okunamadi!" << std::endl;
        return 1;
    }

    cv::Mat leftBlur, edges;
    cv::GaussianBlur(left, leftBlur, cv::Size(3, 3), 1.0);
    cv::Canny(leftBlur, edges, 50, 150);

    int maxDisparity = 64;
    int blockSize = 7;
    int64 t0 = cv::getTickCount();
    cv::Mat sparseDisp = computeSparseDisparity(left, right, edges, maxDisparity, blockSize);
    double elapsedMs = (cv::getTickCount() - t0) / cv::getTickFrequency() * 1000.0;

    int edgeCount = cv::countNonZero(edges);
    int totalPixels = left.rows * left.cols;
    std::cout << "Kenar piksel sayisi: " << edgeCount << " / " << totalPixels
              << " (" << (100.0 * edgeCount / totalPixels) << "%)" << std::endl;
    std::cout << "Seyrek stereo hesaplama suresi: " << elapsedMs << " ms" << std::endl;

    cv::Mat validMask = (sparseDisp >= 0.0f);
    cv::Mat dispNorm = cv::Mat::zeros(left.size(), CV_8U);
    cv::normalize(sparseDisp, dispNorm, 0, 255, cv::NORM_MINMAX, CV_8U, validMask);

    cv::Mat sparseColor(left.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat jetMap;
    cv::applyColorMap(dispNorm, jetMap, cv::COLORMAP_JET);
    jetMap.copyTo(sparseColor, validMask);

    cv::Mat dilatedDisp;
    cv::dilate(sparseColor, dilatedDisp, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    cv::imwrite("/content/edges_map.png", edges);
    cv::imwrite("/content/sparse_disparity.png", sparseColor);
    cv::imwrite("/content/sparse_disparity_dilated.png", dilatedDisp);

    std::cout << "TAMAM: Goruntuler kaydedildi." << std::endl;
    return 0;
}
EOF

g++ -O3 -std=c++17 /content/sparse_stereo.cpp -o /content/sparse_stereo $(pkg-config --cflags --libs opencv4)
/content/sparse_stereo



import cv2
from matplotlib import pyplot as plt

edges = cv2.imread("/content/edges_map.png", cv2.IMREAD_GRAYSCALE)
sparse = cv2.imread("/content/sparse_disparity.png")
dilated = cv2.imread("/content/sparse_disparity_dilated.png")

assert edges is not None and sparse is not None and dilated is not None, "Görseller bulunamadı."

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].imshow(edges, cmap="gray")
axes[0].set_title("1. Canny Kenar Haritasi")
axes[0].axis("off")

axes[1].imshow(cv2.cvtColor(sparse, cv2.COLOR_BGR2RGB))
axes[1].set_title("2. Seyrek Fark Haritasi (Piksel)")
axes[1].axis("off")

axes[2].imshow(cv2.cvtColor(dilated, cv2.COLOR_BGR2RGB))
axes[2].set_title("3. Seyrek Fark Haritasi (Genisletilmis)")
axes[2].axis("off")

plt.tight_layout()
plt.show()
                                                                          
                                                                          
