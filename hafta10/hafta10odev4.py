%%writefile /content/custom_sgbc.cpp
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <cmath>
#include <opencv2/opencv.hpp>

// (rows, cols, numDisparities) 3D maliyet dizisi icin duz indeks yardimcisi
inline size_t idx3D(int y, int x, int d, int cols, int numDisp) {
    return (static_cast<size_t>(y) * cols + x) * numDisp + d;
}

// 1. Blok tabanli baslangic maliyet matrisi C(y, x, d) hesabi (SAD)
std::vector<float> computeInitialCost(const cv::Mat& left, const cv::Mat& right,
                                      int numDisp, int blockSize) {
    int rows = left.rows;
    int cols = left.cols;
    int half = blockSize / 2;
    std::vector<float> cost(static_cast<size_t>(rows) * cols * numDisp, 1e6f);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            int maxValidD = std::min(numDisp - 1, x);
            for (int d = 0; d <= maxValidD; ++d) {
                int xRight = x - d;
                int sad = 0;

                for (int wy = -half; wy <= half; ++wy) {
                    int yy = std::min(std::max(y + wy, 0), rows - 1);
                    const uchar* lPtr = left.ptr<uchar>(yy);
                    const uchar* rPtr = right.ptr<uchar>(yy);

                    for (int wx = -half; wx <= half; ++wx) {
                        int lx = std::min(std::max(x + wx, 0), cols - 1);
                        int rx = std::min(std::max(xRight + wx, 0), cols - 1);
                        sad += std::abs(static_cast<int>(lPtr[lx]) - static_cast<int>(rPtr[rx]));
                    }
                }
                cost[idx3D(y, x, d, cols, numDisp)] = static_cast<float>(sad);
            }
        }
    }
    return cost;
}

// 2. Tek bir (dy, dx) yonu boyunca SGBC maliyet toplama (L_r)
void aggregateSingleDirection(const std::vector<float>& initCost,
                              std::vector<float>& totalCost,
                              int rows, int cols, int numDisp,
                              int dy, int dx, float P1, float P2) {
    std::vector<float> lr(static_cast<size_t>(rows) * cols * numDisp, 0.0f);

    // Tarama sirasini yone gore belirle
    std::vector<int> ys(rows), xs(cols);
    for (int y = 0; y < rows; ++y) ys[y] = (dy > 0) ? y : (rows - 1 - y);
    for (int x = 0; x < cols; ++x) xs[x] = (dx > 0) ? x : (cols - 1 - x);

    const float INF = 1e9f;

    for (int y : ys) {
        for (int x : xs) {
            int py = y - dy;
            int px = x - dx;
            bool hasPrev = (py >= 0 && py < rows && px >= 0 && px < cols);

            float minPrev = INF;
            if (hasPrev) {
                for (int d = 0; d < numDisp; ++d) {
                    minPrev = std::min(minPrev, lr[idx3D(py, px, d, cols, numDisp)]);
                }
            }

            for (int d = 0; d < numDisp; ++d) {
                float c = initCost[idx3D(y, x, d, cols, numDisp)];
                if (!hasPrev) {
                    lr[idx3D(y, x, d, cols, numDisp)] = c;
                    continue;
                }

                float costSame = lr[idx3D(py, px, d, cols, numDisp)];
                float costP1 = INF;
                if (d > 0) {
                    costP1 = std::min(costP1, lr[idx3D(py, px, d - 1, cols, numDisp)] + P1);
                }
                if (d + 1 < numDisp) {
                    costP1 = std::min(costP1, lr[idx3D(py, px, d + 1, cols, numDisp)] + P1);
                }
                float costP2 = minPrev + P2;

                float bestPrev = std::min({costSame, costP1, costP2});
                // Tasmayi onlemek icin minPrev cikarilir
                float agg = c + bestPrev - minPrev;

                lr[idx3D(y, x, d, cols, numDisp)] = agg;
                totalCost[idx3D(y, x, d, cols, numDisp)] += agg;
            }
        }
    }
}

cv::Mat computeSGBCDisparity(const cv::Mat& left, const cv::Mat& right,
                             int numDisp = 64, int blockSize = 5,
                             float P1 = 120.0f, float P2 = 800.0f) {
    int rows = left.rows;
    int cols = left.cols;

    std::vector<float> initCost = computeInitialCost(left, right, numDisp, blockSize);
    std::vector<float> totalCost(static_cast<size_t>(rows) * cols * numDisp, 0.0f);

    // 8 yon: yatay, dikey ve capraz tarama yollari
    const std::vector<std::pair<int, int>> dirs = {
        { 0,  1}, { 0, -1},
        { 1,  0}, {-1,  0},
        { 1,  1}, { 1, -1},
        {-1,  1}, {-1, -1}
    };

    for (const auto& dir : dirs) {
        aggregateSingleDirection(initCost, totalCost, rows, cols, numDisp,
                                 dir.first, dir.second, P1, P2);
    }

    cv::Mat disp(rows, cols, CV_32F);
    for (int y = 0; y < rows; ++y) {
        float* dRow = disp.ptr<float>(y);
        for (int x = 0; x < cols; ++x) {
            float bestVal = std::numeric_limits<float>::infinity();
            int bestD = 0;
            for (int d = 0; d < numDisp; ++d) {
                float val = totalCost[idx3D(y, x, d, cols, numDisp)];
                if (val < bestVal) {
                    bestVal = val;
                    bestD = d;
                }
            }
            dRow[x] = static_cast<float>(bestD);
        }
    }
    return disp;
}

int main() {
    cv::Mat left = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_GRAYSCALE);
    cv::Mat right = cv::imread("/content/scene1.row3.col3.ppm", cv::IMREAD_GRAYSCALE);

    if (left.empty() || right.empty()) {
        std::cerr << "HATA: .ppm dosyalari bulunamadi!" << std::endl;
        return 1;
    }

    int numDisp = 64;
    int blockSize = 5;
    float P1 = 120.0f; // Kucuk disparity degisim cezasi (yumusak gecis)
    float P2 = 800.0f; // Buyuk disparity sicrama cezasi

    int64 t0 = cv::getTickCount();
    cv::Mat disp = computeSGBCDisparity(left, right, numDisp, blockSize, P1, P2);
    double ms = (cv::getTickCount() - t0) / cv::getTickFrequency() * 1000.0;
    std::cout << "SGBC calisma suresi: " << ms << " ms" << std::endl;

    cv::Mat disp8U, dispColor;
    cv::normalize(disp, disp8U, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(disp8U, dispColor, cv::COLORMAP_JET);

    cv::imwrite("/content/sgbc_disparity_color.png", dispColor);
    std::cout << "TAMAM: /content/sgbc_disparity_color.png olusturuldu." << std::endl;
    return 0;
}



%%bash
cd /content
[ -f scene1.row3.col1.ppm ] || unzip -o scene1.row3.col1.ppm.zip
[ -f scene1.row3.col3.ppm ] || unzip -o scene1.row3.col3.ppm.zip

if ! pkg-config --exists opencv4 2>/dev/null; then
    apt-get update -qq && apt-get install -y -qq libopencv-dev
fi

g++ -O3 -std=c++17 /content/custom_sgbc.cpp -o /content/custom_sgbc $(pkg-config --cflags --libs opencv4)
/content/custom_sgbc



import cv2
from matplotlib import pyplot as plt

img = cv2.imread("/content/sgbc_disparity_color.png")
assert img is not None, "sgbc_disparity_color.png olusmamis; onceki hucreyi kontrol edin."

plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Kendi SGBC Fark Haritasi (8 Yonlu Maliyet Toplama)")
plt.axis("off")
plt.show()                                                                      
