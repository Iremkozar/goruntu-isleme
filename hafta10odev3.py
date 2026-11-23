%%writefile /content/stereo_metrics.cpp
#include <iostream>
#include <vector>
#include <string>
#include <limits>
#include <cmath>
#include <opencv2/opencv.hpp>

// Tum metrikler icin ortak fonksiyon pointer tipi:
// (solGoruntu, sagGoruntu, solX, solY, sagX, blokBoyutu) -> double skor/maliyet
using BlockMetricFunc = double (*)(const cv::Mat&, const cv::Mat&, int, int, int, int);

// 1. SAD: Dusuk deger daha iyi (maliyet)
double metricSAD(const cv::Mat& left, const cv::Mat& right,
                 int lx, int ly, int rx, int blockSize) {
    int half = blockSize / 2;
    int rows = left.rows;
    int cols = left.cols;
    double sad = 0.0;

    for (int wy = -half; wy <= half; ++wy) {
        int yy = std::min(std::max(ly + wy, 0), rows - 1);
        const uchar* lPtr = left.ptr<uchar>(yy);
        const uchar* rPtr = right.ptr<uchar>(yy);

        for (int wx = -half; wx <= half; ++wx) {
            int x1 = std::min(std::max(lx + wx, 0), cols - 1);
            int x2 = std::min(std::max(rx + wx, 0), cols - 1);
            sad += std::abs(static_cast<int>(lPtr[x1]) - static_cast<int>(rPtr[x2]));
        }
    }
    return sad;
}

// 2. SSD: Dusuk deger daha iyi (maliyet)
double metricSSD(const cv::Mat& left, const cv::Mat& right,
                 int lx, int ly, int rx, int blockSize) {
    int half = blockSize / 2;
    int rows = left.rows;
    int cols = left.cols;
    double ssd = 0.0;

    for (int wy = -half; wy <= half; ++wy) {
        int yy = std::min(std::max(ly + wy, 0), rows - 1);
        const uchar* lPtr = left.ptr<uchar>(yy);
        const uchar* rPtr = right.ptr<uchar>(yy);

        for (int wx = -half; wx <= half; ++wx) {
            int x1 = std::min(std::max(lx + wx, 0), cols - 1);
            int x2 = std::min(std::max(rx + wx, 0), cols - 1);
            double diff = static_cast<double>(lPtr[x1]) - static_cast<double>(rPtr[x2]);
            ssd += diff * diff;
        }
    }
    return ssd;
}

// 3. ZNCC: Yuksek deger daha iyi (benzerlik, [-1, 1])
double metricZNCC(const cv::Mat& left, const cv::Mat& right,
                  int lx, int ly, int rx, int blockSize) {
    int half = blockSize / 2;
    int rows = left.rows;
    int cols = left.cols;
    int n = blockSize * blockSize;

    double sumL = 0.0, sumR = 0.0;
    for (int wy = -half; wy <= half; ++wy) {
        int yy = std::min(std::max(ly + wy, 0), rows - 1);
        const uchar* lPtr = left.ptr<uchar>(yy);
        const uchar* rPtr = right.ptr<uchar>(yy);

        for (int wx = -half; wx <= half; ++wx) {
            int x1 = std::min(std::max(lx + wx, 0), cols - 1);
            int x2 = std::min(std::max(rx + wx, 0), cols - 1);
            sumL += static_cast<double>(lPtr[x1]);
            sumR += static_cast<double>(rPtr[x2]);
        }
    }

    double meanL = sumL / n;
    double meanR = sumR / n;

    double num = 0.0, denL = 0.0, denR = 0.0;
    for (int wy = -half; wy <= half; ++wy) {
        int yy = std::min(std::max(ly + wy, 0), rows - 1);
        const uchar* lPtr = left.ptr<uchar>(yy);
        const uchar* rPtr = right.ptr<uchar>(yy);

        for (int wx = -half; wx <= half; ++wx) {
            int x1 = std::min(std::max(lx + wx, 0), cols - 1);
            int x2 = std::min(std::max(rx + wx, 0), cols - 1);
            double dl = static_cast<double>(lPtr[x1]) - meanL;
            double dr = static_cast<double>(rPtr[x2]) - meanR;
            num += dl * dr;
            denL += dl * dl;
            denR += dr * dr;
        }
    }

    double denom = std::sqrt(denL * denR);
    if (denom < 1e-6) {
        return -1.0; // Homojen/duz bloklarda kararsizligi engelle
    }
    return num / denom;
}

// Fonksiyon pointer alan genel blok eslestirme fonksiyonu
cv::Mat computeDisparityWithMetric(const cv::Mat& left, const cv::Mat& right,
                                   BlockMetricFunc metricFn, bool higherIsBetter,
                                   int maxDisparity = 64, int blockSize = 7) {
    CV_Assert(metricFn != nullptr);
    int rows = left.rows;
    int cols = left.cols;
    cv::Mat disp = cv::Mat::zeros(rows, cols, CV_32F);

    for (int y = 0; y < rows; ++y) {
        float* dRow = disp.ptr<float>(y);
        for (int x = 0; x < cols; ++x) {
            double bestScore = higherIsBetter ? -std::numeric_limits<double>::infinity()
                                              :  std::numeric_limits<double>::infinity();
            int bestDisp = 0;

            int upperD = std::min(maxDisparity, x);
            for (int d = 0; d <= upperD; ++d) {
                double score = metricFn(left, right, x, y, x - d, blockSize);
                bool isBetter = higherIsBetter ? (score > bestScore) : (score < bestScore);
                if (isBetter) {
                    bestScore = score;
                    bestDisp = d;
                }
            }
            dRow[x] = static_cast<float>(bestDisp);
        }
    }
    return disp;
}

cv::Mat colorizeDisparity(const cv::Mat& dispFloat, const std::string& title) {
    cv::Mat disp8U, dispColor;
    cv::normalize(dispFloat, disp8U, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(disp8U, dispColor, cv::COLORMAP_JET);

    int barH = 32;
    cv::Mat canvas(dispColor.rows + barH, dispColor.cols, CV_8UC3, cv::Scalar(25, 25, 25));
    dispColor.copyTo(canvas(cv::Rect(0, barH, dispColor.cols, dispColor.rows)));
    cv::putText(canvas, title, cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
    return canvas;
}

int main() {
    cv::Mat left = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_GRAYSCALE);
    cv::Mat right = cv::imread("/content/scene1.row3.col3.ppm", cv::IMREAD_GRAYSCALE);

    if (left.empty() || right.empty()) {
        std::cerr << "HATA: .ppm dosyalari bulunamadi!" << std::endl;
        return 1;
    }

    int maxDisparity = 64;
    int blockSize = 7;

    struct TestCase {
        std::string name;
        BlockMetricFunc fn;
        bool higherIsBetter;
    };

    std::vector<TestCase> tests = {
        {"SAD (Min Cost)",      &metricSAD,  false},
        {"SSD (Min Cost)",      &metricSSD,  false},
        {"ZNCC (Max Sim.)",     &metricZNCC, true}
    };

    std::vector<cv::Mat> panels;
    for (const auto& t : tests) {
        int64 t0 = cv::getTickCount();
        cv::Mat disp = computeDisparityWithMetric(left, right, t.fn, t.higherIsBetter,
                                                  maxDisparity, blockSize);
        double ms = (cv::getTickCount() - t0) / cv::getTickFrequency() * 1000.0;
        std::cout << t.name << " suresi: " << ms << " ms" << std::endl;
        panels.push_back(colorizeDisparity(disp, t.name));
    }

    cv::Mat comparison;
    cv::hconcat(panels, comparison);
    cv::imwrite("/content/metrics_comparison.png", comparison);
    std::cout << "TAMAM: /content/metrics_comparison.png olusturuldu." << std::endl;
    return 0;
}




%%bash
cd /content
[ -f scene1.row3.col1.ppm ] || unzip -o scene1.row3.col1.ppm.zip
[ -f scene1.row3.col3.ppm ] || unzip -o scene1.row3.col3.ppm.zip

if ! pkg-config --exists opencv4 2>/dev/null; then
    apt-get update -qq && apt-get install -y -qq libopencv-dev
fi

g++ -O3 -std=c++17 /content/stereo_metrics.cpp -o /content/stereo_metrics $(pkg-config --cflags --libs opencv4)
/content/stereo_metrics




import cv2
from matplotlib import pyplot as plt

img = cv2.imread("/content/metrics_comparison.png")
assert img is not None, "metrics_comparison.png olusmamis; onceki hucreyi kontrol edin."

plt.figure(figsize=(16, 5))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()                                                                            
