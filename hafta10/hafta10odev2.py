%%writefile /content/custom_bm.cpp
#include <iostream>
#include <limits>
#include <cmath>
#include <opencv2/opencv.hpp>

// Ham ve gurultulu SAD blok eslestirme (filtrelemesiz, kucuk blok)
cv::Mat computeNoisyDisparityBM(const cv::Mat& left, const cv::Mat& right,
                                int maxDisparity = 48, int blockSize = 3) {
    CV_Assert(!left.empty() && !right.empty());
    CV_Assert(left.type() == CV_8UC1 && right.type() == CV_8UC1);
    CV_Assert(left.size() == right.size());
    CV_Assert(blockSize % 2 == 1 && blockSize >= 1);

    int rows = left.rows;
    int cols = left.cols;
    int half = blockSize / 2;

    cv::Mat disparity = cv::Mat::zeros(rows, cols, CV_32F);

    for (int y = 0; y < rows; ++y) {
        float* dispRow = disparity.ptr<float>(y);

        for (int x = 0; x < cols; ++x) {
            long long bestCost = std::numeric_limits<long long>::max();
            int bestDisp = 0;

            int upperD = std::min(maxDisparity, x);
            for (int d = 0; d <= upperD; ++d) {
                int xRight = x - d;
                long long sad = 0;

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

                // Esit maliyetlerde son degeri (veya daha buyuk kaymayi) almak gurultuyu artirir
                if (sad <= bestCost) {
                    bestCost = sad;
                    bestDisp = d;
                }
            }

            dispRow[x] = static_cast<float>(bestDisp);
        }
    }

    return disparity;
}

cv::Mat makeLabeledPanel(const cv::Mat& img, const std::string& label, int targetH) {
    double scale = static_cast<double>(targetH) / img.rows;
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(), scale, scale, cv::INTER_NEAREST);

    if (resized.channels() == 1) {
        cv::cvtColor(resized, resized, cv::COLOR_GRAY2BGR);
    }

    int barH = 32;
    cv::Mat canvas(targetH + barH, resized.cols, CV_8UC3, cv::Scalar(25, 25, 25));
    resized.copyTo(canvas(cv::Rect(0, barH, resized.cols, targetH)));

    cv::putText(canvas, label, cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
    return canvas;
}

int main() {
    cv::Mat leftColor = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_COLOR);
    cv::Mat rightColor = cv::imread("/content/scene1.row3.col3.ppm", cv::IMREAD_COLOR);
    cv::Mat leftGray = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_GRAYSCALE);
    cv::Mat rightGray = cv::imread("/content/scene1.row3.col3.ppm", cv::IMREAD_GRAYSCALE);

    if (leftGray.empty() || rightGray.empty()) {
        std::cerr << "HATA: .ppm dosyalari bulunamadi!" << std::endl;
        return 1;
    }

    // Gurultuyu artirmak icin kucuk blok ve dar/keskin kayma araligi
    int maxDisparity = 48;
    int blockSize = 3;

    cv::Mat dispFloat = computeNoisyDisparityBM(leftGray, rightGray, maxDisparity, blockSize);

    cv::Mat disp8U, dispColor;
    cv::normalize(dispFloat, disp8U, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(disp8U, dispColor, cv::COLORMAP_JET);

    int targetH = 260;
    cv::Mat p1 = makeLabeledPanel(leftColor, "Sol (col1)", targetH);
    cv::Mat p2 = makeLabeledPanel(rightColor, "Sag (col3)", targetH);
    cv::Mat p3 = makeLabeledPanel(dispColor, "Manuel Blok Eslestirme - SAD (JET)", targetH);

    cv::Mat combined;
    cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, combined);

    cv::imwrite("/content/noisy_triptych.png", combined);
    std::cout << "TAMAM: /content/noisy_triptych.png olusturuldu." << std::endl;
    return 0;
}



%%bash
cd /content
[ -f scene1.row3.col1.ppm ] || unzip -o scene1.row3.col1.ppm.zip
[ -f scene1.row3.col3.ppm ] || unzip -o scene1.row3.col3.ppm.zip

if ! pkg-config --exists opencv4 2>/dev/null; then
    apt-get update -qq && apt-get install -y -qq libopencv-dev
fi

g++ -O3 -std=c++17 /content/custom_bm.cpp -o /content/custom_bm $(pkg-config --cflags --libs opencv4)
/content/custom_bm




import cv2
from matplotlib import pyplot as plt

img = cv2.imread("/content/noisy_triptych.png")
assert img is not None, "noisy_triptych.png olusmamis; onceki hucreyi kontrol edin."

plt.figure(figsize=(15, 5))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
