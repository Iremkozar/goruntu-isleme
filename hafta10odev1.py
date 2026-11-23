import zipfile
import cv2
import numpy as np
from matplotlib import pyplot as plt

def load_ppm(zip_name, inner_name):
    with zipfile.ZipFile(zip_name, "r") as z:
        buf = np.frombuffer(z.read(inner_name), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

left = load_ppm("/content/scene1.row3.col1.ppm.zip", "scene1.row3.col1.ppm")
right = load_ppm("/content/scene1.row3.col3.ppm.zip", "scene1.row3.col3.ppm")

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64,
    blockSize=5,
    P1=8 * 5 * 5,
    P2=32 * 5 * 5,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
)

disp = stereo.compute(left, right).astype(np.float32) / 16.0
disp_norm = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
disp_color = cv2.applyColorMap(disp_norm, cv2.COLORMAP_JET)

plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(disp_color, cv2.COLOR_BGR2RGB))
plt.title("Fark Haritasi (Disparity Map)")
plt.axis("off")
plt.show()



%%bash
cd /content
unzip -o scene1.row3.col1.ppm.zip
unzip -o scene1.row3.col3.ppm.zip
apt-get update -qq && apt-get install -y -qq libopencv-dev

cat << 'EOF' > main.cpp
#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>

int main() {
    cv::Mat left = cv::imread("/content/scene1.row3.col1.ppm", cv::IMREAD_GRAYSCALE);
    cv::Mat right = cv::imread("/content/scene1.row3.col3.ppm", cv::IMREAD_GRAYSCALE);

    if (left.empty() || right.empty()) {
        std::cerr << "HATA: .ppm dosyalari acilamadi!" << std::endl;
        return 1;
    }

    int numDisparities = 64;
    int blockSize = 5;

    cv::Ptr<cv::StereoSGBM> stereo = cv::StereoSGBM::create(
        0, numDisparities, blockSize,
        8 * blockSize * blockSize,
        32 * blockSize * blockSize,
        1, 63, 10, 100, 32
    );

    cv::Mat disparity16S, disparity8U, disparityColor;
    stereo->compute(left, right, disparity16S);
    cv::normalize(disparity16S, disparity8U, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(disparity8U, disparityColor, cv::COLORMAP_JET);

    cv::imwrite("/content/disparity_color.png", disparityColor);
    std::cout << "TAMAM: disparity_color.png olusturuldu." << std::endl;
    return 0;
}
EOF

g++ -std=c++17 main.cpp -o main $(pkg-config --cflags --libs opencv4)
./main



import cv2
from matplotlib import pyplot as plt

img = cv2.imread("/content/disparity_color.png")
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
