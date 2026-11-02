%%writefile task5_frequency_filter.cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <complex>

// 1. İleri DFT Fonksiyonu (Kompleks sonuç döndüren versiyon)
std::vector<std::complex<double>> computeDFT(const std::vector<double>& input) {
    int N = input.size();
    std::vector<std::complex<double>> X(N);
    for (int k = 0; k < N; ++k) {
        std::complex<double> sum(0.0, 0.0);
        for (int n = 0; n < N; ++n) {
            double angle = 2.0 * M_PI * k * n / N;
            std::complex<double> w(std::cos(angle), -std::sin(angle));
            sum += input[n] * w;
        }
        X[k] = sum;
    }
    return X;
}

// 2. Ters DFT (IDFT) Fonksiyonu
std::vector<double> computeIDFT(const std::vector<std::complex<double>>& X) {
    int N = X.size();
    std::vector<double> x(N);
    for (int n = 0; n < N; ++n) {
        std::complex<double> sum(0.0, 0.0);
        for (int k = 0; k < N; ++k) {
            double angle = 2.0 * M_PI * k * n / N;
            std::complex<double> w(std::cos(angle), std::sin(angle));
            sum += X[k] * w;
        }
        x[n] = sum.real() / N;
    }
    return x;
}

// 3. Frekans Eşik Filtresi (Threshold Filter)
std::vector<std::complex<double>> applyFrequencyThreshold(const std::vector<std::complex<double>>& X, double threshold) {
    int N = X.size();
    std::vector<std::complex<double>> filtered_X = X;
    for (int k = 0; k < N; ++k) {
        double magnitude = std::abs(X[k]) / N;
        if (magnitude < threshold) {
            filtered_X[k] = std::complex<double>(0.0, 0.0); // Eşik altındakileri sıfırla
        }
    }
    return filtered_X;
}

int main() {
    int N = 256; // Test için boyut
    std::vector<double> signal(N);
    double duration = 1.0;

    // 50 Hz sinyal üretimi
    for (int i = 0; i < N; ++i) {
        double t = i * (duration / N);
        signal[i] = 12.0 * std::sin(2.0 * M_PI * 50.0 * t);
    }

    auto dft_res = computeDFT(signal);
    auto filtered_dft = applyFrequencyThreshold(dft_res, 1.0); // Örn: Genliği 1.0 altındakileri filtrele
    auto reconstructed_signal = computeIDFT(filtered_dft);

    std::cout << "Frekans filtresi basariyla uygulandi ve sinyal yeniden uretildi." << std::endl;
    return 0;
}
