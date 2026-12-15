#include "dataset.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace crack {

namespace {

cv::Mat applyHorizontalShearShift(const cv::Mat& src, int txLeft, int txRight) {
    cv::Point2f srcTri[3];
    cv::Point2f dstTri[3];

    srcTri[0] = cv::Point2f(static_cast<float>(txLeft), 0.0f);
    srcTri[1] = cv::Point2f(static_cast<float>(src.cols - 1 + txRight), 0.0f);
    srcTri[2] = cv::Point2f(static_cast<float>(txLeft), static_cast<float>(src.rows - 1));

    dstTri[0] = cv::Point2f(0.0f, 0.0f);
    dstTri[1] = cv::Point2f(static_cast<float>(src.cols - 1), 0.0f);
    dstTri[2] = cv::Point2f(0.0f, static_cast<float>(src.rows - 1));

    const cv::Mat warpMat = cv::getAffineTransform(srcTri, dstTri);
    cv::Mat dst = cv::Mat::zeros(src.size(), src.type());
    cv::warpAffine(src, dst, warpMat, dst.size());
    return dst;
}

cv::Mat applyRotation(const cv::Mat& src, double angleDeg) {
    const cv::Point2f center(static_cast<float>(src.cols) * 0.5f,
                             static_cast<float>(src.rows) * 0.5f);
    const cv::Mat rotMat = cv::getRotationMatrix2D(center, angleDeg, 1.0);
    cv::Mat dst;
    cv::warpAffine(src, dst, rotMat, src.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    return dst;
}

void appendNoiseAndBlurVariants(const cv::Mat& base8u,
                                std::vector<cv::Mat>& out,
                                cv::RNG& rng) {
    out.push_back(base8u.clone());

    cv::Mat baseNorm;
    cv::normalize(base8u, baseNorm, 0.0, 1.0, cv::NORM_MINMAX, CV_64F);

    for (int i = 1; i <= 3; ++i) {
        cv::Mat noise(base8u.size(), CV_64F);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, 0.05 + static_cast<double>(i) * 0.04);

        cv::Mat noisy = baseNorm + noise;
        cv::max(noisy, 0.0, noisy);
        cv::min(noisy, 1.0, noisy);

        cv::Mat noisy8u;
        noisy.convertTo(noisy8u, CV_8UC1, 255.0);
        out.push_back(noisy8u.clone());

        cv::Mat blurred = noisy8u.clone();
        for (int ksize = 3; ksize <= 7; ksize += 4) {
            cv::GaussianBlur(blurred, blurred, cv::Size(ksize, ksize), 0.0, 0.0);
            out.push_back(blurred.clone());
        }
    }
}

bool isImageExtension(const fs::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

} // namespace

cv::Mat toGrayscale8U(const cv::Mat& image) {
    if (image.empty()) {
        return {};
    }

    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = image.clone();
    }

    if (gray.depth() != CV_8U) {
        cv::Mat gray8u;
        gray.convertTo(gray8u, CV_8UC1);
        return gray8u;
    }
    return gray;
}

cv::Mat extractVerticalProjectionFeature(const cv::Mat& image, const FeatureConfig& cfg) {
    cv::Mat gray = toGrayscale8U(image);
    if (gray.empty() || cfg.width <= 0 || cfg.height <= 0) {
        return {};
    }

    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(cfg.width, cfg.height));

    std::vector<float> colSums(static_cast<size_t>(cfg.width), 0.0f);
    float maxVal = 0.0f;

    for (int x = 0; x < resized.cols; ++x) {
        float sum = 0.0f;
        for (int y = 0; y < resized.rows; ++y) {
            sum += static_cast<float>(resized.at<uchar>(y, x));
        }
        colSums[static_cast<size_t>(x)] = sum;
        if (sum > maxVal) {
            maxVal = sum;
        }
    }

    cv::Mat feature(1, cfg.width, CV_32F, cv::Scalar(0.0f));
    if (maxVal > 0.0f) {
        for (int x = 0; x < cfg.width; ++x) {
            feature.at<float>(0, x) = colSums[static_cast<size_t>(x)] / maxVal;
        }
    }
    return feature;
}

std::vector<cv::Mat> generateAugmentedImages(const cv::Mat& image,
                                             const FeatureConfig& cfg,
                                             unsigned int seed) {
    std::vector<cv::Mat> augmented;
    cv::Mat gray = toGrayscale8U(image);
    if (gray.empty() || cfg.width <= 0 || cfg.height <= 0) {
        return augmented;
    }

    cv::Mat base;
    cv::resize(gray, base, cv::Size(cfg.width, cfg.height));

    // Geometric variants (identity, horizontal shifts, small rotations).
    const std::vector<cv::Mat> variants = {
        base,
        applyHorizontalShearShift(base, 0, -10),
        applyHorizontalShearShift(base, 0, -20),
        applyHorizontalShearShift(base, 10, 0),
        applyHorizontalShearShift(base, 20, 0),
        applyRotation(base, -5.0),
        applyRotation(base, 5.0),
    };

    cv::RNG rng(seed);
    augmented.reserve(variants.size() * 10);
    for (const auto& variant : variants) {
        appendNoiseAndBlurVariants(variant, augmented, rng);
    }
    return augmented;
}

int saveAugmentedImages(const cv::Mat& image,
                        const std::string& outputDir,
                        const std::string& prefix,
                        const FeatureConfig& cfg,
                        unsigned int seed) {
    const auto images = generateAugmentedImages(image, cfg, seed);
    if (images.empty()) {
        return 0;
    }

    fs::create_directories(outputDir);
    int saved = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        const fs::path outPath = fs::path(outputDir) / (prefix + "_" + std::to_string(i) + ".jpg");
        if (cv::imwrite(outPath.string(), images[i])) {
            ++saved;
        }
    }
    return saved;
}

std::vector<std::string> listImagesInDir(const std::string& dirPath) {
    std::vector<std::string> files;
    if (!fs::exists(dirPath) || !fs::is_directory(dirPath)) {
        return files;
    }

    for (const auto& entry : fs::directory_iterator(dirPath)) {
        if (entry.is_regular_file() && isImageExtension(entry.path())) {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

bool buildFeatureMatrices(const std::vector<cv::Mat>& images,
                          const std::vector<int>& labels,
                          int numClasses,
                          cv::Mat& outFeatures,
                          cv::Mat& outResponses,
                          const FeatureConfig& cfg) {
    if (images.empty() || images.size() != labels.size() || numClasses <= 0) {
        return false;
    }

    const int numSamples = static_cast<int>(images.size());
    outFeatures = cv::Mat::zeros(numSamples, cfg.width, CV_32F);
    outResponses = cv::Mat::zeros(numSamples, numClasses, CV_32F);

    for (int i = 0; i < numSamples; ++i) {
        const int label = labels[static_cast<size_t>(i)];
        if (label < 0 || label >= numClasses) {
            return false;
        }

        const cv::Mat feat = extractVerticalProjectionFeature(images[static_cast<size_t>(i)], cfg);
        if (feat.empty()) {
            return false;
        }

        feat.copyTo(outFeatures.row(i));
        outResponses.at<float>(i, label) = 1.0f;
    }
    return true;
}

bool saveMatricesToCsv(const cv::Mat& features,
                       const cv::Mat& responses,
                       const std::string& featuresPath,
                       const std::string& responsesPath) {
    if (features.empty() || responses.empty() || features.rows != responses.rows) {
        return false;
    }

    std::ofstream featFile(featuresPath);
    std::ofstream respFile(responsesPath);
    if (!featFile.is_open() || !respFile.is_open()) {
        return false;
    }

    featFile << std::fixed << std::setprecision(6);
    for (int r = 0; r < features.rows; ++r) {
        for (int c = 0; c < features.cols; ++c) {
            featFile << features.at<float>(r, c);
            if (c + 1 < features.cols) {
                featFile << ",";
            }
        }
        featFile << "\n";

        for (int c = 0; c < responses.cols; ++c) {
            respFile << static_cast<int>(responses.at<float>(r, c));
            if (c + 1 < responses.cols) {
                respFile << ",";
            }
        }
        respFile << "\n";
    }
    return true;
}

} // namespace crack
