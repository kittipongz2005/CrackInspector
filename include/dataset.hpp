#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace crack {

struct FeatureConfig {
    int width = 120;
    int height = 40;
};

struct DatasetSample {
    std::string imagePath;
    int label = 0; // 0 = Crack/Bad, 1 = Normal/Good
};

// Converts an image (BGR/BGRA/Gray) to single-channel grayscale CV_8UC1.
cv::Mat toGrayscale8U(const cv::Mat& image);

// Extracts a normalized vertical projection profile of length cfg.width (default 120).
// Always resizes to (cfg.width x cfg.height) first to avoid buffer overflows.
cv::Mat extractVerticalProjectionFeature(const cv::Mat& image, const FeatureConfig& cfg = {});

// Generates augmented grayscale samples (resize, shifts, rotations, Gaussian noise, blurs).
// Fixes the LprGenerate bug where the original un-noised image was saved instead of the noisy result.
std::vector<cv::Mat> generateAugmentedImages(const cv::Mat& image,
                                             const FeatureConfig& cfg = {},
                                             unsigned int seed = 42);

// Writes augmented samples from an input image into outputDir with the given filename prefix.
int saveAugmentedImages(const cv::Mat& image,
                        const std::string& outputDir,
                        const std::string& prefix,
                        const FeatureConfig& cfg = {},
                        unsigned int seed = 42);

// Lists image files (.jpg/.jpeg/.png/.bmp) inside a directory, sorted alphabetically.
std::vector<std::string> listImagesInDir(const std::string& dirPath);

// Builds an (N x cfg.width) float feature matrix and (N x numClasses) one-hot response matrix.
bool buildFeatureMatrices(const std::vector<cv::Mat>& images,
                          const std::vector<int>& labels,
                          int numClasses,
                          cv::Mat& outFeatures,
                          cv::Mat& outResponses,
                          const FeatureConfig& cfg = {});

// Exports feature/response matrices as CSV files compatible with Lab 3 (in.txt / out.txt).
bool saveMatricesToCsv(const cv::Mat& features,
                       const cv::Mat& responses,
                       const std::string& featuresPath,
                       const std::string& responsesPath);

} // namespace crack
