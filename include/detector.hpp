#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace crack {

struct DetectorConfig {
    int blurKernelSize = 5;
    double sobelThreshold = 30.0;
    double minContourArea = 1000.0;
    double maxHuMoment0 = 0.25;
    int edgeStripWidth = 50;
    int histThreshold = 5000;
    int maxRotations = 4;
    int minSeamWidth = 45;
    int maxSeamWidth = 57;
};

struct DetectionResult {
    bool ok = false;
    bool edgeFound = false;
    bool usedFallback = false;
    std::string errorMessage;

    cv::Mat inputImage;
    cv::Mat grayImage;
    cv::Mat sobelGrad;
    cv::Mat edgeMask;
    cv::Mat croppedCircle;
    cv::Mat polarImage;
    cv::Mat edgeStrip;      // Horizontal edge strip used for histogram projection
    cv::Mat edgeStripVert;  // Vertical orientation for dashboard display
    cv::Mat roiImage;       // Cropped seam/crack ROI between xLeft and xRight

    cv::Rect boundingBox;
    std::vector<int> histogram;
    std::vector<int> histogramBinary;

    int rotationSteps = 0;
    int xLeft = 0;
    int xRight = 0;
    int seamWidth = 0;
};

// Checks whether a contour resembles a large circular object.
bool isCircularContour(const std::vector<cv::Point>& contour, const DetectorConfig& cfg);

// Extracts the largest circular object, unwraps its outer rim using linearPolar,
// rotates up to maxRotations times to align the gap, and crops the ROI strip.
DetectionResult extractSeamROI(const cv::Mat& inputBgr, const DetectorConfig& cfg = {});

// Evaluates the rule-based seam width check.
bool isSeamWidthNormal(int seamWidth, const DetectorConfig& cfg = {});

} // namespace crack
