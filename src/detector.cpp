#include "detector.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace crack {

bool isCircularContour(const std::vector<cv::Point>& contour, const DetectorConfig& cfg) {
    const double area = cv::contourArea(contour);
    if (area < cfg.minContourArea) {
        return false;
    }

    const cv::Moments mu = cv::moments(contour);
    double hu[7] = {};
    cv::HuMoments(mu, hu);
    return hu[0] < cfg.maxHuMoment0;
}

bool isSeamWidthNormal(int seamWidth, const DetectorConfig& cfg) {
    if (seamWidth == 0) {
        return true;
    }
    return seamWidth >= cfg.minSeamWidth && seamWidth <= cfg.maxSeamWidth;
}

DetectionResult extractSeamROI(const cv::Mat& inputBgr, const DetectorConfig& cfg) {
    DetectionResult res;
    if (inputBgr.empty()) {
        res.errorMessage = "Input image is empty.";
        return res;
    }

    res.inputImage = inputBgr.clone();

    // 1. Pre-processing: Gaussian blur + grayscale conversion.
    cv::Mat blurred;
    const int ksize = (cfg.blurKernelSize % 2 == 1 && cfg.blurKernelSize > 0) ? cfg.blurKernelSize : 5;
    cv::GaussianBlur(inputBgr, blurred, cv::Size(ksize, ksize), 0, 0);

    if (blurred.channels() == 3) {
        cv::cvtColor(blurred, res.grayImage, cv::COLOR_BGR2GRAY);
    } else if (blurred.channels() == 4) {
        cv::cvtColor(blurred, res.grayImage, cv::COLOR_BGRA2GRAY);
    } else {
        res.grayImage = blurred.clone();
    }

    // 2. Sobel edge magnitude approximation.
    cv::Mat gradX, gradY, absGradX, absGradY, grad;
    cv::Sobel(res.grayImage, gradX, CV_16S, 1, 0, 3, 1, 0, cv::BORDER_DEFAULT);
    cv::convertScaleAbs(gradX, absGradX);
    cv::Sobel(res.grayImage, gradY, CV_16S, 0, 1, 3, 1, 0, cv::BORDER_DEFAULT);
    cv::convertScaleAbs(gradY, absGradY);
    cv::addWeighted(absGradX, 0.5, absGradY, 0.5, 0, grad);
    res.sobelGrad = grad.clone();

    cv::threshold(grad, res.edgeMask, cfg.sobelThreshold, 255, cv::THRESH_BINARY_INV);

    // 3. Find circular contours and pick the largest valid one.
    auto findLargestCircleRect = [&](const cv::Mat& mask, cv::Rect& outRect) -> bool {
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(mask, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

        double maxArea = 0.0;
        bool found = false;
        const cv::Rect imageBounds(0, 0, res.grayImage.cols, res.grayImage.rows);

        for (const auto& contour : contours) {
            std::vector<cv::Point> poly;
            cv::approxPolyDP(contour, poly, 1.0, true);
            if (poly.size() <= 5) {
                continue;
            }
            if (!isCircularContour(poly, cfg)) {
                continue;
            }

            const double area = cv::contourArea(poly);
            if (area > maxArea) {
                maxArea = area;
                outRect = cv::boundingRect(poly) & imageBounds;
                found = (outRect.width > 0 && outRect.height > 0);
            }
        }
        return found;
    };

    cv::Rect bestRect;
    bool foundContour = findLargestCircleRect(res.edgeMask, bestRect);
    if (!foundContour) {
        // Fallback: bridge 1-2 px gaps in dark Sobel edges (edgeMask is black-on-white).
        cv::Mat closedMask;
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::erode(res.edgeMask, closedMask, kernel, cv::Point(-1, -1), 1);
        foundContour = findLargestCircleRect(closedMask, bestRect);
        if (foundContour) {
            res.usedFallback = true;
            res.edgeMask = std::move(closedMask);
        }
    }

    if (!foundContour) {
        res.errorMessage = "No valid circular contour found.";
        return res;
    }

    res.boundingBox = bestRect;
    res.croppedCircle = res.grayImage(bestRect).clone();

    // 4. Polar unwrapping loop with bounded rotations.
    cv::Mat candidate = res.croppedCircle.clone();
    const int maxSteps = std::max(1, cfg.maxRotations);

    for (int step = 0; step < maxSteps; ++step) {
        cv::Mat polar;
        const cv::Point2f center(static_cast<float>(candidate.cols) * 0.5f,
                                 static_cast<float>(candidate.rows) * 0.5f);
        const double maxRadius = static_cast<double>(std::min(candidate.cols, candidate.rows)) * 0.5;
        // Use warpPolar with WARP_FILL_OUTLIERS instead of deprecated linearPolar so
        // out-of-bounds pixels are deterministically filled with 0.
        cv::warpPolar(candidate, polar, candidate.size(), center, maxRadius,
                      cv::INTER_LINEAR | cv::WARP_POLAR_LINEAR | cv::WARP_FILL_OUTLIERS);

        const int stripW = std::min(cfg.edgeStripWidth, polar.cols);
        if (stripW <= 0 || polar.rows <= 0) {
            res.errorMessage = "Polar unwrapped image has invalid dimensions.";
            return res;
        }

        cv::Mat edgeStrip = polar(cv::Rect(polar.cols - stripW, 0, stripW, polar.rows)).clone();
        cv::rotate(edgeStrip, edgeStrip, cv::ROTATE_90_COUNTERCLOCKWISE);

        // 5. Vertical projection profile using dynamic vectors (fixes fixed hist[1000]).
        std::vector<int> hist(static_cast<size_t>(edgeStrip.cols), 0);
        std::vector<int> histBin(static_cast<size_t>(edgeStrip.cols), 0);

        for (int x = 0; x < edgeStrip.cols; ++x) {
            int sum = 0;
            for (int y = 0; y < edgeStrip.rows; ++y) {
                sum += static_cast<int>(edgeStrip.at<uchar>(y, x));
            }
            hist[static_cast<size_t>(x)] = sum;
            histBin[static_cast<size_t>(x)] = (sum > cfg.histThreshold) ? 100 : 0;
        }

        int xLeft = 0;
        for (int x = 0; x < edgeStrip.cols; ++x) {
            if (histBin[static_cast<size_t>(x)] == 0) {
                xLeft = x;
                break;
            }
        }

        int xRight = edgeStrip.cols - 1;
        for (int x = edgeStrip.cols - 1; x >= 0; --x) {
            if (histBin[static_cast<size_t>(x)] == 0) {
                xRight = x;
                break;
            }
        }

        // Save the latest attempt so callers still have visuals if all rotations fail.
        res.croppedCircle = candidate.clone();
        res.polarImage = std::move(polar);
        res.edgeStrip = std::move(edgeStrip);
        cv::rotate(res.edgeStrip, res.edgeStripVert, cv::ROTATE_90_CLOCKWISE);
        res.histogram = std::move(hist);
        res.histogramBinary = std::move(histBin);
        res.rotationSteps = step;
        res.xLeft = xLeft;
        res.xRight = xRight;

        if (xLeft > 0 && xRight > xLeft) {
            const int width = xRight - xLeft;
            res.roiImage = res.edgeStrip(cv::Rect(xLeft, 0, width, res.edgeStrip.rows)).clone();
            res.seamWidth = width;
            res.edgeFound = true;
            res.ok = true;
            return res;
        }

        if (step + 1 < maxSteps) {
            cv::rotate(candidate, candidate, cv::ROTATE_90_COUNTERCLOCKWISE);
        }
    }

    // Fallback: circular object was found, but gap boundaries were not cleanly detected.
    res.roiImage = res.edgeStrip.clone();
    res.seamWidth = 0;
    res.edgeFound = false;
    res.ok = true;
    return res;
}

} // namespace crack
