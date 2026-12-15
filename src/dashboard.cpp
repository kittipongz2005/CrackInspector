#include "dashboard.hpp"

#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <iomanip>

namespace crack {

namespace {

void drawPanel(cv::Mat& canvas,
               const cv::Mat& src,
               const cv::Rect& dstRect,
               const std::string& caption) {
    cv::rectangle(canvas,
                  cv::Rect(dstRect.x - 2, dstRect.y - 2, dstRect.width + 4, dstRect.height + 4),
                  cv::Scalar(200, 200, 200), 1);

    if (src.empty()) {
        cv::rectangle(canvas, dstRect, cv::Scalar(60, 60, 60), cv::FILLED);
        cv::putText(canvas, "N/A",
                    cv::Point(dstRect.x + dstRect.width / 2 - 20, dstRect.y + dstRect.height / 2 + 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(160, 160, 160), 1);
    } else {
        cv::Mat resized;
        cv::resize(src, resized, dstRect.size());
        if (resized.channels() == 1) {
            cv::cvtColor(resized, resized, cv::COLOR_GRAY2BGR);
        } else if (resized.channels() == 4) {
            cv::cvtColor(resized, resized, cv::COLOR_BGRA2BGR);
        }
        resized.copyTo(canvas(dstRect));
    }

    cv::putText(canvas, caption,
                cv::Point(dstRect.x, dstRect.y + dstRect.height + 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
}

} // namespace

InspectionVerdict evaluateVerdict(const DetectionResult& det,
                                  const PredictionResult& pred,
                                  const DetectorConfig& cfg,
                                  DecisionMode mode) {
    InspectionVerdict v;
    v.seamWidth = det.seamWidth;
    v.widthNormal = det.ok && isSeamWidthNormal(det.seamWidth, cfg);
    v.hasAiResult = pred.ok;
    v.predictedClass = pred.classId;
    v.aiConfidence = pred.confidence;
    v.aiNormal = pred.ok && (pred.classId == 1);

    switch (mode) {
    case DecisionMode::WidthOnly:
        v.isNormal = v.widthNormal;
        break;
    case DecisionMode::AiOnly:
        v.isNormal = v.hasAiResult ? v.aiNormal : v.widthNormal;
        break;
    case DecisionMode::Hybrid:
    default:
        v.isNormal = v.hasAiResult ? (v.widthNormal && v.aiNormal) : v.widthNormal;
        break;
    }

    std::ostringstream title;
    if (v.isNormal) {
        title << "Normal (w=" << v.seamWidth << ")";
    } else {
        title << "Crack Found (w=" << v.seamWidth << ")";
    }
    v.label = title.str();

    std::ostringstream detail;
    detail << "Width: " << (v.widthNormal ? "OK" : "CRACK")
           << " [" << cfg.minSeamWidth << "-" << cfg.maxSeamWidth << ", w=" << v.seamWidth << "]  |  ";
    if (v.hasAiResult) {
        detail << "AI: " << (v.aiNormal ? "No Crack (Class 1)" : "Crack (Class 0)")
               << " (conf=" << std::fixed << std::setprecision(2) << v.aiConfidence << ")";
    } else {
        detail << "AI: N/A";
    }
    detail << "  |  Rot: " << (det.rotationSteps * 90) << " deg";
    v.details = detail.str();
    return v;
}

cv::Mat renderDashboard(const DetectionResult& det, const InspectionVerdict& verdict) {
    constexpr int kWidth = 1100;
    constexpr int kHeight = 620;

    cv::Mat canvas(kHeight, kWidth, CV_8UC3, cv::Scalar(40, 40, 40));

    // Top status banner.
    const cv::Scalar statusColor = verdict.isNormal
        ? cv::Scalar(0, 180, 0)
        : cv::Scalar(0, 0, 200);
    cv::rectangle(canvas, cv::Point(0, 0), cv::Point(kWidth, 80), statusColor, cv::FILLED);

    int baseline = 0;
    const cv::Size textSize = cv::getTextSize(
        verdict.label, cv::FONT_HERSHEY_DUPLEX, 1.9, 3, &baseline);
    const cv::Point textOrg((kWidth - textSize.width) / 2, (80 + textSize.height) / 2);
    cv::putText(canvas, verdict.label, textOrg,
                cv::FONT_HERSHEY_DUPLEX, 1.9, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);

    // Sub-banner showing width rule, AI result, and rotation info.
    cv::rectangle(canvas, cv::Point(0, 80), cv::Point(kWidth, 118), cv::Scalar(55, 55, 55), cv::FILLED);
    cv::putText(canvas, verdict.details, cv::Point(30, 106),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(230, 230, 230), 1, cv::LINE_AA);

    // Four visual panels for raw input, cropped object, ROI, and edge strip.
    drawPanel(canvas, det.inputImage, cv::Rect(30, 145, 500, 400), "Input View (Raw)");
    drawPanel(canvas, det.croppedCircle, cv::Rect(560, 145, 400, 220), "Cropped Detect Ref");
    drawPanel(canvas, det.roiImage, cv::Rect(560, 445, 400, 100), "Surface Analysis (ROI)");
    drawPanel(canvas, det.edgeStripVert, cv::Rect(980, 145, 80, 400), "Edge Strip");

    return canvas;
}

} // namespace crack
