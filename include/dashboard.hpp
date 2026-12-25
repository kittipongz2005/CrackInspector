#pragma once

#include "classifier.hpp"
#include "detector.hpp"

#include <opencv2/core.hpp>
#include <string>

namespace crack {

enum class DecisionMode {
    Hybrid,
    WidthOnly,
    AiOnly
};

struct InspectionVerdict {
    bool isNormal = false;
    bool widthNormal = false;
    bool hasAiResult = false;
    bool aiNormal = false;
    int seamWidth = 0;
    int predictedClass = -1;
    float aiConfidence = 0.0f;
    std::string label;
    std::string details;
};

// Combines rule-based width inspection and ANN_MLP prediction.
// Class convention: 0 = Crack/Bad, 1 = Normal/Good.
InspectionVerdict evaluateVerdict(const DetectionResult& det,
                                  const PredictionResult& pred,
                                  const DetectorConfig& cfg = {},
                                  DecisionMode mode = DecisionMode::Hybrid);

// Renders the 1100x620 Result Dashboard image.
cv::Mat renderDashboard(const DetectionResult& det,
                        const InspectionVerdict& verdict);

// Renders and saves individual pipeline step visuals & projection histogram charts
// into outDir (01_input_bbox.png .. 07_histogram2_120bin.png).
bool saveStepVisuals(const DetectionResult& det,
                     const cv::Mat& feature120,
                     const InspectionVerdict& verdict,
                     const DetectorConfig& cfg,
                     const std::string& outDir);

// Renders an overlaid 120-bin normalized histogram comparison chart (Normal vs Crack).
cv::Mat renderFeatureComparison(const cv::Mat& normalFeat120,
                                const cv::Mat& crackFeat120,
                                const std::string& normalLabel,
                                const std::string& crackLabel);

} // namespace crack
