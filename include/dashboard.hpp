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

// Combines rule-based width inspection (Lab 4) and ANN_MLP prediction (Lab 3/4).
// Class convention: 0 = Crack/Bad, 1 = Normal/Good.
InspectionVerdict evaluateVerdict(const DetectionResult& det,
                                  const PredictionResult& pred,
                                  const DetectorConfig& cfg = {},
                                  DecisionMode mode = DecisionMode::Hybrid);

// Renders the 1100x620 Result Dashboard image modeled after Lab 4.
cv::Mat renderDashboard(const DetectionResult& det,
                        const InspectionVerdict& verdict);

} // namespace crack
