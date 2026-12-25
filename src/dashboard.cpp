#include "dashboard.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>

namespace fs = std::filesystem;

namespace crack {

namespace {

cv::Mat ensureBgr(const cv::Mat& src) {
    if (src.empty()) {
        return {};
    }
    if (src.channels() == 3) {
        return src.clone();
    }
    cv::Mat out;
    if (src.channels() == 4) {
        cv::cvtColor(src, out, cv::COLOR_BGRA2BGR);
    } else {
        cv::cvtColor(src, out, cv::COLOR_GRAY2BGR);
    }
    return out;
}

cv::Mat resizeKeepAspect(const cv::Mat& src, int maxW, int maxH) {
    if (src.empty() || maxW <= 0 || maxH <= 0) {
        return {};
    }
    const double sx = static_cast<double>(maxW) / static_cast<double>(src.cols);
    const double sy = static_cast<double>(maxH) / static_cast<double>(src.rows);
    const double scale = std::min(sx, sy);
    const int newW = std::max(1, static_cast<int>(std::lround(static_cast<double>(src.cols) * scale)));
    const int newH = std::max(1, static_cast<int>(std::lround(static_cast<double>(src.rows) * scale)));
    cv::Mat dst;
    cv::resize(ensureBgr(src), dst, cv::Size(newW, newH), 0.0, 0.0,
               scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
    return dst;
}

cv::Mat makeStepCard(const std::string& title,
                     const std::string& subtitle,
                     const cv::Mat& bodyContent,
                     const cv::Scalar& accentBgr = cv::Scalar(235, 130, 50)) {
    constexpr int kPad = 20;
    constexpr int kHeaderH = 66;
    int base1 = 0;
    int base2 = 0;
    const cv::Size titleSz = cv::getTextSize(title, cv::FONT_HERSHEY_SIMPLEX, 0.68, 2, &base1);
    const cv::Size subSz = cv::getTextSize(subtitle, cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, &base2);
    const int minHeaderW = std::max(titleSz.width, subSz.width) + 24;
    const int bodyW = std::max({460, bodyContent.cols, minHeaderW});
    const int bodyH = std::max(120, bodyContent.rows);
    const int canvasW = bodyW + 2 * kPad;
    const int canvasH = kHeaderH + bodyH + 2 * kPad;

    cv::Mat card(canvasH, canvasW, CV_8UC3, cv::Scalar(30, 34, 42));

    // Top accent bar & header background.
    cv::rectangle(card, cv::Point(0, 0), cv::Point(canvasW, kHeaderH), cv::Scalar(22, 26, 33), cv::FILLED);
    cv::rectangle(card, cv::Point(0, 0), cv::Point(6, kHeaderH), accentBgr, cv::FILLED);
    cv::line(card, cv::Point(0, kHeaderH), cv::Point(canvasW, kHeaderH), cv::Scalar(65, 72, 85), 1);

    cv::putText(card, title, cv::Point(20, 29),
                cv::FONT_HERSHEY_SIMPLEX, 0.68, cv::Scalar(245, 248, 250), 2, cv::LINE_AA);
    cv::putText(card, subtitle, cv::Point(20, 53),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(165, 175, 190), 1, cv::LINE_AA);

    if (!bodyContent.empty()) {
        const int xOff = kPad + (bodyW - bodyContent.cols) / 2;
        const cv::Rect dstRect(xOff, kHeaderH + kPad, bodyContent.cols, bodyContent.rows);
        cv::rectangle(card,
                      cv::Rect(dstRect.x - 1, dstRect.y - 1, dstRect.width + 2, dstRect.height + 2),
                      cv::Scalar(85, 95, 110), 1);
        ensureBgr(bodyContent).copyTo(card(dstRect));
    }
    return card;
}

void drawDashedHLine(cv::Mat& img, int x1, int x2, int y, const cv::Scalar& color, int thickness = 2) {
    for (int x = x1; x < x2; x += 14) {
        const int segEnd = std::min(x + 8, x2);
        cv::line(img, cv::Point(x, y), cv::Point(segEnd, y), color, thickness, cv::LINE_AA);
    }
}

void drawDashedVLine(cv::Mat& img, int x, int y1, int y2, const cv::Scalar& color, int thickness = 2) {
    for (int y = y1; y < y2; y += 12) {
        const int segEnd = std::min(y + 7, y2);
        cv::line(img, cv::Point(x, y), cv::Point(x, segEnd), color, thickness, cv::LINE_AA);
    }
}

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
        ensureBgr(resized).copyTo(canvas(dstRect));
    }

    cv::putText(canvas, caption,
                cv::Point(dstRect.x, dstRect.y + dstRect.height + 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
}

cv::Mat renderHistogram1Chart(const DetectionResult& det,
                              const InspectionVerdict& verdict,
                              const DetectorConfig& cfg) {
    constexpr int kPlotW = 720;
    constexpr int kStripH = 72;
    constexpr int kGapH = 18;
    constexpr int kChartH = 270;
    constexpr int kLeft = 72;
    constexpr int kRight = 28;
    constexpr int kTop = 18;
    constexpr int kBottom = 46;

    const int bodyW = kLeft + kPlotW + kRight;
    const int bodyH = kTop + kStripH + kGapH + kChartH + kBottom;
    cv::Mat body(bodyH, bodyW, CV_8UC3, cv::Scalar(255, 255, 255));

    const int chartY0 = kTop + kStripH + kGapH;
    const int chartY1 = chartY0 + kChartH;
    const int n = static_cast<int>(det.histogram.size());

    // Top strip aligned horizontally with the projection plot below.
    if (!det.edgeStrip.empty()) {
        cv::Mat stripResized;
        cv::resize(ensureBgr(det.edgeStrip), stripResized, cv::Size(kPlotW, kStripH), 0.0, 0.0, cv::INTER_LINEAR);
        stripResized.copyTo(body(cv::Rect(kLeft, kTop, kPlotW, kStripH)));
        cv::rectangle(body, cv::Rect(kLeft, kTop, kPlotW, kStripH), cv::Scalar(100, 116, 139), 1);
        cv::putText(body, "Edge", cv::Point(14, kTop + 32),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(51, 65, 85), 1, cv::LINE_AA);
        cv::putText(body, "Strip", cv::Point(14, kTop + 50),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(51, 65, 85), 1, cv::LINE_AA);
    }

    if (n <= 1) {
        return body;
    }

    int maxHist = std::max(cfg.histThreshold + 1000, 1000);
    for (int v : det.histogram) {
        maxHist = std::max(maxHist, v);
    }
    const int yMaxVal = ((maxHist + 1999) / 2000) * 2000;

    // Subtle Y-axis gridlines.
    for (int step = 0; step <= 4; ++step) {
        const int val = (yMaxVal * step) / 4;
        const int yy = chartY1 - static_cast<int>(std::lround(
            static_cast<double>(val) / static_cast<double>(yMaxVal) * static_cast<double>(kChartH)));
        cv::line(body, cv::Point(kLeft, yy), cv::Point(kLeft + kPlotW, yy), cv::Scalar(226, 232, 240), 1);
        cv::putText(body, std::to_string(val), cv::Point(12, yy + 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(71, 85, 105), 1, cv::LINE_AA);
    }

    auto colToPx = [&](int col) -> int {
        return kLeft + static_cast<int>(std::lround(
            static_cast<double>(col) / static_cast<double>(n - 1) * static_cast<double>(kPlotW - 1)));
    };

    // Shaded ROI span between xLeft and xRight.
    if (det.edgeFound && det.xRight > det.xLeft) {
        const int pxL = colToPx(det.xLeft);
        const int pxR = colToPx(det.xRight);
        cv::Mat overlay = body.clone();
        const cv::Scalar roiTint = verdict.widthNormal
            ? cv::Scalar(220, 252, 231)
            : cv::Scalar(226, 226, 254);
        cv::rectangle(overlay, cv::Point(pxL, chartY0), cv::Point(pxR, chartY1), roiTint, cv::FILLED);
        cv::addWeighted(overlay, 0.55, body, 0.45, 0.0, body);
    }

    // Filled polygon + crisp curve for H[x].
    std::vector<cv::Point> polyPts;
    polyPts.reserve(static_cast<size_t>(n) + 2);
    polyPts.emplace_back(kLeft, chartY1);
    for (int i = 0; i < n; ++i) {
        const int px = colToPx(i);
        const int py = chartY1 - static_cast<int>(std::lround(
            static_cast<double>(det.histogram[static_cast<size_t>(i)]) /
            static_cast<double>(yMaxVal) * static_cast<double>(kChartH)));
        polyPts.emplace_back(px, std::clamp(py, chartY0, chartY1));
    }
    polyPts.emplace_back(kLeft + kPlotW - 1, chartY1);

    cv::Mat fillLayer = body.clone();
    cv::fillPoly(fillLayer, std::vector<std::vector<cv::Point>>{polyPts}, cv::Scalar(246, 179, 100));
    cv::addWeighted(fillLayer, 0.40, body, 0.60, 0.0, body);

    for (size_t i = 1; i + 2 < polyPts.size(); ++i) {
        cv::line(body, polyPts[i], polyPts[i + 1], cv::Scalar(195, 95, 25), 2, cv::LINE_AA);
    }

    // Threshold line at histThreshold.
    const int threshY = chartY1 - static_cast<int>(std::lround(
        static_cast<double>(cfg.histThreshold) / static_cast<double>(yMaxVal) * static_cast<double>(kChartH)));
    drawDashedHLine(body, kLeft, kLeft + kPlotW, threshY, cv::Scalar(40, 40, 220), 2);
    cv::putText(body, "Threshold = " + std::to_string(cfg.histThreshold),
                cv::Point(kLeft + 10, std::max(chartY0 + 16, threshY - 7)),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(30, 30, 200), 1, cv::LINE_AA);

    // Vertical markers at xLeft and xRight across BOTH strip and chart.
    if (det.edgeFound && det.xRight > det.xLeft) {
        const int pxL = colToPx(det.xLeft);
        const int pxR = colToPx(det.xRight);
        const cv::Scalar markerColor = verdict.widthNormal
            ? cv::Scalar(22, 145, 35)
            : cv::Scalar(30, 30, 210);
        drawDashedVLine(body, pxL, kTop, chartY1, markerColor, 2);
        drawDashedVLine(body, pxR, kTop, chartY1, markerColor, 2);

        std::ostringstream badge;
        badge << "xLeft=" << det.xLeft << ", xRight=" << det.xRight
              << " -> w=" << det.seamWidth << " px ("
              << (verdict.widthNormal ? "OK" : "CRACK") << ")";
        int bBase = 0;
        const cv::Size bSz = cv::getTextSize(badge.str(), cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &bBase);
        const int boxW = bSz.width + 16;
        const int labelX = std::min(kLeft + kPlotW - boxW - 6, std::max(kLeft + 6, pxL - boxW / 2));
        cv::rectangle(body, cv::Point(labelX, chartY0 + 6), cv::Point(labelX + boxW, chartY0 + 28),
                      cv::Scalar(255, 255, 255), cv::FILLED);
        cv::rectangle(body, cv::Point(labelX, chartY0 + 6), cv::Point(labelX + boxW, chartY0 + 28),
                      markerColor, 1);
        cv::putText(body, badge.str(), cv::Point(labelX + 8, chartY0 + 22),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, markerColor, 1, cv::LINE_AA);
    }

    // Plot axes & X ticks.
    cv::rectangle(body, cv::Point(kLeft, chartY0), cv::Point(kLeft + kPlotW, chartY1), cv::Scalar(51, 65, 85), 1);
    const int tickCount = 6;
    for (int t = 0; t <= tickCount; ++t) {
        const int colVal = ((n - 1) * t) / tickCount;
        const int tx = colToPx(colVal);
        cv::line(body, cv::Point(tx, chartY1), cv::Point(tx, chartY1 + 5), cv::Scalar(51, 65, 85), 1);
        cv::putText(body, std::to_string(colVal), cv::Point(tx - 12, chartY1 + 21),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(71, 85, 105), 1, cv::LINE_AA);
    }
    cv::putText(body, "Column Index x along Unwrapped Edge Strip (px)",
                cv::Point(kLeft + kPlotW / 2 - 165, chartY1 + 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(30, 41, 59), 1, cv::LINE_AA);

    return body;
}

cv::Mat renderHistogram2Chart(const cv::Mat& feature120, const InspectionVerdict& verdict) {
    constexpr int kPlotW = 720;
    constexpr int kChartH = 260;
    constexpr int kLeft = 68;
    constexpr int kRight = 28;
    constexpr int kTop = 24;
    constexpr int kBottom = 48;

    const int bodyW = kLeft + kPlotW + kRight;
    const int bodyH = kTop + kChartH + kBottom;
    cv::Mat body(bodyH, bodyW, CV_8UC3, cv::Scalar(255, 255, 255));
    const int chartY1 = kTop + kChartH;

    // Gridlines at 0.00, 0.25, 0.50, 0.75, 1.00.
    for (int s = 0; s <= 4; ++s) {
        const double val = 0.25 * static_cast<double>(s);
        const int yy = chartY1 - static_cast<int>(std::lround(val * static_cast<double>(kChartH)));
        cv::line(body, cv::Point(kLeft, yy), cv::Point(kLeft + kPlotW, yy), cv::Scalar(226, 232, 240), 1);
        std::ostringstream lbl;
        lbl << std::fixed << std::setprecision(2) << val;
        cv::putText(body, lbl.str(), cv::Point(16, yy + 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(71, 85, 105), 1, cv::LINE_AA);
    }

    if (!feature120.empty() && feature120.cols > 1) {
        const int bins = feature120.cols;
        const cv::Scalar barFill = verdict.aiNormal
            ? cv::Scalar(180, 235, 195)
            : cv::Scalar(195, 195, 248);
        const cv::Scalar lineCol = verdict.aiNormal
            ? cv::Scalar(22, 145, 50)
            : cv::Scalar(35, 35, 210);

        const int barW = std::max(2, kPlotW / bins - 1);
        std::vector<cv::Point> pts;
        pts.reserve(static_cast<size_t>(bins));

        for (int i = 0; i < bins; ++i) {
            const float fval = std::clamp(feature120.at<float>(0, i), 0.0f, 1.0f);
            const int px = kLeft + static_cast<int>(std::lround(
                static_cast<double>(i) / static_cast<double>(bins - 1) * static_cast<double>(kPlotW - 1)));
            const int py = chartY1 - static_cast<int>(std::lround(
                static_cast<double>(fval) * static_cast<double>(kChartH)));
            cv::rectangle(body, cv::Point(px - barW / 2, py), cv::Point(px + barW / 2, chartY1), barFill, cv::FILLED);
            pts.emplace_back(px, py);
        }
        for (size_t i = 1; i < pts.size(); ++i) {
            cv::line(body, pts[i - 1], pts[i], lineCol, 2, cv::LINE_AA);
        }
    }

    cv::rectangle(body, cv::Point(kLeft, kTop), cv::Point(kLeft + kPlotW, chartY1), cv::Scalar(51, 65, 85), 1);

    const int ticks[] = { 0, 20, 40, 60, 80, 100, 119 };
    const int binsTotal = (!feature120.empty() && feature120.cols > 1) ? feature120.cols : 120;
    for (int tVal : ticks) {
        const int tx = kLeft + static_cast<int>(std::lround(
            static_cast<double>(tVal) / static_cast<double>(binsTotal - 1) * static_cast<double>(kPlotW - 1)));
        cv::line(body, cv::Point(tx, chartY1), cv::Point(tx, chartY1 + 5), cv::Scalar(51, 65, 85), 1);
        cv::putText(body, std::to_string(tVal), cv::Point(tx - 10, chartY1 + 21),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(71, 85, 105), 1, cv::LINE_AA);
    }
    cv::putText(body, "Normalized Feature Bin Index (0..119) -> ANN_MLP Input",
                cv::Point(kLeft + kPlotW / 2 - 190, chartY1 + 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(30, 41, 59), 1, cv::LINE_AA);

    return body;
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

bool saveStepVisuals(const DetectionResult& det,
                     const cv::Mat& feature120,
                     const InspectionVerdict& verdict,
                     const DetectorConfig& cfg,
                     const std::string& outDir) {
    if (!det.ok || outDir.empty()) {
        return false;
    }

    fs::create_directories(outDir);
    const cv::Scalar accentStatus = verdict.isNormal
        ? cv::Scalar(60, 190, 80)
        : cv::Scalar(60, 70, 230);

    // 1. Input image with detected circular bounding box.
    {
        cv::Mat annotated = ensureBgr(det.inputImage);
        if (det.boundingBox.width > 0 && det.boundingBox.height > 0) {
            cv::rectangle(annotated, det.boundingBox, cv::Scalar(50, 220, 90), 2, cv::LINE_AA);
            std::ostringstream lbl;
            lbl << "Lid BBox: " << det.boundingBox.width << "x" << det.boundingBox.height << " px";
            const int ly = std::max(22, det.boundingBox.y - 8);
            cv::putText(annotated, lbl.str(), cv::Point(det.boundingBox.x, ly),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(50, 220, 90), 2, cv::LINE_AA);
        }
        cv::Mat scaled = resizeKeepAspect(annotated, 640, 480);
        std::ostringstream sub;
        sub << "Original BGR (" << det.inputImage.cols << "x" << det.inputImage.rows
            << ") -> Contour Area >= " << static_cast<int>(cfg.minContourArea)
            << ", Hu[0] < " << cfg.maxHuMoment0;
        const cv::Mat card = makeStepCard("Step 1: Input & Circular Lid Localization", sub.str(), scaled, accentStatus);
        cv::imwrite((fs::path(outDir) / "01_input_bbox.png").string(), card);
    }

    // 2. Sobel gradient magnitude + Binary inverse edge mask.
    {
        cv::Mat gradVis = resizeKeepAspect(det.sobelGrad, 360, 320);
        cv::Mat maskVis = resizeKeepAspect(det.edgeMask, 360, 320);
        if (!gradVis.empty() && !maskVis.empty()) {
            const int gap = 20;
            const int lblH = 26;
            cv::Mat combined(gradVis.rows + lblH, gradVis.cols + gap + maskVis.cols, CV_8UC3, cv::Scalar(30, 34, 42));
            gradVis.copyTo(combined(cv::Rect(0, 0, gradVis.cols, gradVis.rows)));
            maskVis.copyTo(combined(cv::Rect(gradVis.cols + gap, 0, maskVis.cols, maskVis.rows)));
            cv::putText(combined, "Sobel Gradient |G| (3x3)", cv::Point(4, gradVis.rows + 19),
                        cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(200, 210, 220), 1, cv::LINE_AA);
            const std::string maskCap = det.usedFallback
                ? "Binary Mask + 3x3 Erode Fallback"
                : "Binary Edge Mask (THRESH_BINARY_INV)";
            cv::putText(combined, maskCap, cv::Point(gradVis.cols + gap + 4, maskVis.rows + 19),
                        cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(200, 210, 220), 1, cv::LINE_AA);
            std::ostringstream sub;
            sub << "GaussianBlur(" << cfg.blurKernelSize << "x" << cfg.blurKernelSize
                << ") -> Sobel 3x3 -> Threshold(" << static_cast<int>(cfg.sobelThreshold) << ")";
            const cv::Mat card = makeStepCard("Step 2: Sobel Edge Magnitude & Contour Mask", sub.str(), combined);
            cv::imwrite((fs::path(outDir) / "02_sobel_edges.png").string(), card);
        }
    }

    // 3. Cropped lid at true aspect ratio (not squashed).
    {
        cv::Mat cropVis = resizeKeepAspect(det.croppedCircle, 460, 460);
        std::ostringstream sub;
        sub << "True 1:1 Aspect Crop (" << det.croppedCircle.cols << "x" << det.croppedCircle.rows
            << " px)  |  Auto-Rotation: " << (det.rotationSteps * 90) << " deg";
        const cv::Mat card = makeStepCard("Step 3: Cropped Lid (True Aspect Ratio)", sub.str(), cropVis);
        cv::imwrite((fs::path(outDir) / "03_cropped_lid.png").string(), card);
    }

    // 4. Polar unwrapped image highlighting outer edgeStrip crop region.
    {
        cv::Mat polarVis = ensureBgr(det.polarImage);
        if (!polarVis.empty()) {
            const int stripW = std::min(cfg.edgeStripWidth, polarVis.cols);
            const cv::Rect stripBox(polarVis.cols - stripW, 0, stripW, polarVis.rows);
            cv::rectangle(polarVis, stripBox, cv::Scalar(255, 210, 40), 2);
            cv::Mat scaled = resizeKeepAspect(polarVis, 500, 500);
            std::ostringstream sub;
            sub << "cv::warpPolar(WARP_FILL_OUTLIERS)  |  Highlighted rightmost "
                << stripW << " px -> Edge Strip";
            const cv::Mat card = makeStepCard("Step 4: Polar Unwrapping & Rim Extraction", sub.str(), scaled);
            cv::imwrite((fs::path(outDir) / "04_polar_unwrap.png").string(), card);
        }
    }

    // 5. Projection Histogram #1 aligned below Edge Strip.
    {
        const cv::Mat hist1Body = renderHistogram1Chart(det, verdict, cfg);
        std::ostringstream sub;
        sub << "H[x] = sum I(y,x) across " << cfg.edgeStripWidth
            << "px strip  |  Width Rule [" << cfg.minSeamWidth << "-" << cfg.maxSeamWidth
            << "] -> w=" << det.seamWidth << " (" << (verdict.widthNormal ? "OK" : "CRACK") << ")";
        const cv::Mat card = makeStepCard("Step 5: Projection Histogram #1 -> ROI & Seam Width",
                                          sub.str(), hist1Body, accentStatus);
        cv::imwrite((fs::path(outDir) / "05_histogram1_roi.png").string(), card);
    }

    // 6. Extracted Surface Analysis ROI resized cleanly for readability.
    if (!det.roiImage.empty()) {
        cv::Mat roiVis;
        cv::resize(ensureBgr(det.roiImage), roiVis, cv::Size(640, 200), 0.0, 0.0, cv::INTER_LINEAR);
        std::ostringstream sub;
        sub << "Cropped ROI (" << det.roiImage.cols << "x" << det.roiImage.rows
            << " px) -> Resized to 120x40 grayscale before feature projection";
        const cv::Mat card = makeStepCard("Step 6: Extracted Seam Surface (ROI)", sub.str(), roiVis, accentStatus);
        cv::imwrite((fs::path(outDir) / "06_roi_surface.png").string(), card);
    }

    // 7. Projection Histogram #2 (120-bin normalized feature vector).
    if (!feature120.empty()) {
        const cv::Mat hist2Body = renderHistogram2Chart(feature120, verdict);
        std::ostringstream sub;
        if (verdict.hasAiResult) {
            sub << "f[x] = v[x] / max(v)  |  ANN_MLP (120->15->2): "
                << (verdict.aiNormal ? "Class 1 (Normal)" : "Class 0 (Crack)")
                << "  conf=" << std::fixed << std::setprecision(2) << verdict.aiConfidence;
        } else {
            sub << "f[x] = v[x] / max(v)  |  120-Bin Normalized Feature Vector";
        }
        const cv::Mat card = makeStepCard("Step 7: Projection Histogram #2 (120-Bin ANN_MLP Input)",
                                          sub.str(), hist2Body, accentStatus);
        cv::imwrite((fs::path(outDir) / "07_histogram2_120bin.png").string(), card);
    }

    return true;
}

cv::Mat renderFeatureComparison(const cv::Mat& normalFeat120,
                                const cv::Mat& crackFeat120,
                                const std::string& normalLabel,
                                const std::string& crackLabel) {
    constexpr int kPlotW = 740;
    constexpr int kChartH = 270;
    constexpr int kLeft = 68;
    constexpr int kRight = 28;
    constexpr int kTop = 44;
    constexpr int kBottom = 48;

    const int bodyW = kLeft + kPlotW + kRight;
    const int bodyH = kTop + kChartH + kBottom;
    cv::Mat body(bodyH, bodyW, CV_8UC3, cv::Scalar(255, 255, 255));
    const int chartY1 = kTop + kChartH;

    // Gridlines.
    for (int s = 0; s <= 4; ++s) {
        const double val = 0.25 * static_cast<double>(s);
        const int yy = chartY1 - static_cast<int>(std::lround(val * static_cast<double>(kChartH)));
        cv::line(body, cv::Point(kLeft, yy), cv::Point(kLeft + kPlotW, yy), cv::Scalar(226, 232, 240), 1);
        std::ostringstream lbl;
        lbl << std::fixed << std::setprecision(2) << val;
        cv::putText(body, lbl.str(), cv::Point(16, yy + 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(71, 85, 105), 1, cv::LINE_AA);
    }

    auto drawCurve = [&](const cv::Mat& feat, const cv::Scalar& color) {
        if (feat.empty() || feat.cols <= 1) {
            return;
        }
        const int bins = feat.cols;
        std::vector<cv::Point> pts;
        pts.reserve(static_cast<size_t>(bins));
        for (int i = 0; i < bins; ++i) {
            const float v = std::clamp(feat.at<float>(0, i), 0.0f, 1.0f);
            const int px = kLeft + static_cast<int>(std::lround(
                static_cast<double>(i) / static_cast<double>(bins - 1) * static_cast<double>(kPlotW - 1)));
            const int py = chartY1 - static_cast<int>(std::lround(
                static_cast<double>(v) * static_cast<double>(kChartH)));
            pts.emplace_back(px, py);
        }
        for (size_t i = 1; i < pts.size(); ++i) {
            cv::line(body, pts[i - 1], pts[i], color, 2, cv::LINE_AA);
        }
    };

    const cv::Scalar colNormal(22, 150, 55);
    const cv::Scalar colCrack(35, 35, 220);
    drawCurve(normalFeat120, colNormal);
    drawCurve(crackFeat120, colCrack);

    cv::rectangle(body, cv::Point(kLeft, kTop), cv::Point(kLeft + kPlotW, chartY1), cv::Scalar(51, 65, 85), 1);

    // Legend bar above plot.
    cv::line(body, cv::Point(kLeft + 10, 22), cv::Point(kLeft + 38, 22), colNormal, 3, cv::LINE_AA);
    cv::putText(body, normalLabel, cv::Point(kLeft + 46, 27),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, colNormal, 1, cv::LINE_AA);
    cv::line(body, cv::Point(kLeft + 380, 22), cv::Point(kLeft + 408, 22), colCrack, 3, cv::LINE_AA);
    cv::putText(body, crackLabel, cv::Point(kLeft + 416, 27),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, colCrack, 1, cv::LINE_AA);

    const int ticks[] = { 0, 20, 40, 60, 80, 100, 119 };
    for (int tVal : ticks) {
        const int tx = kLeft + static_cast<int>(std::lround(
            static_cast<double>(tVal) / 119.0 * static_cast<double>(kPlotW - 1)));
        cv::line(body, cv::Point(tx, chartY1), cv::Point(tx, chartY1 + 5), cv::Scalar(51, 65, 85), 1);
        cv::putText(body, std::to_string(tVal), cv::Point(tx - 10, chartY1 + 21),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(71, 85, 105), 1, cv::LINE_AA);
    }
    cv::putText(body, "Normalized Feature Bin Index (0..119) - Normal vs Crack Profile",
                cv::Point(kLeft + kPlotW / 2 - 210, chartY1 + 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(30, 41, 59), 1, cv::LINE_AA);

    return makeStepCard("120-Bin Feature Histogram Comparison: Normal vs Crack",
                        "Notice the sharp intensity valley/drop in the crack profile caught by ANN_MLP",
                        body, cv::Scalar(235, 130, 50));
}

} // namespace crack
