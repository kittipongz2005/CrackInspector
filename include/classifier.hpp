#pragma once

#include <opencv2/core.hpp>
#include <opencv2/ml.hpp>
#include <string>
#include <vector>

namespace crack {

struct ClassifierConfig {
    int hiddenUnits = 15;
    int maxIterations = 3000;
    double learningRate = 0.001;
    double epsilon = 0.0;
};

struct PredictionResult {
    bool ok = false;
    int classId = -1;
    float confidence = 0.0f;
    std::vector<float> scores;
    std::string errorMessage;
};

struct EvaluationResult {
    int correct = 0;
    int total = 0;
    double accuracy = 0.0;
    std::vector<std::vector<int>> confusionMatrix;
};

class SeamClassifier {
public:
    // Trains an ANN_MLP with layers [features.cols, hiddenUnits, responses.cols].
    // Fixes LprLearn's hardcoded 10-class evaluation bug.
    bool train(const cv::Mat& features,
               const cv::Mat& responses,
               const ClassifierConfig& cfg = {});

    bool save(const std::string& modelPath) const;
    bool load(const std::string& modelPath);
    bool isLoaded() const;
    int numClasses() const;

    // Predicts class ID and returns raw output scores/confidence vector.
    PredictionResult predict(const cv::Mat& featureRow) const;

    // Evaluates accuracy and confusion matrix against one-hot response rows.
    EvaluationResult evaluate(const cv::Mat& features, const cv::Mat& responses) const;

private:
    cv::Ptr<cv::ml::ANN_MLP> model_;
    int numClasses_ = 0;
};

} // namespace crack
