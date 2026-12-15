#include "classifier.hpp"

#include <algorithm>
#include <utility>

namespace crack {

bool SeamClassifier::train(const cv::Mat& features,
                           const cv::Mat& responses,
                           const ClassifierConfig& cfg) {
    if (features.empty() || responses.empty() || features.rows != responses.rows) {
        return false;
    }
    if (features.cols <= 0 || responses.cols <= 0 || cfg.hiddenUnits <= 0) {
        return false;
    }

    cv::Mat feat32f;
    cv::Mat resp32f;
    features.convertTo(feat32f, CV_32F);
    responses.convertTo(resp32f, CV_32F);

    const int layerArr[] = { feat32f.cols, cfg.hiddenUnits, resp32f.cols };
    const cv::Mat layerSizes(1, 3, CV_32S, const_cast<int*>(layerArr));

    auto model = cv::ml::ANN_MLP::create();
    model->setLayerSizes(layerSizes);
    model->setActivationFunction(cv::ml::ANN_MLP::SIGMOID_SYM);

    const int criteriaType = cv::TermCriteria::MAX_ITER +
                             (cfg.epsilon > 0.0 ? cv::TermCriteria::EPS : 0);
    model->setTermCriteria(cv::TermCriteria(criteriaType, cfg.maxIterations, cfg.epsilon));
    model->setTrainMethod(cv::ml::ANN_MLP::BACKPROP, cfg.learningRate);

    auto trainData = cv::ml::TrainData::create(feat32f, cv::ml::ROW_SAMPLE, resp32f);
    if (!model->train(trainData)) {
        return false;
    }

    model_ = std::move(model);
    numClasses_ = resp32f.cols;
    return true;
}

bool SeamClassifier::save(const std::string& modelPath) const {
    if (model_.empty() || modelPath.empty()) {
        return false;
    }
    model_->save(modelPath);
    return true;
}

bool SeamClassifier::load(const std::string& modelPath) {
    if (modelPath.empty()) {
        return false;
    }
    auto model = cv::ml::StatModel::load<cv::ml::ANN_MLP>(modelPath);
    if (model.empty()) {
        return false;
    }

    const cv::Mat layers = model->getLayerSizes();
    if (layers.empty()) {
        return false;
    }

    model_ = std::move(model);
    numClasses_ = layers.at<int>(static_cast<int>(layers.total() - 1));
    return numClasses_ > 0;
}

bool SeamClassifier::isLoaded() const {
    return !model_.empty() && numClasses_ > 0;
}

int SeamClassifier::numClasses() const {
    return numClasses_;
}

PredictionResult SeamClassifier::predict(const cv::Mat& featureRow) const {
    PredictionResult result;
    if (!isLoaded()) {
        result.errorMessage = "Classifier model is not loaded.";
        return result;
    }
    if (featureRow.empty() || featureRow.rows != 1) {
        result.errorMessage = "Feature input must be a single row matrix (1 x N).";
        return result;
    }

    cv::Mat sample32f;
    featureRow.convertTo(sample32f, CV_32F);

    cv::Mat output;
    model_->predict(sample32f, output);
    if (output.empty() || output.cols != numClasses_) {
        result.errorMessage = "Unexpected classifier output dimensions.";
        return result;
    }

    result.scores.resize(static_cast<size_t>(output.cols));
    int bestIdx = 0;
    float bestScore = output.at<float>(0, 0);
    for (int c = 0; c < output.cols; ++c) {
        const float score = output.at<float>(0, c);
        result.scores[static_cast<size_t>(c)] = score;
        if (score > bestScore) {
            bestScore = score;
            bestIdx = c;
        }
    }

    result.ok = true;
    result.classId = bestIdx;
    result.confidence = bestScore;
    return result;
}

EvaluationResult SeamClassifier::evaluate(const cv::Mat& features, const cv::Mat& responses) const {
    EvaluationResult eval;
    if (!isLoaded() || features.empty() || responses.empty() ||
        features.rows != responses.rows || responses.cols != numClasses_) {
        return eval;
    }

    cv::Mat resp32f;
    responses.convertTo(resp32f, CV_32F);

    eval.total = features.rows;
    eval.confusionMatrix.assign(static_cast<size_t>(numClasses_),
                                std::vector<int>(static_cast<size_t>(numClasses_), 0));

    for (int i = 0; i < features.rows; ++i) {
        const auto pred = predict(features.row(i));
        if (!pred.ok) {
            continue;
        }

        int actual = 0;
        float maxResp = resp32f.at<float>(i, 0);
        for (int c = 1; c < numClasses_; ++c) {
            const float val = resp32f.at<float>(i, c);
            if (val > maxResp) {
                maxResp = val;
                actual = c;
            }
        }

        eval.confusionMatrix[static_cast<size_t>(actual)][static_cast<size_t>(pred.classId)] += 1;
        if (actual == pred.classId) {
            eval.correct += 1;
        }
    }

    if (eval.total > 0) {
        eval.accuracy = static_cast<double>(eval.correct) / static_cast<double>(eval.total);
    }
    return eval;
}

} // namespace crack
