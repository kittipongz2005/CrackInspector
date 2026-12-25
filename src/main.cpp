#include "classifier.hpp"
#include "dashboard.hpp"
#include "dataset.hpp"
#include "detector.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

namespace {

void printUsage() {
    std::cout
        << "CrackInspector v0.2.0 (OpenCV " << CV_VERSION << ")\n"
        << "Usage:\n"
        << "  crack_inspector --version\n"
        << "  crack_inspector --help\n\n"
        << "  crack_inspector --inspect --image <path> [--model <model.xml>]\n"
        << "      [--mode hybrid|width|ai] [--save <dashboard.jpg>] [--save-steps <dir>] [--no-gui]\n"
        << "      [--min-width N] [--max-width N] [--hist-thresh N]\n\n"
        << "  crack_inspector --compare --good <img1> --bad <img2> --save <out.png>\n"
        << "      [--hist-thresh N]\n\n"
        << "  crack_inspector --batch --data-dir <dir> [--bad-prefix Bad] [--good-prefix Good]\n"
        << "      [--model <model.xml>] [--mode hybrid|width|ai] [--csv <report.csv>]\n"
        << "      [--min-width N] [--max-width N] [--hist-thresh N]\n\n"
        << "  crack_inspector --augment --input <img_or_dir> --out <dir> [--extract-roi]\n\n"
        << "  crack_inspector --train (--data-dir <dir> [--bad-prefix Bad] [--good-prefix Good] |\n"
        << "      --bad-dir <dir> --good-dir <dir>) --model <model.xml>\n"
        << "      [--augment] [--test-ratio 0.25] [--hidden 15] [--iters 3000] [--lr 0.001]\n"
        << "      [--export-csv-dir <dir>] [--use-raw] [--hist-thresh N]\n";
}

bool startsWithIgnoreCase(const std::string& text, const std::string& prefix) {
    if (prefix.size() > text.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

crack::DecisionMode parseDecisionMode(const std::string& modeStr) {
    if (modeStr == "width") {
        return crack::DecisionMode::WidthOnly;
    }
    if (modeStr == "ai") {
        return crack::DecisionMode::AiOnly;
    }
    return crack::DecisionMode::Hybrid;
}

bool nextArg(int argc, char** argv, int& idx, std::string& out) {
    if (idx + 1 >= argc) {
        return false;
    }
    out = argv[++idx];
    return true;
}

std::string formatFloat2(float val) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << val;
    return oss.str();
}

void printConfusionMatrix(const crack::EvaluationResult& eval) {
    std::cout << "  Confusion matrix (rows=actual [0=Bad, 1=Good], cols=pred [0=Bad, 1=Good]):\n";
    for (size_t r = 0; r < eval.confusionMatrix.size(); ++r) {
        std::cout << "    [" << r << "] ";
        for (size_t c = 0; c < eval.confusionMatrix[r].size(); ++c) {
            std::cout << std::setw(5) << eval.confusionMatrix[r][c] << " ";
        }
        std::cout << "\n";
    }
}

void collectClassPaths(const std::string& dataDir,
                       const std::string& badDir,
                       const std::string& goodDir,
                       const std::string& badPrefix,
                       const std::string& goodPrefix,
                       std::vector<std::string>& badPaths,
                       std::vector<std::string>& goodPaths) {
    if (!badDir.empty() || !goodDir.empty()) {
        badPaths = crack::listImagesInDir(badDir);
        goodPaths = crack::listImagesInDir(goodDir);
        return;
    }

    const auto allFiles = crack::listImagesInDir(dataDir);
    for (const auto& path : allFiles) {
        const std::string name = fs::path(path).filename().string();
        if (!badPrefix.empty() && startsWithIgnoreCase(name, badPrefix)) {
            badPaths.push_back(path);
        } else if (!goodPrefix.empty() && startsWithIgnoreCase(name, goodPrefix)) {
            goodPaths.push_back(path);
        }
    }
}

int runAugment(int argc, char** argv) {
    std::string inputPath;
    std::string outDir;
    bool extractRoi = false;
    crack::DetectorConfig detCfg;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--input" && nextArg(argc, argv, i, inputPath)) {
        } else if (arg == "--out" && nextArg(argc, argv, i, outDir)) {
        } else if (arg == "--extract-roi") {
            extractRoi = true;
        }
    }

    if (inputPath.empty() || outDir.empty()) {
        std::cerr << "Error: --augment requires --input and --out.\n";
        return 1;
    }

    std::vector<std::string> files;
    if (fs::is_directory(inputPath)) {
        files = crack::listImagesInDir(inputPath);
    } else if (fs::exists(inputPath)) {
        files.push_back(inputPath);
    } else {
        std::cerr << "Error: input path not found: " << inputPath << "\n";
        return 1;
    }

    int totalSaved = 0;
    for (size_t idx = 0; idx < files.size(); ++idx) {
        cv::Mat img = cv::imread(files[idx]);
        if (img.empty()) {
            std::cerr << "Warning: failed to load " << files[idx] << "\n";
            continue;
        }

        cv::Mat target = img;
        if (extractRoi) {
            const auto det = crack::extractSeamROI(img, detCfg);
            if (!det.ok || det.roiImage.empty()) {
                std::cerr << "Warning: ROI extraction failed for " << files[idx]
                          << " (" << det.errorMessage << ")\n";
                continue;
            }
            target = det.roiImage;
        }

        const std::string stem = fs::path(files[idx]).stem().string();
        const int saved = crack::saveAugmentedImages(
            target, outDir, stem, {}, static_cast<unsigned int>(42 + idx));
        std::cout << stem << ": saved " << saved << " augmented images\n";
        totalSaved += saved;
    }

    std::cout << "Total augmented images saved: " << totalSaved << " -> " << outDir << "\n";
    return 0;
}

int runTrain(int argc, char** argv) {
    std::string dataDir;
    std::string badDir;
    std::string goodDir;
    std::string badPrefix = "Bad";
    std::string goodPrefix = "Good";
    std::string modelPath = "models/model.xml";
    std::string exportCsvDir;
    bool useAugment = false;
    bool useRaw = false;
    double testRatio = 0.25;
    unsigned int seed = 42;
    crack::DetectorConfig detCfg;
    crack::ClassifierConfig clsCfg;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--data-dir" && nextArg(argc, argv, i, dataDir)) {
        } else if (arg == "--bad-dir" && nextArg(argc, argv, i, badDir)) {
        } else if (arg == "--good-dir" && nextArg(argc, argv, i, goodDir)) {
        } else if (arg == "--bad-prefix" && nextArg(argc, argv, i, badPrefix)) {
        } else if (arg == "--good-prefix" && nextArg(argc, argv, i, goodPrefix)) {
        } else if (arg == "--model" && nextArg(argc, argv, i, modelPath)) {
        } else if (arg == "--export-csv-dir" && nextArg(argc, argv, i, exportCsvDir)) {
        } else if (arg == "--augment") {
            useAugment = true;
        } else if (arg == "--use-raw") {
            useRaw = true;
        } else if (arg == "--test-ratio" && nextArg(argc, argv, i, val)) {
            testRatio = std::stod(val);
        } else if (arg == "--hidden" && nextArg(argc, argv, i, val)) {
            clsCfg.hiddenUnits = std::stoi(val);
        } else if (arg == "--iters" && nextArg(argc, argv, i, val)) {
            clsCfg.maxIterations = std::stoi(val);
        } else if (arg == "--lr" && nextArg(argc, argv, i, val)) {
            clsCfg.learningRate = std::stod(val);
        } else if (arg == "--hist-thresh" && nextArg(argc, argv, i, val)) {
            detCfg.histThreshold = std::stoi(val);
        } else if (arg == "--seed" && nextArg(argc, argv, i, val)) {
            seed = static_cast<unsigned int>(std::stoul(val));
        }
    }

    std::vector<std::string> badPaths;
    std::vector<std::string> goodPaths;
    collectClassPaths(dataDir, badDir, goodDir, badPrefix, goodPrefix, badPaths, goodPaths);

    if (badPaths.empty() || goodPaths.empty()) {
        std::cerr << "Error: need both bad (" << badPaths.size()
                  << ") and good (" << goodPaths.size() << ") images to train.\n";
        return 1;
    }

    auto loadSamples = [&](const std::vector<std::string>& paths, const std::string& tag) {
        std::vector<std::pair<std::string, cv::Mat>> loaded;
        for (const auto& path : paths) {
            cv::Mat img = cv::imread(path);
            if (img.empty()) {
                std::cerr << "Warning: cannot read " << path << "\n";
                continue;
            }
            if (useRaw) {
                loaded.emplace_back(path, img);
                continue;
            }
            const auto det = crack::extractSeamROI(img, detCfg);
            std::cout << "[" << tag << "] " << fs::path(path).filename().string()
                      << " ok=" << det.ok << " edgeFound=" << det.edgeFound
                      << " w=" << det.seamWidth << " rot=" << (det.rotationSteps * 90) << "\n";
            if (!det.ok || det.roiImage.empty()) {
                std::cerr << "Warning: skipping " << path << " (" << det.errorMessage << ")\n";
                continue;
            }
            loaded.emplace_back(path, det.roiImage);
        }
        return loaded;
    };

    auto badSamples = loadSamples(badPaths, "BAD ");
    auto goodSamples = loadSamples(goodPaths, "GOOD");
    if (badSamples.empty() || goodSamples.empty()) {
        std::cerr << "Error: insufficient valid ROI samples after preprocessing.\n";
        return 1;
    }

    std::mt19937 rngBad(seed);
    std::mt19937 rngGood(seed + 1);
    std::shuffle(badSamples.begin(), badSamples.end(), rngBad);
    std::shuffle(goodSamples.begin(), goodSamples.end(), rngGood);

    auto computeTestCount = [testRatio](size_t count) -> size_t {
        if (testRatio <= 0.0 || count < 2) {
            return 0;
        }
        const size_t desired = static_cast<size_t>(std::llround(static_cast<double>(count) * testRatio));
        return std::max<size_t>(1, std::min(desired, count - 1));
    };

    const size_t testBadCount = computeTestCount(badSamples.size());
    const size_t testGoodCount = computeTestCount(goodSamples.size());

    std::vector<cv::Mat> trainImages;
    std::vector<int> trainLabels;
    std::vector<cv::Mat> testImages;
    std::vector<int> testLabels;

    auto splitAndMaybeAugment = [&](const std::vector<std::pair<std::string, cv::Mat>>& samples,
                                    size_t testCount,
                                    int label,
                                    unsigned int augSeedBase) {
        for (size_t i = 0; i < samples.size(); ++i) {
            if (i < testCount) {
                testImages.push_back(samples[i].second);
                testLabels.push_back(label);
            } else if (useAugment) {
                const auto aug = crack::generateAugmentedImages(
                    samples[i].second, {}, augSeedBase + static_cast<unsigned int>(i));
                for (const auto& m : aug) {
                    trainImages.push_back(m);
                    trainLabels.push_back(label);
                }
            } else {
                trainImages.push_back(samples[i].second);
                trainLabels.push_back(label);
            }
        }
    };

    splitAndMaybeAugment(badSamples, testBadCount, 0, seed + 100);
    splitAndMaybeAugment(goodSamples, testGoodCount, 1, seed + 500);

    std::cout << "\nDataset split (leak-free: augmentation applied to train only):\n"
              << "  Raw images  : bad=" << badSamples.size() << ", good=" << goodSamples.size() << "\n"
              << "  Train count : " << trainImages.size() << " samples\n"
              << "  Test count  : " << testImages.size() << " raw images "
              << "(bad=" << testBadCount << ", good=" << testGoodCount << ")\n";

    cv::Mat trainFeatures, trainResponses;
    if (!crack::buildFeatureMatrices(trainImages, trainLabels, 2, trainFeatures, trainResponses)) {
        std::cerr << "Error: failed to build training feature matrices.\n";
        return 1;
    }

    if (!exportCsvDir.empty()) {
        fs::create_directories(exportCsvDir);
        const std::string featCsv = (fs::path(exportCsvDir) / "in.txt").string();
        const std::string respCsv = (fs::path(exportCsvDir) / "out.txt").string();
        if (crack::saveMatricesToCsv(trainFeatures, trainResponses, featCsv, respCsv)) {
            std::cout << "Exported feature/label CSV files to " << exportCsvDir << "\n";
        }
    }

    crack::SeamClassifier classifier;
    std::cout << "Training ANN_MLP (120 -> " << clsCfg.hiddenUnits << " -> 2, iters="
              << clsCfg.maxIterations << ", lr=" << clsCfg.learningRate << ")...\n";
    if (!classifier.train(trainFeatures, trainResponses, clsCfg)) {
        std::cerr << "Error: ANN_MLP training failed.\n";
        return 1;
    }

    const fs::path modelFile(modelPath);
    if (modelFile.has_parent_path()) {
        fs::create_directories(modelFile.parent_path());
    }
    if (!classifier.save(modelPath)) {
        std::cerr << "Error: failed to save model to " << modelPath << "\n";
        return 1;
    }
    std::cout << "Saved model to " << modelPath << "\n";

    const auto trainEval = classifier.evaluate(trainFeatures, trainResponses);
    std::cout << std::fixed << std::setprecision(2)
              << "\nTrain accuracy: " << (trainEval.accuracy * 100.0) << "% ("
              << trainEval.correct << "/" << trainEval.total << ")\n";
    printConfusionMatrix(trainEval);

    if (!testImages.empty()) {
        cv::Mat testFeatures, testResponses;
        if (crack::buildFeatureMatrices(testImages, testLabels, 2, testFeatures, testResponses)) {
            const auto testEval = classifier.evaluate(testFeatures, testResponses);
            std::cout << "\nTest accuracy (held-out raw images): "
                      << (testEval.accuracy * 100.0) << "% ("
                      << testEval.correct << "/" << testEval.total << ")\n";
            printConfusionMatrix(testEval);
        }
    }
    return 0;
}

int runInspect(int argc, char** argv) {
    std::string imagePath;
    std::string modelPath;
    std::string savePath;
    std::string saveStepsDir;
    std::string modeStr = "hybrid";
    bool noGui = false;
    crack::DetectorConfig detCfg;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--image" && nextArg(argc, argv, i, imagePath)) {
        } else if (arg == "--model" && nextArg(argc, argv, i, modelPath)) {
        } else if (arg == "--save" && nextArg(argc, argv, i, savePath)) {
        } else if (arg == "--save-steps" && nextArg(argc, argv, i, saveStepsDir)) {
        } else if (arg == "--mode" && nextArg(argc, argv, i, modeStr)) {
        } else if (arg == "--no-gui") {
            noGui = true;
        } else if (arg == "--min-width" && nextArg(argc, argv, i, val)) {
            detCfg.minSeamWidth = std::stoi(val);
        } else if (arg == "--max-width" && nextArg(argc, argv, i, val)) {
            detCfg.maxSeamWidth = std::stoi(val);
        } else if (arg == "--hist-thresh" && nextArg(argc, argv, i, val)) {
            detCfg.histThreshold = std::stoi(val);
        }
    }

    if (imagePath.empty()) {
        std::cerr << "Error: --inspect requires --image <path>.\n";
        return 1;
    }

    cv::Mat frame = cv::imread(imagePath);
    if (frame.empty()) {
        std::cerr << "Error: could not open image: " << imagePath << "\n";
        return 1;
    }

    const auto det = crack::extractSeamROI(frame, detCfg);
    if (!det.ok) {
        std::cerr << "Error: detection failed: " << det.errorMessage << "\n";
        return 1;
    }

    const cv::Mat feat = !det.roiImage.empty()
        ? crack::extractVerticalProjectionFeature(det.roiImage)
        : cv::Mat();

    crack::PredictionResult pred;
    if (!modelPath.empty()) {
        crack::SeamClassifier classifier;
        if (!classifier.load(modelPath)) {
            std::cerr << "Warning: failed to load model " << modelPath << "; using width rule only.\n";
        } else if (!feat.empty()) {
            pred = classifier.predict(feat);
        }
    }

    const auto verdict = crack::evaluateVerdict(det, pred, detCfg, parseDecisionMode(modeStr));
    std::cout << "Image       : " << imagePath << "\n"
              << "Verdict     : " << verdict.label << "\n"
              << "Details     : " << verdict.details << "\n"
              << "Edge Found  : " << (det.edgeFound ? "yes" : "no")
              << " (xLeft=" << det.xLeft << ", xRight=" << det.xRight << ")\n";

    const cv::Mat dashboard = crack::renderDashboard(det, verdict);
    if (!savePath.empty()) {
        const fs::path outPath(savePath);
        if (outPath.has_parent_path()) {
            fs::create_directories(outPath.parent_path());
        }
        cv::imwrite(savePath, dashboard);
        std::cout << "Saved dashboard to " << savePath << "\n";
    }

    if (!saveStepsDir.empty()) {
        if (crack::saveStepVisuals(det, feat, verdict, detCfg, saveStepsDir)) {
            std::cout << "Saved pipeline step visuals to " << saveStepsDir << "\n";
        } else {
            std::cerr << "Warning: failed to save pipeline step visuals.\n";
        }
    }

    if (!noGui) {
        cv::imshow("Result Dashboard", dashboard);
        cv::waitKey(0);
    }
    return 0;
}

int runCompare(int argc, char** argv) {
    std::string goodPath;
    std::string badPath;
    std::string savePath;
    crack::DetectorConfig detCfg;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--good" && nextArg(argc, argv, i, goodPath)) {
        } else if (arg == "--bad" && nextArg(argc, argv, i, badPath)) {
        } else if (arg == "--save" && nextArg(argc, argv, i, savePath)) {
        } else if (arg == "--hist-thresh" && nextArg(argc, argv, i, val)) {
            detCfg.histThreshold = std::stoi(val);
        }
    }

    if (goodPath.empty() || badPath.empty() || savePath.empty()) {
        std::cerr << "Error: --compare requires --good <img1>, --bad <img2>, and --save <out.png>.\n";
        return 1;
    }

    cv::Mat goodImg = cv::imread(goodPath);
    cv::Mat badImg = cv::imread(badPath);
    if (goodImg.empty() || badImg.empty()) {
        std::cerr << "Error: failed to read comparison images.\n";
        return 1;
    }

    const auto detGood = crack::extractSeamROI(goodImg, detCfg);
    const auto detBad = crack::extractSeamROI(badImg, detCfg);
    if (!detGood.ok || detGood.roiImage.empty() || !detBad.ok || detBad.roiImage.empty()) {
        std::cerr << "Error: ROI extraction failed during comparison.\n";
        return 1;
    }

    const cv::Mat featGood = crack::extractVerticalProjectionFeature(detGood.roiImage);
    const cv::Mat featBad = crack::extractVerticalProjectionFeature(detBad.roiImage);
    const std::string goodName = fs::path(goodPath).filename().string() + " (Normal, w=" + std::to_string(detGood.seamWidth) + ")";
    const std::string badName = fs::path(badPath).filename().string() + " (Crack, w=" + std::to_string(detBad.seamWidth) + ")";

    const cv::Mat chart = crack::renderFeatureComparison(featGood, featBad, goodName, badName);
    const fs::path outPath(savePath);
    if (outPath.has_parent_path()) {
        fs::create_directories(outPath.parent_path());
    }
    cv::imwrite(savePath, chart);
    std::cout << "Saved feature comparison chart to " << savePath << "\n";
    return 0;
}

int runBatch(int argc, char** argv) {
    std::string dataDir;
    std::string badPrefix = "Bad";
    std::string goodPrefix = "Good";
    std::string modelPath;
    std::string modeStr = "hybrid";
    std::string csvPath;
    crack::DetectorConfig detCfg;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--data-dir" && nextArg(argc, argv, i, dataDir)) {
        } else if (arg == "--bad-prefix" && nextArg(argc, argv, i, badPrefix)) {
        } else if (arg == "--good-prefix" && nextArg(argc, argv, i, goodPrefix)) {
        } else if (arg == "--model" && nextArg(argc, argv, i, modelPath)) {
        } else if (arg == "--mode" && nextArg(argc, argv, i, modeStr)) {
        } else if (arg == "--csv" && nextArg(argc, argv, i, csvPath)) {
        } else if (arg == "--min-width" && nextArg(argc, argv, i, val)) {
            detCfg.minSeamWidth = std::stoi(val);
        } else if (arg == "--max-width" && nextArg(argc, argv, i, val)) {
            detCfg.maxSeamWidth = std::stoi(val);
        } else if (arg == "--hist-thresh" && nextArg(argc, argv, i, val)) {
            detCfg.histThreshold = std::stoi(val);
        }
    }

    if (dataDir.empty()) {
        std::cerr << "Error: --batch requires --data-dir <dir>.\n";
        return 1;
    }

    crack::SeamClassifier classifier;
    bool hasModel = false;
    if (!modelPath.empty()) {
        hasModel = classifier.load(modelPath);
        if (!hasModel) {
            std::cerr << "Warning: failed to load model " << modelPath << "; using width rule only.\n";
        }
    }

    const auto files = crack::listImagesInDir(dataDir);
    if (files.empty()) {
        std::cerr << "Error: no images found in " << dataDir << "\n";
        return 1;
    }

    std::ofstream csv;
    if (!csvPath.empty()) {
        const fs::path outPath(csvPath);
        if (outPath.has_parent_path()) {
            fs::create_directories(outPath.parent_path());
        }
        csv.open(csvPath);
        csv << "file,expected,ok,edge_found,rotation_deg,seam_width,width_normal,ai_class,ai_conf,verdict\n";
    }

    int labeledTotal = 0;
    int labeledCorrect = 0;
    const auto mode = parseDecisionMode(modeStr);

    std::cout << std::left << std::setw(18) << "File"
              << std::setw(8) << "Expect"
              << std::setw(6) << "Width"
              << std::setw(8) << "W-Rule"
              << std::setw(10) << "AI-Class"
              << std::setw(9) << "AI-Conf"
              << "Verdict\n";

    for (const auto& path : files) {
        const std::string name = fs::path(path).filename().string();
        int expected = -1;
        std::string expectLabel = "?";
        if (!badPrefix.empty() && startsWithIgnoreCase(name, badPrefix)) {
            expected = 0;
            expectLabel = "Bad";
        } else if (!goodPrefix.empty() && startsWithIgnoreCase(name, goodPrefix)) {
            expected = 1;
            expectLabel = "Good";
        }

        cv::Mat frame = cv::imread(path);
        const auto det = crack::extractSeamROI(frame, detCfg);
        crack::PredictionResult pred;
        if (hasModel && det.ok && !det.roiImage.empty()) {
            pred = classifier.predict(crack::extractVerticalProjectionFeature(det.roiImage));
        }

        const auto verdict = crack::evaluateVerdict(det, pred, detCfg, mode);
        const int predLabel = verdict.isNormal ? 1 : 0;
        if (expected != -1) {
            ++labeledTotal;
            if (predLabel == expected) {
                ++labeledCorrect;
            }
        }

        std::cout << std::left << std::setw(18) << name
                  << std::setw(8) << expectLabel
                  << std::setw(6) << det.seamWidth
                  << std::setw(8) << (verdict.widthNormal ? "OK" : "FAIL")
                  << std::setw(10) << (verdict.hasAiResult ? std::to_string(verdict.predictedClass) : "N/A")
                  << std::setw(9) << (verdict.hasAiResult ? formatFloat2(verdict.aiConfidence) : "N/A")
                  << (verdict.isNormal ? "Normal" : "Crack") << "\n";

        if (csv.is_open()) {
            csv << "\"" << name << "\"," << expectLabel << ","
                << (det.ok ? 1 : 0) << "," << (det.edgeFound ? 1 : 0) << ","
                << (det.rotationSteps * 90) << "," << det.seamWidth << ","
                << (verdict.widthNormal ? 1 : 0) << ","
                << (verdict.hasAiResult ? std::to_string(verdict.predictedClass) : "") << ","
                << (verdict.hasAiResult ? std::to_string(verdict.aiConfidence) : "") << ","
                << (verdict.isNormal ? "Normal" : "Crack") << "\n";
        }
    }

    if (labeledTotal > 0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "\nBatch accuracy (mode=" << modeStr << "): "
                  << (static_cast<double>(labeledCorrect) / static_cast<double>(labeledTotal) * 100.0)
                  << "% (" << labeledCorrect << "/" << labeledTotal << ")\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v") {
        std::cout << "CrackInspector v0.2.0 | OpenCV " << CV_VERSION << std::endl;
        return 0;
    }
    if (cmd == "--help" || cmd == "-h") {
        printUsage();
        return 0;
    }
    if (cmd == "--augment") {
        return runAugment(argc, argv);
    }
    if (cmd == "--train") {
        return runTrain(argc, argv);
    }
    if (cmd == "--inspect") {
        return runInspect(argc, argv);
    }
    if (cmd == "--compare") {
        return runCompare(argc, argv);
    }
    if (cmd == "--batch") {
        return runBatch(argc, argv);
    }

    std::cerr << "Unknown command: " << cmd << "\n\n";
    printUsage();
    return 1;
}
