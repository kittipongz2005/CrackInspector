# CrackInspector

Automated can-seam crack inspection system combining **Lab 1–4** (Contour/Hu Moments, Polar Unwrapping, ROI Extraction, Data Augmentation, ANN_MLP Classification, and Result Dashboard) into a single **C++ / OpenCV / CMake** project.

## Tech Stack
- C++17 (Visual Studio 2022 / MSVC)
- OpenCV 4.14.0 (`core`, `imgproc`, `highgui`, `ml`)
- CMake 4.4.4

## Planned Roadmap
1. Initialize repository (`.gitignore`, `README.md`)
2. Set up project skeleton & `CMakeLists.txt`
3. Port & fix ROI / Crack width detector (Lab 1 + 2 + 4)
4. Prepare dataset (`SeamFlangeCrack`, optional `SeamInsideNoPowder`) & Augmentation (Lab 3)
5. Port & fix `ANN_MLP` feature extraction, training, and prediction (Lab 3 + 4)
6. Connect Hybrid Decision (width rule + ANN score) into Result Dashboard GUI (Lab 4)
7. Test, tune thresholds, and evaluate accuracy
