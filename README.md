# CrackInspector

Automated can-seam crack inspection system combining **Lab 1–4** (Contour/Hu Moments, Polar Unwrapping, ROI Extraction, Data Augmentation, `ANN_MLP` Classification, and Result Dashboard) into a single **C++17 / OpenCV / CMake** application.

## Project Structure

```text
CrackInspector/
├── CMakeLists.txt
├── include/
│   ├── detector.hpp       # Lab 1+2+4: Sobel -> Contour -> Hu Moments -> warpPolar -> ROI + width
│   ├── dataset.hpp        # Lab 3: Augmentation + 120-bin vertical projection features
│   ├── classifier.hpp     # Lab 3+4: OpenCV ANN_MLP training, saving/loading, prediction, metrics
│   └── dashboard.hpp      # Lab 4: Hybrid decision logic & 1100x620 Result Dashboard
├── src/
│   ├── main.cpp           # Unified CLI (--inspect, --batch, --augment, --train)
│   ├── detector.cpp
│   ├── dataset.cpp
│   ├── classifier.cpp
│   └── dashboard.cpp
└── models/                # Trained ANN_MLP XML models (local)
```

## Key Fixes Over Original Lab Code
- **Bounded rotation loop** (`detector.cpp`): caps auto-rotation at 4 orientations (0°/90°/180°/270°) instead of infinite `while (true)`.
- **Deterministic polar unwrapping** (`detector.cpp`): replaces deprecated `cv::linearPolar` with `cv::warpPolar(..., WARP_FILL_OUTLIERS)` so out-of-bounds pixels are deterministically filled with `0`.
- **Broken-rim contour fallback** (`detector.cpp`): retries contour search on a 1-iteration eroded inverted edge mask to bridge 1–2 px rim breaks (recovers `Good (3).jpg` and `Good (5).jpg`).
- **Dynamic projection buffers** (`detector.cpp`, `dataset.cpp`): replaces fixed `hist[1000]` and `val[120]` arrays with `std::vector` and always resizes ROI images to `120x40` before feature extraction.
- **Data augmentation bug fix** (`dataset.cpp`): saves the actual noisy `CV_8UC1` image instead of saving the unmodified source image (`LprGenerate.cpp` bug).
- **Dynamic class count & confidence scores** (`classifier.cpp`): removes hardcoded `10`-class evaluation (`LprLearn.cpp` bug) and returns full output scores alongside the predicted class.
- **Leak-free evaluation** (`main.cpp`): splits raw images into train/test sets *before* applying augmentation to the training split only.

## Build Requirements
- Visual Studio 2022 Community (Desktop development with C++)
- OpenCV 4.14.0 (`x64/vc16`), `OpenCV_DIR=C:\opencv\build`
- CMake 3.16+ (tested with 4.4.4)

## Build

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

## Usage

### 1. Train `ANN_MLP` (with leak-free split & augmentation on train only)
```powershell
.\build\Release\crack_inspector.exe --train `
  --data-dir ..\SeamFlangeCrack\SeamFlangeCrack `
  --bad-prefix Bad --good-prefix Good `
  --augment --test-ratio 0.25 `
  --model models\seam_flange_crack.xml
```

### 2. Inspect a single image (Dashboard GUI or headless save)
```powershell
.\build\Release\crack_inspector.exe --inspect `
  --image "..\SeamFlangeCrack\SeamFlangeCrack\Bad (1).jpg" `
  --model models\seam_flange_crack.xml `
  --mode hybrid
```
Add `--no-gui --save out.jpg` to render without opening a window.

### 3. Batch inspect a folder (with optional CSV export)
```powershell
.\build\Release\crack_inspector.exe --batch `
  --data-dir ..\SeamFlangeCrack\SeamFlangeCrack `
  --bad-prefix Bad --good-prefix Good `
  --model models\seam_flange_crack.xml `
  --mode hybrid --csv reports\results.csv
```

### 4. Export augmented images (Lab 3 style)
```powershell
.\build\Release\crack_inspector.exe --augment `
  --input ..\SeamFlangeCrack\SeamFlangeCrack `
  --out dataset\augmented --extract-roi
```

## Verification Results (`SeamFlangeCrack`, 16 images)
- **ROI Extraction:** `16/16` succeeded (including `Good (3).jpg` and `Good (5).jpg` via broken-rim fallback).
- **Determinism:** verified identical output across repeated batch runs.
- **Train split (augmented):** `100.00% (770/770)` (11 raw images: 7 Bad, 4 Good → 70 augmented each).
- **Held-out raw Test split (AI only):** `80.00% (4/5)` (3 Bad, 2 Good; `Bad (1).jpg` missed by AI alone).
- **Full folder batch (`--mode` comparison, 11/16 images seen during training):**
  - `width` only (`45–57` or `0`): `68.75% (11/16)`
  - `ai` only: `93.75% (15/16)`
  - `hybrid` (width rule AND AI agree = Normal): `100.00% (16/16)` (`Bad (1).jpg` caught by width rule; `Bad (3)/(4)/(6)/(8)/(10)` caught by AI).

## Notes & Known Limitations
- The `SeamFlangeCrack` dataset is very small (16 raw images total), so held-out test metrics vary across random seeds; collect more real images before relying on accuracy numbers for production QC.
- For `SeamInsideNoPowder`, the Lab 4 width rule (`width == 0 -> Normal`) does **not** apply directly because missing powder hides the seam (`w=0` on most `No *.jpg` images). Train a dedicated model with `--bad-prefix No` and evaluate with `--mode ai` (or adjust width rules).
