# CrackInspector

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14.0-5C3EE8?logo=opencv&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows&logoColor=white)

ระบบ **ตรวจจับรอยแตกและข้อบกพร่องบริเวณขอบตะเข็บฝากระป๋องอัตโนมัติ (Automated Can-Seam & Flange Crack Inspection)** พัฒนาด้วย **C++17 / OpenCV (`ANN_MLP`) / CMake** โดยผสาน **การประมวลผลภาพเชิงเรขาคณิต (Sobel, Contour, Hu Moments, Polar Unwrapping, Vertical Projection Histogram)** เข้ากับ **Artificial Neural Network (`ANN_MLP`)** เพื่อคัดกรองชิ้นงานแบบ **Hybrid Decision** พร้อมแสดงผลบน **Result Dashboard**

---

## สารบัญ

1. [ที่มาของปัญหาและแหล่งอ้างอิง (Origin & References)](#1-ที่มาของปัญหาและแหล่งอ้างอิง-origin--references)
2. [ตัวอย่างผลลัพธ์และกรณีศึกษา (Result Dashboard & Case Study)](#2-ตัวอย่างผลลัพธ์และกรณีศึกษา-result-dashboard--case-study)
3. [สถาปัตยกรรมและขั้นตอนการทำงานอย่างละเอียด (Detailed Pipeline & Histograms)](#3-สถาปัตยกรรมและขั้นตอนการทำงานอย่างละเอียด-detailed-pipeline--histograms)
4. [จุดเด่นทางวิศวกรรม](#4-จุดเด่นทางวิศวกรรม)
5. [โครงสร้างโปรเจค](#5-โครงสร้างโปรเจค)
6. [ความต้องการของระบบและวิธี Build](#6-ความต้องการของระบบและวิธี-build)
7. [วิธีใช้งาน (CLI Modes & Parameters)](#7-วิธีใช้งาน-cli-modes--parameters)
8. [ผลการทดสอบและการประเมินผล (Evaluation)](#8-ผลการทดสอบและการประเมินผล-evaluation)
9. [ข้อจำกัดและแนวทางต่อยอด](#9-ข้อจำกัดและแนวทางต่อยอด)

---

## 1. ที่มาของปัญหาและแหล่งอ้างอิง (Origin & References)

### 1.1 ที่มาของโจทย์และชุดข้อมูล (Problem & Dataset Provenance)
- **ปัญหาในสายการผลิต (Industrial Problem):** ในอุตสาหกรรมบรรจุภัณฑ์กระป๋อง (Can Manufacturing / Food & Beverage QC) ความเสียหายบริเวณขอบตะเข็บฝา (**Seam / Flange Crack**) หรือการพ่นสารซีลไม่ครบ (**Seam Inside No Powder**) ส่งผลโดยตรงต่อการรั่วซึมและการปนเปื้อน ซึ่งตรวจด้วยสายตามนุษย์ได้ยากเมื่อไลน์ผลิตเดินเร็ว
- **ชุดข้อมูลที่ใช้ (`SeamFlangeCrack` & `SeamInsideNoPowder`):**
  - พัฒนาและทดสอบจากชุดภาพมาตรฐานอุตสาหกรรมงานตรวจรอยแตกขอบกระป๋อง **`SeamFlangeCrack`** (ภาพต้นฉบับ 16 ภาพ: กลุ่ม `Bad` ที่มีรอยแตก/ขอบผิดปกติ และกลุ่ม `Good` ชิ้นงานปกติ) รวมถึงชุด **`SeamInsideNoPowder`** (สำหรับเคสไม่มีสารซีลด้านใน)
  - *หมายเหตุ:* Repository นี้ไม่ได้แนบไฟล์ภาพต้นฉบับ (`SeamFlangeCrack/`, `SeamInsideNoPowder/`) เพื่อลดขนาดรีโป แต่มีระบบ **Leak-Free Train/Test Split + Data Augmentation (70×)** ในตัว (`src/dataset.cpp`) และไฟล์โมเดลที่เทรนแล้ว (`models/seam_flange_crack.xml`)

### 1.2 เอกสารและทฤษฎีอ้างอิง (Algorithmic & Library References)
การออกแบบอัลกอริทึมในทุกขั้นตอนอ้างอิงจากมาตรฐานทาง Computer Vision และ Machine Learning ดังนี้:

| ขั้นตอนในระบบ | ทฤษฎี / อัลกอริทึม | แหล่งอ้างอิง |
| :--- | :--- | :--- |
| **Core Vision & ML Engine** | **OpenCV 4.14.0** (`core`, `imgproc`, `imgcodecs`, `highgui`, `ml`) | Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools. |
| **Edge Magnitude** | **Sobel Gradient Operator** ($3\times 3$ $G_x, G_y$) | Sobel, I., & Feldman, G. (1968). *A 3×3 Isotropic Gradient Operator for Image Processing*. |
| **Contour Extraction** | **Topological Border Following (`cv::findContours`)** | Suzuki, S., & Abe, K. (1985). *Topological structural analysis of digitized binary images by border following*, CVGIP, 30(1), 32–46. |
| **Shape Validation** | **Hu Invariant Moments (`cv::HuMoments`)** | Hu, M.-K. (1962). *Visual pattern recognition by moment invariants*, IRE Trans. on Information Theory, 8(2), 179–187. |
| **Polar Transformation** | **Linear Polar Unwrapping (`cv::warpPolar`)** | การแปลงพิกัดคาร์ทีเซียนเป็นพิกัดเชิงขั้วเพื่อคลี่ขอบวงกลมให้เป็นแถบแนวตรง (Rotation-friendly strip) |
| **ROI & Feature Vector** | **Vertical Integral Projection Histogram** | การรวมความเข้มพิกเซลรายคอลัมน์เพื่อระบุขอบเขต ROI (`histThreshold`) และลดมิติภาพเป็นเวกเตอร์ 120 ค่า |
| **Neural Classifier** | **Multilayer Perceptron (`cv::ml::ANN_MLP`, `BACKPROP`)** | Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*, Nature, 323, 533–536. |

---

## 2. ตัวอย่างผลลัพธ์และกรณีศึกษา (Result Dashboard & Case Study)

| พบความเสียหาย (`Crack Found`) | ชิ้นงานปกติ (`Normal`) |
| :---: | :---: |
| ![Crack Found Dashboard](docs/screenshots/dashboard_crack.jpg) | ![Normal Dashboard](docs/screenshots/dashboard_normal.jpg) |

*หน้าต่าง `Result Dashboard` ขนาด `1100×620` แสดงผลตรวจจากกฎความกว้างขอบ (`Width`), ผลทำนายโมเดล (`AI Class` + `Confidence`), จำนวนองศาที่หมุนปรับอัตโนมัติ (`Rot`) และภาพประกอบ 4 ช่อง (`Input View`, `Cropped Detect Ref`, `Surface Analysis (ROI)`, `Edge Strip`)*

### วิเคราะห์ผลจากภาพตัวอย่างจริง (ทำไมต้องใช้ `Hybrid`?)
- **กรณีภาพซ้าย (`Crack Found`):** โมเดล `ANN_MLP` ทำนายผิดเป็น `No Crack (conf=0.90)` แต่เมื่อใช้ร่วมกับ **Width Rule** พบว่าความกว้างขอบวัดได้ **`w = 58`** (เกินช่วงปกติ `45–57`) ระบบแบบ **`hybrid` จึงจับความผิดปกติได้ถูกต้อง**
- **กรณีภาพขวา (`Normal`):** รอยต่อของขอบกระป๋องในภาพตั้งต้นตกบริเวณขอบภาพ ทำให้ระบบ **Auto-Rotate** หมุนปรับ `90 deg` จนจับ `xLeft`/`xRight` ได้ชัดเจน วัดความกว้างได้ **`w = 55`** (อยู่ในเกณฑ์ `45–57`) และ `ANN_MLP` ยืนยัน `No Crack (conf=0.97)`

---

## 3. สถาปัตยกรรมและขั้นตอนการทำงานอย่างละเอียด (Detailed Pipeline & Histograms)

```mermaid
flowchart LR
    A["1. Input Image (BGR)"] --> B["2. Gaussian Blur (5x5) + Grayscale"]
    B --> C["3. Sobel Edge (Gx/Gy) + Binary Inv Threshold (30)"]
    C --> D["4. findContours + Hu Moments (hu[0] < 0.25)"]
    D --> E["Fallback: Erode 3x3 (if broken rim)"]
    E --> F["5. warpPolar Unwrap + Auto-Rotate (0/90/180/270 deg)"]
    F --> G["6. Projection Histogram #1 -> Crop ROI & Seam Width"]
    G --> H["7a. Width Rule (45-57 or 0)"]
    G --> I["7b. Resize 120x40 -> Projection Histogram #2 (120 bins)"]
    I --> J["8. ANN_MLP (120 -> 15 -> 2)"]
    H --> K["9. Hybrid Verdict & Result Dashboard"]
    J --> K
```

### เจาะลึกทีละขั้นตอน (Step-by-Step Methodology)

#### ขั้นตอนที่ 1–2: Pre-processing & Sobel Edge Detection (`src/detector.cpp`)
1. ลดสัญญาณรบกวนด้วย `cv::GaussianBlur` ขนาด `5×5` และแปลงเป็นภาพระดับสีเทา (`CV_8UC1`)
2. คำนวณความชันของขอบแนวตั้งและแนวนอนด้วย `cv::Sobel` (`ksize = 3`, `CV_16S`) แล้วรวมน้ำหนักเท่ากัน (`0.5 * |Gx| + 0.5 * |Gy|`)
3. ทำ Threshold แบบกลับสี (`THRESH_BINARY_INV` ที่ค่า `30.0`) เพื่อให้เส้นขอบวงกลมของฝากระป๋องเป็นสีดำ (`0`) บนพื้นขาว (`255`)

#### ขั้นตอนที่ 3: Circular Contour & Hu Moments Validation (`src/detector.cpp`)
- ค้นหาเส้นรอบรูปด้วย `cv::findContours(..., RETR_TREE)` และลดรูปหลายเหลี่ยมด้วย `cv::approxPolyDP(eps = 1.0)`
- กรองเฉพาะ Contour ที่เป็นฝากระป๋องจริง: **จำนวนจุดยอด `> 5`**, **พื้นที่ `>= 1000` px²**, และ **Hu Moment ตัวที่ 1 (`hu[0]`) `< 0.25`** (ยืนยันรูปทรงใกล้เคียงวงกลม/วงรีที่สม่ำเสมอ)
- **Broken-Rim Fallback:** กรณีขอบกระป๋องในภาพขาดไป 1–2 พิกเซลจนไม่เป็นวงปิด ระบบจะทำ `cv::erode` ด้วย `MORPH_ELLIPSE (3×3)` 1 รอบเพื่อเชื่อมเส้นขอบสีดำให้ติดกันแล้วค้นหาใหม่

#### ขั้นตอนที่ 4: Polar Unwrapping & Auto-Rotation (`src/detector.cpp`)
- นำภาพฝาที่ครอปได้ (`croppedCircle`) มาคลี่เป็นแนวตรงด้วย `cv::warpPolar(..., INTER_LINEAR | WARP_POLAR_LINEAR | WARP_FILL_OUTLIERS)` โดยกำหนดรัศมีสูงสุดเป็นครึ่งหนึ่งของด้านสั้น
- ตัดเฉพาะแถบขอบนอกสุดความกว้าง `edgeStripWidth = 50` px และหมุนทวนเข็มนาฬิกา `90°` เพื่อให้ความยาวรอบวงวางตัวในแนวนอน (`edgeStrip`)
- หากแถบขอบถูกตัดตรงรอยแยก (ทำให้หา `xLeft`/`xRight` ไม่ครบ) ระบบจะหมุน `croppedCircle` ทีละ `90°` สูงสุด `4` ทิศทางจนจับช่วง ROI ได้สมบูรณ์

---

#### ขั้นตอนที่ 5: Projection Histogram #1 — การหาขอบเขต ROI และวัดความกว้าง Seam (`src/detector.cpp`)
**Histogram ตัวที่ 1** ทำหน้าที่เป็นตัวระบุตำแหน่งซ้าย–ขวาของรอยต่อ/ขอบกระป๋องบน `edgeStrip` (สูง `50` px):

1. คำนวณ **Vertical Projection Histogram** โดยรวมค่าความสว่าง (Pixel Intensity) ของทุกแถวในแต่ละคอลัมน์ $x$:
   $$H[x] = \sum_{y=0}^{\text{rows}-1} I(y, x)$$
2. แปลง Histogram เป็นสัญญาณไบนารีด้วยค่าขีดแบ่ง `--hist-thresh` (ค่าเริ่มต้น **`5000`**):
   $$H_{\text{bin}}[x] = \begin{cases} 100 & \text{if } H[x] > 5000 \text{ (พื้นที่ขอบสีขาว/สว่าง)} \\ 0 & \text{if } H[x] \le 5000 \text{ (พื้นที่พื้นหลังมืด/รอยแยก)} \end{cases}$$
3. กวาดหาตำแหน่งคอลัมน์แรกที่เป็น `0` จากฝั่งซ้าย (`xLeft`) และฝั่งขวา (`xRight`):
   - **ความกว้างขอบ (`seamWidth`):** $w = x_{\text{Right}} - x_{\text{Left}}$
   - **ROI Image:** ตัดภาพ `edgeStrip` เฉพาะช่วง $[x_{\text{Left}}, x_{\text{Right}}]$

```text
  H[x] (Vertical Sum across 50px height)
   ^
   |         ████████████████████
5000 - - - - ████████████████████ - - - -  (--hist-thresh = 5000)
   |   ░░░░░░████████████████████░░░░░░
   +---^--------------------------^----> x (column)
     xLeft                      xRight
     |<----- seamWidth (w) ------>|  ==> Crop เป็น Surface Analysis (ROI)
```

---

#### ขั้นตอนที่ 6: Data Augmentation & Projection Histogram #2 — การสกัด Feature 120 มิติ (`src/dataset.cpp`)

##### 6.1 Leak-Free Split & Data Augmentation (70 รูปต่อ 1 ภาพต้นฉบับ)
ระบบแบ่งชุดข้อมูล **Train / Test ก่อน** แล้วจึงทำ Augmentation เฉพาะฝั่ง **Train** เท่านั้นเพื่อป้องกัน Data Leakage โดย 1 ภาพ ROI จะสร้างภาพจำลองได้ **`70 ภาพ`** (`7 รูปทรง × 10 สภาพแสง/ความเบลอ`):
- **7 รูปทรงเรขาคณิต (Geometric):** ภาพต้นฉบับ (`1`), Horizontal Affine Shear/Shift (`-10`, `-20`, `+10`, `+20` px), และการหมุน (`-5°`, `+5°`)
- **10 สภาพแสงและความเบลอ (Photometric) ต่อ 1 รูปทรง:** ภาพชัดปกติ (`1`) + Gaussian Noise `3` ระดับ ($\sigma \in \{0.09, 0.13, 0.17\}$) ซึ่งแต่ละระดับเก็บทั้งภาพมี noise ล้วน (`1`), เบลอ `GaussianBlur 3×3` (`1`), และเบลอซ้ำ `7×7` (`1`)

##### 6.2 Projection Histogram #2 (120-Bin Normalized Feature Vector)
ก่อนส่งเข้า Neural Network ภาพ ROI ทุกภาพจะถูกแปลงเป็นเวกเตอร์ลักษณะเด่นขนาดคงที่ **120 ค่า**:
1. ปรับขนาดภาพ ROI (grayscale) เป็น **`120 × 40` พิกเซล**
2. คำนวณ **Vertical Projection Histogram 120 ช่อง** (รวมความเข้มพิกเซลแนวตั้งในแต่ละคอลัมน์ $x \in [0, 119]$):
   $$v[x] = \sum_{y=0}^{39} I_{\text{roi}}(y, x)$$
3. Normalize ค่าด้วยค่าสูงสุดของภาพนั้นให้อยู่ในช่วง $[0.0, 1.0]$ เพื่อลดผลกระทบจากความสว่างรวม:
   $$f[x] = \frac{v[x]}{\max_k v[k]}$$

```text
  f[x] (Normalized 120-Bin Profile)
  1.0 | █████████████  ████████████████   <-- Normal: ขอบสว่างต่อเนื่องสม่ำเสมอ
  0.0 +--------------------------------> 0..119

  1.0 | ███████░░░░░░░█████████████████   <-- Crack: เกิดหุบเหว (Valley) ที่รอยแตก
  0.0 +--------------------------------> 0..119
```

#### ขั้นตอนที่ 7: `ANN_MLP` Classification & Hybrid Verdict (`src/classifier.cpp`, `src/dashboard.cpp`)
- **โครงสร้างโมเดล (`cv::ml::ANN_MLP`):** `120` Input → `15` Hidden (`SIGMOID_SYM`) → `2` Output (`Class 0 = Crack/Bad`, `Class 1 = Normal/Good`) ฝึกด้วย `BACKPROP` (`lr = 0.001`, `maxIterations = 3000`)
- **ตรรกะการตัดสินใจ (`DecisionMode`):**
  - `width`: ปกติเมื่อ `seamWidth == 0` หรือ `45 <= seamWidth <= 57`
  - `ai`: ปกติเมื่อ `ANN_MLP` ทำนายเป็น `Class 1`
  - **`hybrid` (ค่าเริ่มต้น — แนะนำ):** ต้องผ่าน **ทั้ง Width Rule และ AI** จึงตัดสินเป็น `Normal`

---

## 4. จุดเด่นทางวิศวกรรม

- **Deterministic Polar Unwrapping:** ใช้ `cv::warpPolar(..., WARP_FILL_OUTLIERS)` แทน `cv::linearPolar` เพื่อจัดการพิกเซลนอกขอบรูปให้เป็น `0` อย่างสม่ำเสมอ ได้ผลลัพธ์คงที่ทุกรอบ
- **Broken-Rim Contour Fallback:** หากหา contour วงกลมปิดไม่เจอ จะ erode `edgeMask` 1 รอบเพื่อเชื่อมขอบที่ขาด 1–2 px อัตโนมัติ (ช่วยให้ตรวจจับ `Good (3).jpg` และ `Good (5).jpg` ได้ครบ)
- **Bounded Auto-Rotation:** จำกัดการหมุนภาพหาขอบไม่เกิน 4 ทิศทาง (0°/90°/180°/270°) ป้องกันโปรแกรมวนลูปไม่สิ้นสุด
- **Dynamic Memory Buffers:** ใช้ `std::vector` สำหรับ Histogram และปรับขนาดภาพเป็น `120×40` ก่อนสกัด feature 120 ค่าทุกครั้ง ป้องกัน buffer overflow
- **Leak-Free Split & Realistic Augmentation:** บันทึกภาพที่ผ่านการเติม noise/blur จริง (`CV_8UC1`) และแบ่ง Train/Test ก่อนทำ Augmentation เฉพาะชุด Train
- **Multi-Class Ready Classifier:** รองรับจำนวนคลาสตามขนาดข้อมูลจริง (`in → hidden → numClasses`) และคืนค่า Confidence scores ของทุกคลาส

---

## 5. โครงสร้างโปรเจค

```text
CrackInspector/
├── CMakeLists.txt
├── docs/
│   └── screenshots/
│       ├── dashboard_crack.jpg
│       └── dashboard_normal.jpg
├── include/
│   ├── detector.hpp       # ROI extraction, warpPolar, Histogram #1, seam width rule
│   ├── dataset.hpp        # Data augmentation (70x), Histogram #2 (120-bin), CSV export
│   ├── classifier.hpp     # OpenCV ANN_MLP wrapper (train/save/load/predict/evaluate)
│   └── dashboard.hpp      # Hybrid decision logic & 1100x620 dashboard renderer
├── src/
│   ├── main.cpp           # CLI: --inspect, --batch, --augment, --train
│   ├── detector.cpp
│   ├── dataset.cpp
│   ├── classifier.cpp
│   └── dashboard.cpp
└── models/
    └── seam_flange_crack.xml   # โมเดล ANN_MLP (120-15-2) ที่เทรนจาก SeamFlangeCrack
```

---

## 6. ความต้องการของระบบและวิธี Build

### Prerequisites
- **Windows x64**
- **Visual Studio 2022 Community** (workload *Desktop development with C++*)
- **OpenCV 4.x** (ทดสอบด้วย `4.14.0`, runtime `x64/vc16`) พร้อมตั้งค่า:
  - `OpenCV_DIR=C:\opencv\build`
  - เพิ่ม `C:\opencv\build\x64\vc16\bin` ลงใน `PATH`
- **CMake 3.16+** (ทดสอบด้วย `4.4.4`)

### Build
```powershell
git clone https://github.com/kittipongz2005/CrackInspector.git
cd CrackInspector
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

ตรวจสอบเวอร์ชันหลัง build:
```powershell
.\build\Release\crack_inspector.exe --version
```

---

## 7. วิธีใช้งาน (CLI Modes & Parameters)

### 1. ตรวจสอบรูปเดี่ยว (`--inspect`)
```powershell
# เปิดหน้าต่าง Result Dashboard
.\build\Release\crack_inspector.exe --inspect `
  --image "path\to\Bad (1).jpg" `
  --model models\seam_flange_crack.xml `
  --mode hybrid

# แบบไม่เปิด GUI และเซฟภาพผลลัพธ์
.\build\Release\crack_inspector.exe --inspect `
  --image "path\to\Bad (1).jpg" `
  --model models\seam_flange_crack.xml `
  --mode hybrid --no-gui --save out\dashboard.jpg
```

### 2. ตรวจสอบทั้งโฟลเดอร์และส่งออก CSV (`--batch`)
```powershell
.\build\Release\crack_inspector.exe --batch `
  --data-dir "path\to\SeamFlangeCrack" `
  --bad-prefix Bad --good-prefix Good `
  --model models\seam_flange_crack.xml `
  --mode hybrid --csv reports\results.csv
```

### 3. เทรนโมเดล `ANN_MLP` ใหม่ (`--train`)
```powershell
# รูปทั้ง 2 กลุ่มอยู่ในโฟลเดอร์เดียวกัน (แยกด้วย prefix ชื่อไฟล์)
.\build\Release\crack_inspector.exe --train `
  --data-dir "path\to\SeamFlangeCrack" `
  --bad-prefix Bad --good-prefix Good `
  --augment --test-ratio 0.25 `
  --model models\seam_flange_crack.xml

# หรือแยกโฟลเดอร์ bad/good และส่งออก feature/label CSV (in.txt, out.txt)
.\build\Release\crack_inspector.exe --train `
  --bad-dir dataset\raw\bad --good-dir dataset\raw\good `
  --augment --export-csv-dir data\csv `
  --model models\custom_model.xml
```

### 4. สร้างภาพ Data Augmentation (`--augment`)
```powershell
.\build\Release\crack_inspector.exe --augment `
  --input "path\to\SeamFlangeCrack" `
  --out dataset\augmented --extract-roi
```

### สรุป Flags ที่สำคัญ

| Flag | ใช้กับโหมด | คำอธิบาย |
|---|---|---|
| `--mode hybrid\|width\|ai` | `inspect`, `batch` | โหมดตัดสินผล (`hybrid` = ผ่านทั้งคู่จึงนับเป็น `Normal`) |
| `--min-width N`, `--max-width N` | `inspect`, `batch` | ช่วงความกว้างปกติ (ค่าเริ่มต้น `45–57`) |
| `--hist-thresh N` | `inspect`, `batch`, `train` | ค่า threshold ของ Histogram #1 (ค่าเริ่มต้น `5000`) |
| `--augment` | `train` | เพิ่มจำนวนข้อมูล `70×` เฉพาะชุด Train เท่านั้น |
| `--test-ratio R` | `train` | สัดส่วนชุด Test ภาพจริง (ค่าเริ่มต้น `0.25`) |
| `--hidden N`, `--iters N`, `--lr R` | `train` | ตั้งค่าโครงข่าย `ANN_MLP` (ค่าเริ่มต้น `15`, `3000`, `0.001`) |
| `--seed N` | `train` | seed สำหรับการสุ่มแบ่งข้อมูลและ augmentation (ค่าเริ่มต้น `42`) |
| `--use-raw` | `train` | ใช้ภาพเต็มโดยไม่ผ่านขั้นตัด ROI |

---

## 8. ผลการทดสอบและการประเมินผล (Evaluation)

### การสกัด ROI และความเสถียร
- **ROI Extraction (`SeamFlangeCrack`, 16 รูป):** สำเร็จ **`16/16`** (กู้ `Good (3).jpg` และ `Good (5).jpg` ด้วย broken-rim erode fallback)
- **Determinism:** รันซ้ำได้ผลลัพธ์ตรงกัน `100%`
- **Train Split (Augmented):** `100.00% (770/770)` (จากภาพต้นฉบับ 11 รูป: `Bad` 7, `Good` 4 × `70` augmented/รูป)
- **Held-out Raw Test Split (`AI` อย่างเดียว):** `80.00% (4/5)` (`Bad` 3, `Good` 2 — `AI` พลาด `Bad (1).jpg`)

### เปรียบเทียบโหมดตัดสินผล (ทั้งชุดข้อมูล 16 รูป*)

| โหมดตัดสินผล | ความแม่นยำ | ข้อสังเกต |
|---|---|---|
| `width` อย่างเดียว (`45–57` หรือ `0`) | `68.75% (11/16)` | จับรอยแตกที่ทำให้ขอบกว้างผิดปกติได้ (เช่น `Bad (1)`) แต่พลาดรอยแตกที่ขอบความกว้างยังอยู่ในเกณฑ์ |
| `ai` อย่างเดียว (`ANN_MLP`) | `93.75% (15/16)` | จับลักษณะรอยแตกบน Histogram 120 มิติได้แม่นยำ (`Bad (3),(4),(6),(8),(10)`) แต่พลาด `Bad (1)` |
| **`hybrid` (Width Rule AND AI)** | **`100.00% (16/16)`** | ผสานจุดแข็งของกฎเรขาคณิตและ Neural Network ได้สมบูรณ์ |

*\*หมายเหตุ: ในการทดสอบทั้งชุดข้อมูล 16 รูป มี 11 รูปที่อยู่ในชุด Train และ 5 รูปที่เป็น Held-out Test*

---

## 9. ข้อจำกัดและแนวทางต่อยอด

- ชุดข้อมูล `SeamFlangeCrack` มีภาพต้นฉบับเพียง **16 รูป** ค่า Test accuracy จึงอาจเปลี่ยนได้ตาม `--seed` ควรเก็บภาพจริงจากสายการผลิตเพิ่มก่อนนำไปใช้งานจริง
- สำหรับอาการ **`SeamInsideNoPowder`** กฎความกว้าง `width == 0 -> Normal` ไม่เหมาะใช้งานโดยตรง เพราะอาการไม่มีแป้งทำให้ขอบ seam หาย (`w=0` ในรูป `No *.jpg` เกือบทั้งหมด) แนะนำให้เทรนโมเดลแยกด้วย `--bad-prefix No` และทดสอบด้วย `--mode ai`
- **แนวทางอัปเกรดเชิงลึก (Future Work):** เพิ่มการบันทึกภาพกราฟ **Projection Histogram** (`H[x]` และ `f[x]`) และ **Confidence Distribution** ออกมาเป็นรูปภาพอัตโนมัติในโหมด `--inspect` / `--batch` เพื่อประกอบการวิเคราะห์ค่า `--hist-thresh` ในสายการผลิตจริง
