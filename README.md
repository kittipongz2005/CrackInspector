# CrackInspector

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14.0-5C3EE8?logo=opencv&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows&logoColor=white)

ระบบ **ตรวจจับรอยแตกและข้อบกพร่องบริเวณขอบตะเข็บฝากระป๋องอัตโนมัติ (Automated Can-Seam & Flange Crack Inspection)** พัฒนาด้วย **C++17 / OpenCV (`ANN_MLP`) / CMake** ผสาน **การประมวลผลภาพเชิงเรขาคณิต (Sobel, Contour, Hu Moments, Polar Unwrapping, Vertical Projection Histogram)** เข้ากับ **Artificial Neural Network (`ANN_MLP`)** เพื่อคัดกรองชิ้นงานแบบ **Hybrid Decision** พร้อมส่งออกภาพขั้นตอนกลางและกราฟ **Histogram** ทุกขั้น

---

## สารบัญ

1. [ที่มาของปัญหาและแหล่งอ้างอิง (Origin & References)](#1-ที่มาของปัญหาและแหล่งอ้างอิง-origin--references)
2. [ตัวอย่างผลลัพธ์รวม (Result Dashboard)](#2-ตัวอย่างผลลัพธ์รวม-result-dashboard)
3. [ขั้นตอนการทำงานแยกทีละขั้น + กราฟ Histogram จริง (Step-by-Step Pipeline)](#3-ขั้นตอนการทำงานแยกทีละขั้น--กราฟ-histogram-จริง-step-by-step-pipeline)
4. [จุดเด่นทางวิศวกรรม](#4-จุดเด่นทางวิศวกรรม)
5. [โครงสร้างโปรเจค](#5-โครงสร้างโปรเจค)
6. [ความต้องการของระบบและวิธี Build](#6-ความต้องการของระบบและวิธี-build)
7. [วิธีใช้งาน (CLI Modes & Parameters)](#7-วิธีใช้งาน-cli-modes--parameters)
8. [ผลการทดสอบและการประเมินผล (Evaluation)](#8-ผลการทดสอบและการประเมินผล-evaluation)
9. [ข้อจำกัดและแนวทางต่อยอด](#9-ข้อจำกัดและแนวทางต่อยอด)

---

## 1. ที่มาของปัญหาและแหล่งอ้างอิง (Origin & References)

### 1.1 ที่มาของโจทย์และชุดข้อมูล (Problem & Dataset Provenance)
- **ปัญหาในสายการผลิต (Industrial Problem):** ในอุตสาหกรรมบรรจุภัณฑ์กระป๋อง (Can Manufacturing / Food & Beverage QC) ความเสียหายบริเวณขอบตะเข็บฝา (**Seam / Flange Crack**) หรือการพ่นสารซีลไม่ครบ (**Seam Inside No Powder**) ส่งผลต่อการรั่วซึมและการปนเปื้อน ซึ่งตรวจด้วยสายตาได้ยากเมื่อไลน์ผลิตเดินเร็ว
- **ชุดข้อมูลที่ใช้ (`SeamFlangeCrack` & `SeamInsideNoPowder`):**
  - พัฒนาและทดสอบจากชุดภาพมาตรฐานอุตสาหกรรมงานตรวจรอยแตกขอบกระป๋อง **`SeamFlangeCrack`** (ภาพต้นฉบับ 16 ภาพ: `Bad (1)–(10)` ที่มีรอยแตก/ขอบผิดปกติ และ `Good (1)–(6)` ชิ้นงานปกติ) รวมถึงชุด **`SeamInsideNoPowder`**
  - *หมายเหตุ:* Repository นี้ไม่รวมไฟล์ภาพต้นฉบับ (`SeamFlangeCrack/`, `SeamInsideNoPowder/`) เพื่อลดขนาดรีโป แต่มีระบบ **Leak-Free Split + Data Augmentation (70×)** ในตัว (`src/dataset.cpp`), ภาพผลลัพธ์ทุกขั้นตอน (`docs/steps/`), และไฟล์โมเดลที่เทรนแล้ว (`models/seam_flange_crack.xml`)

### 1.2 เอกสารและทฤษฎีอ้างอิง (Algorithmic & Library References)

| ขั้นตอนในระบบ | ทฤษฎี / อัลกอริทึม | แหล่งอ้างอิง |
| :--- | :--- | :--- |
| **Core Vision & ML Engine** | **OpenCV 4.14.0** (`core`, `imgproc`, `imgcodecs`, `highgui`, `ml`) | Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools. |
| **Edge Magnitude** | **Sobel Gradient Operator** ($3\times 3$ $G_x, G_y$) | Sobel, I., & Feldman, G. (1968). *A 3×3 Isotropic Gradient Operator for Image Processing*. |
| **Contour Extraction** | **Topological Border Following (`cv::findContours`)** | Suzuki, S., & Abe, K. (1985). *Topological structural analysis of digitized binary images by border following*, CVGIP, 30(1), 32–46. |
| **Shape Validation** | **Hu Invariant Moments (`cv::HuMoments`)** | Hu, M.-K. (1962). *Visual pattern recognition by moment invariants*, IRE Trans. on Information Theory, 8(2), 179–187. |
| **Polar Transformation** | **Linear Polar Unwrapping (`cv::warpPolar`)** | แปลงพิกัดเชิงขั้วเพื่อคลี่ขอบฝาวงกลมให้เป็นแถบแนวตรงสำหรับวิเคราะห์รอบวง |
| **ROI & Feature Vector** | **Vertical Integral Projection Histogram** | รวมความเข้มพิกเซลรายคอลัมน์เพื่อระบุขอบเขต ROI (`histThreshold`) และสร้างเวกเตอร์ 120 มิติ |
| **Neural Classifier** | **Multilayer Perceptron (`cv::ml::ANN_MLP`, `BACKPROP`)** | Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*, Nature, 323, 533–536. |

---

## 2. ตัวอย่างผลลัพธ์รวม (Result Dashboard)

| พบความเสียหาย (`Crack Found`) | ชิ้นงานปกติ (`Normal`) |
| :---: | :---: |
| ![Crack Found Dashboard](docs/screenshots/dashboard_crack.jpg) | ![Normal Dashboard](docs/screenshots/dashboard_normal.jpg) |

*หน้าต่าง `Result Dashboard` ขนาด `1100×620` แสดงผลตรวจจากกฎความกว้างขอบ (`Width`), ผลทำนายโมเดล (`AI Class` + `Confidence`), องศาหมุนอัตโนมัติ (`Rot`) และภาพประกอบ 4 ช่อง — หรือใช้ flag `--save-steps` เพื่อแยกภาพทุกขั้นออกมาดูแบบไม่บีบสัดส่วนตามหัวข้อถัดไป*

---

## 3. ขั้นตอนการทำงานแยกทีละขั้น + กราฟ Histogram จริง (Step-by-Step Pipeline)

```mermaid
flowchart LR
    A["1. Input + BBox"] --> B["2. Gaussian Blur + Sobel Mask"]
    B --> C["3. True 1:1 Lid Crop + Auto-Rotate"]
    C --> D["4. warpPolar Unwrap"]
    D --> E["5. Histogram #1 -> ROI & Width"]
    E --> F["6. Extracted ROI (120x40)"]
    E --> G["Width Rule (45-57 or 0)"]
    F --> H["7. Histogram #2 (120-Bin) -> ANN_MLP"]
    G --> I["Hybrid Verdict"]
    H --> I
```

ด้านล่างคือภาพจริงที่โปรแกรม export ออกมาผ่านโหมด `--save-steps` และ `--compare` เพื่อเทียบให้เห็นความแตกต่างชัดเจนระหว่าง **ชิ้นงานปกติ (`Good (1).jpg`)** กับ **ชิ้นงานมีรอยแตก (`Bad (10).jpg`, `Bad (1).jpg`)**:

### ขั้นที่ 1: Input & Circular Lid Localization (`01_input_bbox.png`)
ลดสัญญาณรบกวนด้วย `GaussianBlur (5×5)` แปลงเป็น Grayscale แล้วจับกรอบ Bounding Box ของฝากระป๋องด้วย Contour Area (`>= 1000 px²`) และ Hu Moment ตัวที่ 1 (`hu[0] < 0.25`)

| ปกติ (`Good (1).jpg`) | มีรอยแตก (`Bad (10).jpg`) |
| :---: | :---: |
| ![Normal Step 1](docs/steps/normal/01_input_bbox.png) | ![Crack Step 1](docs/steps/crack/01_input_bbox.png) |

---

### ขั้นที่ 2: Sobel Edge Magnitude & Contour Mask (`02_sobel_edges.png`)
คำนวณ Gradient ด้วย `Sobel 3×3` (`0.5*|Gx| + 0.5*|Gy|`) แล้วทำ `THRESH_BINARY_INV` ที่ค่า `30.0` เพื่อให้ขอบฝาเป็นสีดำบนพื้นขาว (หากขอบขาด 1–2 px ระบบจะทำ `cv::erode` `MORPH_ELLIPSE 3×3` เชื่อมขอบอัตโนมัติ)

| ปกติ (`Good (1).jpg`) | มีรอยแตก (`Bad (10).jpg`) |
| :---: | :---: |
| ![Normal Step 2](docs/steps/normal/02_sobel_edges.png) | ![Crack Step 2](docs/steps/crack/02_sobel_edges.png) |

---

### ขั้นที่ 3: Cropped Lid — สัดส่วนจริง 1:1 & Auto-Rotation (`03_cropped_lid.png`)
ตัดเฉพาะฝาตาม Bounding Box ด้วยสัดส่วนจริงไม่ถูกบีบ พร้อมระบบหมุนทีละ `90°` อัตโนมัติ (สูงสุด 4 ทิศ) หากช่วงรอยต่อตกขอบภาพ

| ปกติ (`Good (1).jpg`, `Rot: 90 deg`) | มีรอยแตก (`Bad (10).jpg`, `Rot: 90 deg`) |
| :---: | :---: |
| ![Normal Step 3](docs/steps/normal/03_cropped_lid.png) | ![Crack Step 3](docs/steps/crack/03_cropped_lid.png) |

---

### ขั้นที่ 4: Polar Unwrapping & Rim Extraction (`04_polar_unwrap.png`)
คลี่ขอบวงกลมของฝากระป๋องด้วย `cv::warpPolar(..., WARP_FILL_OUTLIERS)` แล้วเลือกแถบขอบนอกสุดกว้าง `50 px` (กรอบสีฟ้า) มาหมุนวางแนวนอนเป็น `Edge Strip`

| ปกติ (`Good (1).jpg`) | มีรอยแตก (`Bad (10).jpg`) |
| :---: | :---: |
| ![Normal Step 4](docs/steps/normal/04_polar_unwrap.png) | ![Crack Step 4](docs/steps/crack/04_polar_unwrap.png) |

---

### ขั้นที่ 5: Projection Histogram #1 — ตัด ROI และตรวจกฎความกว้าง (`05_histogram1_roi.png`)
รวมความเข้มแสงแนวตั้งในแต่ละคอลัมน์ของ `Edge Strip` สูง `50 px`:
$$H[x] = \sum_{y=0}^{49} I(y, x)$$
แล้วตัดเกณฑ์ด้วย `--hist-thresh = 5000` (เส้นประสีแดง) เพื่อหาจุดเริ่มต้น `xLeft` และจุดสิ้นสุด `xRight` ของรอยต่อ พร้อมคำนวณความกว้าง **`seamWidth` (`w = xRight - xLeft`)** เพื่อใช้ใน **Width Rule (`45 <= w <= 57` หรือ `w == 0`)**

| ปกติ (`Good (1).jpg`, `w = 55 px — OK`) | ขอบกว้างผิดปกติ (`Bad (1).jpg`, `w = 58 px — CRACK`) |
| :---: | :---: |
| ![Normal Histogram 1](docs/steps/normal/05_histogram1_roi.png) | ![Crack Width Histogram 1](docs/steps/crack_width/05_histogram1_roi.png) |

*สังเกตว่าเมื่อ `w = 58` เกินช่วง `45–57` ระบบ **Width Rule** จับเป็น **`CRACK`** ได้ทันที แม้โมเดล AI จะพลาดภาพนี้ (`conf = 0.90`)*

---

### ขั้นที่ 6: Extracted Seam Surface ROI (`06_roi_surface.png`)
ภาพ ROI ที่ถูกตัดตามช่วง `[xLeft, xRight]` — เห็นชัดว่าในชิ้นงาน `Bad (10).jpg` แม้ความกว้างขอบจะผ่านเกณฑ์ (`w = 55 px`) แต่มี **เส้นรอยแตกแนวตั้ง** ปรากฏชัดเจนกลางภาพ ROI:

| ปกติ (`Good (1).jpg`, `55×50 px`) | มีรอยแตก (`Bad (10).jpg`, `55×50 px`) |
| :---: | :---: |
| ![Normal ROI](docs/steps/normal/06_roi_surface.png) | ![Crack ROI](docs/steps/crack/06_roi_surface.png) |

---

### ขั้นที่ 7: Projection Histogram #2 — 120-Bin Vector & `ANN_MLP` (`07_histogram2_120bin.png`)
ก่อนเข้า `ANN_MLP (120 → 15 → 2)` ระบบย่อ ROI เป็น **`120 × 40` px**, รวมความเข้มแสงแนวตั้ง `v[x]` (`0..119`), แล้ว Normalize ด้วยค่าสูงสุด:
$$f[x] = \frac{v[x]}{\max_k v[k]} \in [0.0, 1.0]$$

| ปกติ (`Good (1)` → `Class 1`, `conf=0.97`) | มีรอยแตก (`Bad (10)` → `Class 0`, `conf=1.05`) |
| :---: | :---: |
| ![Normal 120-bin](docs/steps/normal/07_histogram2_120bin.png) | ![Crack 120-bin](docs/steps/crack/07_histogram2_120bin.png) |

#### กราฟเปรียบเทียบตรงๆ (`Normal` vs `Crack`, ทั้งคู่ `w = 55 px`):
![120-Bin Comparison](docs/steps/compare_120bin_normal_vs_crack.png)
*จากกราฟซ้อนทับจะเห็น **หุบเหวความเข้มแสง (Sharp Valley)** ของ `Bad (10).jpg` (เส้นสีแดงบริเวณ bin ~52) ซึ่งเกิดจากเส้นรอยแตกกลาง ROI ทำให้ **`ANN_MLP` แยก `Class 0 (Crack)` ออกได้อย่างแม่นยำ** แม้ความกว้าง `w = 55` จะเท่ากับชิ้นงานปกติ*

---

## 4. จุดเด่นทางวิศวกรรม

- **Deterministic Polar Unwrapping:** ใช้ `cv::warpPolar(..., WARP_FILL_OUTLIERS)` แทน `cv::linearPolar` เพื่อจัดการพิกเซลนอกขอบรูปให้เป็น `0` อย่างสม่ำเสมอ ได้ผลลัพธ์คงที่ทุกรอบ
- **Broken-Rim Contour Fallback:** หากหา contour วงกลมปิดไม่เจอ จะ erode `edgeMask` 1 รอบเพื่อเชื่อมขอบที่ขาด 1–2 px อัตโนมัติ (กู้ `Good (3).jpg` และ `Good (5).jpg` ได้ครบ)
- **Bounded Auto-Rotation:** จำกัดการหมุนภาพหาขอบไม่เกิน 4 ทิศทาง (0°/90°/180°/270°) ป้องกันโปรแกรมวนลูปไม่สิ้นสุด
- **Leak-Free Split & 70× Augmentation (`src/dataset.cpp`):** แบ่ง Train/Test ก่อนแล้วจึงทำ Augmentation เฉพาะฝั่ง Train (`7 geometric × 10 noise/blur = 70 รูป/ภาพ`) ป้องกัน Data Leakage
- **Step & Histogram Diagnostics:** รองรับ `--save-steps` ส่งออกภาพ 7 ขั้นตอนสัดส่วนจริงพร้อมกราฟ Histogram และ `--compare` พล็อตเทียบ 120-bin profile ของ 2 ภาพได้จาก CLI ตรงๆ

---

## 5. โครงสร้างโปรเจค

```text
CrackInspector/
├── CMakeLists.txt
├── docs/
│   ├── screenshots/
│   │   ├── dashboard_crack.jpg
│   │   └── dashboard_normal.jpg
│   └── steps/
│       ├── compare_120bin_normal_vs_crack.png
│       ├── normal/                 # 01_input_bbox.png .. 07_histogram2_120bin.png
│       ├── crack/                  # 01_input_bbox.png .. 07_histogram2_120bin.png
│       └── crack_width/            # 05_histogram1_roi.png (w=58 width fail)
├── include/
│   ├── detector.hpp                # ROI extraction, Sobel, warpPolar, Histogram #1
│   ├── dataset.hpp                 # 70x Augmentation, Histogram #2 (120-bin), CSV export
│   ├── classifier.hpp              # OpenCV ANN_MLP wrapper (train/save/load/predict/eval)
│   └── dashboard.hpp               # Hybrid decision, dashboard & step/histogram renderers
├── src/
│   ├── main.cpp                    # CLI: --inspect, --batch, --augment, --train, --compare
│   ├── detector.cpp
│   ├── dataset.cpp
│   ├── classifier.cpp
│   └── dashboard.cpp
└── models/
    └── seam_flange_crack.xml       # โมเดล ANN_MLP (120-15-2) ที่เทรนจาก SeamFlangeCrack
```

---

## 6. ความต้องการของระบบและวิธี Build

- **Windows x64**
- **Visual Studio 2022 Community** (*Desktop development with C++*)
- **OpenCV 4.x** (ทดสอบด้วย `4.14.0`, `x64/vc16`) พร้อมตั้งค่า `OpenCV_DIR=C:\opencv\build` และเพิ่ม `C:\opencv\build\x64\vc16\bin` ลงใน `PATH`
- **CMake 3.16+**

```powershell
git clone https://github.com/kittipongz2005/CrackInspector.git
cd CrackInspector
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

---

## 7. วิธีใช้งาน (CLI Modes & Parameters)

### 1. ตรวจสอบรูปเดี่ยว & ส่งออกภาพทุกขั้น (`--inspect`, `--save-steps`)
```powershell
# เปิดหน้าต่าง Result Dashboard
.\build\Release\crack_inspector.exe --inspect `
  --image "path\to\Bad (10).jpg" `
  --model models\seam_flange_crack.xml `
  --mode hybrid

# เซฟทั้ง Dashboard และรูปแยกทุกขั้นตอน + กราฟ Histogram (ไม่ต้องเปิด GUI)
.\build\Release\crack_inspector.exe --inspect `
  --image "path\to\Bad (10).jpg" `
  --model models\seam_flange_crack.xml `
  --mode hybrid --no-gui `
  --save out\dashboard.jpg `
  --save-steps out\steps
```

### 2. เปรียบเทียบ 120-Bin Histogram ของ 2 ภาพ (`--compare`)
```powershell
.\build\Release\crack_inspector.exe --compare `
  --good "path\to\Good (1).jpg" `
  --bad "path\to\Bad (10).jpg" `
  --save out\compare_120bin.png
```

### 3. ตรวจสอบทั้งโฟลเดอร์และส่งออก CSV (`--batch`)
```powershell
.\build\Release\crack_inspector.exe --batch `
  --data-dir "path\to\SeamFlangeCrack" `
  --bad-prefix Bad --good-prefix Good `
  --model models\seam_flange_crack.xml `
  --mode hybrid --csv reports\results.csv
```

### 4. เทรนโมเดล `ANN_MLP` ใหม่ & Data Augmentation (`--train`, `--augment`)
```powershell
.\build\Release\crack_inspector.exe --train `
  --data-dir "path\to\SeamFlangeCrack" `
  --bad-prefix Bad --good-prefix Good `
  --augment --test-ratio 0.25 `
  --model models\seam_flange_crack.xml
```

### สรุป Flags ที่สำคัญ

| Flag | ใช้กับโหมด | คำอธิบาย |
|---|---|---|
| `--mode hybrid\|width\|ai` | `inspect`, `batch` | โหมดตัดสินผล (`hybrid` = ผ่านทั้งคู่จึงนับเป็น `Normal`) |
| `--save-steps <dir>` | `inspect` | เซฟภาพแยก 7 ขั้นตอน (`01_input_bbox.png` .. `07_histogram2_120bin.png`) |
| `--min-width N`, `--max-width N` | `inspect`, `batch` | ช่วงความกว้างปกติ (ค่าเริ่มต้น `45–57`) |
| `--hist-thresh N` | `inspect`, `batch`, `train`, `compare` | ค่า threshold ของ Histogram #1 (ค่าเริ่มต้น `5000`) |
| `--augment` | `train` | เพิ่มจำนวนข้อมูล `70×` เฉพาะชุด Train เท่านั้น |
| `--test-ratio R` | `train` | สัดส่วนชุด Test ภาพจริง (ค่าเริ่มต้น `0.25`) |
| `--hidden N`, `--iters N`, `--lr R` | `train` | ตั้งค่าโครงข่าย `ANN_MLP` (ค่าเริ่มต้น `15`, `3000`, `0.001`) |
| `--seed N` | `train` | seed สำหรับการสุ่มแบ่งข้อมูลและ augmentation (ค่าเริ่มต้น `42`) |

---

## 8. ผลการทดสอบและการประเมินผล (Evaluation)

- **ROI Extraction (`SeamFlangeCrack`, 16 รูป):** สำเร็จ **`16/16`** (กู้ `Good (3).jpg` และ `Good (5).jpg` ด้วย broken-rim erode fallback)
- **Determinism:** รันซ้ำได้ผลลัพธ์ตรงกัน `100%`
- **Train Split (Augmented):** `100.00% (770/770)` (จากภาพต้นฉบับ 11 รูป: `Bad` 7, `Good` 4 × `70` augmented/รูป)
- **Held-out Raw Test Split (`AI` อย่างเดียว):** `80.00% (4/5)` (`Bad` 3, `Good` 2 — `AI` พลาด `Bad (1).jpg`)

| โหมดตัดสินผล (ทั้งชุดข้อมูล 16 รูป*) | ความแม่นยำ | ข้อสังเกต |
|---|---|---|
| `width` อย่างเดียว (`45–57` หรือ `0`) | `68.75% (11/16)` | จับรอยแตกที่ทำให้ขอบกว้างผิดปกติได้ (เช่น `Bad (1)`, `w=58`) แต่พลาดรอยแตกในขอบความกว้างปกติ |
| `ai` อย่างเดียว (`ANN_MLP`) | `93.75% (15/16)` | จับหุบเหวรอยแตกบน Histogram 120 มิติได้แม่นยำ (`Bad (3),(4),(6),(8),(10)`) แต่พลาด `Bad (1)` |
| **`hybrid` (Width Rule AND AI)** | **`100.00% (16/16)`** | ผสานจุดแข็งของกฎเรขาคณิตและ Neural Network ได้สมบูรณ์ |

*\*หมายเหตุ: ในการทดสอบทั้งชุดข้อมูล 16 รูป มี 11 รูปที่อยู่ในชุด Train และ 5 รูปที่เป็น Held-out Test*

---

## 9. ข้อจำกัดและแนวทางต่อยอด

- ชุดข้อมูล `SeamFlangeCrack` มีภาพต้นฉบับเพียง **16 รูป** ค่า Test accuracy จึงอาจเปลี่ยนได้ตาม `--seed` ควรเก็บภาพจริงจากสายการผลิตเพิ่มก่อนนำไปใช้งานจริง
- สำหรับอาการ **`SeamInsideNoPowder`** กฎความกว้าง `width == 0 -> Normal` ไม่เหมาะใช้งานโดยตรง เพราะอาการไม่มีแป้งทำให้ขอบ seam หาย (`w=0` ในรูป `No *.jpg` เกือบทั้งหมด) แนะนำให้เทรนโมเดลแยกด้วย `--bad-prefix No` และทดสอบด้วย `--mode ai`
