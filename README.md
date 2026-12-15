# CrackInspector

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14.0-5C3EE8?logo=opencv&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows&logoColor=white)

ระบบ **ตรวจจับรอยแตกฝากระป๋องอัตโนมัติ (Automated Can-Seam Crack Inspection)** ที่เขียนด้วย **C++17 / OpenCV / CMake** ผสานการประมวลผลภาพ (Contour, Hu Moments, Polar Unwrapping, Projection Profile) เข้ากับโมเดล **Artificial Neural Network (`ANN_MLP`)** และแสดงผลผ่านหน้าต่าง **Result Dashboard**

---

## ตัวอย่างผลลัพธ์ (Result Dashboard)

| พบความเสียหาย (`Crack Found`) | ชิ้นงานปกติ (`Normal`) |
| :---: | :---: |
| ![Crack Found Dashboard](docs/screenshots/dashboard_crack.jpg) | ![Normal Dashboard](docs/screenshots/dashboard_normal.jpg) |

*Dashboard แสดงผลตรวจสอบความกว้างขอบ (`Width Rule`), ผลทำนายจากโมเดล `ANN_MLP` (`AI Class` + `Confidence`), มุมหมุนอัตโนมัติ (`Rot`) และภาพประกอบ 4 ช่อง: `Input View (Raw)`, `Cropped Detect Ref`, `Surface Analysis (ROI)`, `Edge Strip`*

---

## ภาพรวมการทำงาน (Pipeline)

```mermaid
flowchart LR
    A["Input Image"] --> B["Gaussian Blur + Grayscale"]
    B --> C["Sobel Edge + Threshold"]
    C --> D["findContours + Hu Moments"]
    D --> E["Fallback: Erode Edge Mask (if broken rim)"]
    E --> F["warpPolar Unwrap + Auto-Rotate (max 4 steps)"]
    F --> G["Vertical Projection Histogram -> ROI & Seam Width"]
    G --> H["Width Rule (45-57 or 0)"]
    G --> I["120-bin Feature -> ANN_MLP (120-15-2)"]
    H --> J["Hybrid Verdict & Result Dashboard"]
    I --> J
```

### ความสามารถหลักของระบบ

| ส่วนประกอบ | หน้าที่ | โมดูล |
|---|---|---|
| **Seam & ROI Detector** | หาขอบ Sobel, `findContours`, กรองวัตถุทรงกลมด้วย Hu Moments, คลี่ขอบด้วย `warpPolar`, หมุนภาพอัตโนมัติ และตัด ROI พร้อมวัดความกว้างขอบ | `include/detector.hpp`, `src/detector.cpp` |
| **Dataset & Feature Pipeline** | ทำ Data Augmentation (shift / rotate / Gaussian noise / blur) และสกัด Vertical Projection Feature 120 ค่า (normalize 0–1) พร้อมส่งออก CSV | `include/dataset.hpp`, `src/dataset.cpp` |
| **ANN_MLP Classifier** | เทรน/โหลด/บันทึกโมเดล `cv::ml::ANN_MLP`, ทำนายคลาสพร้อมคะแนน Confidence และคำนวณ Accuracy + Confusion Matrix | `include/classifier.hpp`, `src/classifier.cpp` |
| **Hybrid Verdict & Dashboard** | ผสานกฎความกว้างขอบกับผลจาก `ANN_MLP` และแสดงผลบนหน้าต่าง Result Dashboard (1100×620) | `include/dashboard.hpp`, `src/dashboard.cpp`, `src/main.cpp` |

---

## โครงสร้างโปรเจค

```text
CrackInspector/
├── CMakeLists.txt
├── docs/
│   └── screenshots/
│       ├── dashboard_crack.jpg
│       └── dashboard_normal.jpg
├── include/
│   ├── detector.hpp       # ROI extraction, warpPolar, seam width rule
│   ├── dataset.hpp        # Data augmentation, 120-bin feature extraction, CSV export
│   ├── classifier.hpp     # OpenCV ANN_MLP wrapper (train/save/load/predict/evaluate)
│   └── dashboard.hpp      # Hybrid decision logic & 1100x620 dashboard renderer
├── src/
│   ├── main.cpp           # CLI: --inspect, --batch, --augment, --train
│   ├── detector.cpp
│   ├── dataset.cpp
│   ├── classifier.cpp
│   └── dashboard.cpp
└── models/
    └── seam_flange_crack.xml   # โมเดล ANN_MLP ที่เทรนจากชุดข้อมูล SeamFlangeCrack
```

---

## จุดเด่นทางวิศวกรรม

- **Deterministic Polar Unwrapping:** ใช้ `cv::warpPolar(..., WARP_FILL_OUTLIERS)` แทน `cv::linearPolar` เพื่อจัดการพิกเซลนอกขอบรูปให้เป็น `0` อย่างสม่ำเสมอ ได้ผลลัพธ์คงที่ทุกรอบ
- **Broken-Rim Contour Fallback:** หากหา contour วงกลมปิดไม่เจอ จะ erode `edgeMask` (ขอบดำบนพื้นขาว) 1 รอบเพื่อเชื่อมขอบที่ขาด 1–2 px อัตโนมัติ (ช่วยให้ตรวจจับ `Good (3).jpg` และ `Good (5).jpg` ได้ครบ)
- **Bounded Auto-Rotation:** จำกัดการหมุนภาพหาขอบไม่เกิน 4 ทิศทาง (0°/90°/180°/270°) ป้องกันโปรแกรมวนลูปไม่สิ้นสุด
- **Dynamic Memory Buffers:** ใช้ `std::vector` สำหรับ Histogram และปรับขนาดภาพเป็น `120x40` ก่อนสกัด feature 120 ค่าทุกครั้ง ป้องกัน buffer overflow
- **Realistic Data Augmentation & Leak-Free Split:** บันทึกภาพที่ผ่านการเติม noise/blur จริง (`CV_8UC1`) และแบ่งชุด Train/Test ก่อนทำ Augmentation เฉพาะฝั่ง Train เพื่อป้องกัน Data Leakage
- **Multi-Class Ready Classifier:** รองรับจำนวนคลาสตามขนาดข้อมูลจริง (`in → hidden → numClasses`) และคืนค่า Confidence scores ของทุกคลาส

---

## ความต้องการของระบบ (Prerequisites)

- **Windows x64**
- **Visual Studio 2022 Community** (workload *Desktop development with C++*)
- **OpenCV 4.x** (ทดสอบด้วย `4.14.0`, runtime `x64/vc16`) พร้อมตั้งค่า:
  - `OpenCV_DIR=C:\opencv\build`
  - เพิ่ม `C:\opencv\build\x64\vc16\bin` ลงใน `PATH`
- **CMake 3.16+** (ทดสอบด้วย `4.4.4`)

---

## วิธี Build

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

## วิธีใช้งาน (CLI Modes)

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

### สรุปตัวเลือกที่สำคัญ

| Flag | ใช้กับโหมด | คำอธิบาย |
|---|---|---|
| `--mode hybrid\|width\|ai` | `inspect`, `batch` | โหมดตัดสินผล (`hybrid` = ผ่านทั้งคู่จึงนับเป็น `Normal`) |
| `--min-width N`, `--max-width N` | `inspect`, `batch` | ช่วงความกว้างปกติ (ค่าเริ่มต้น `45–57`) |
| `--hist-thresh N` | `inspect`, `batch`, `train` | ค่า threshold ของ Histogram (ค่าเริ่มต้น `5000`) |
| `--augment` | `train` | เพิ่มจำนวนข้อมูลเฉพาะชุด Train เท่านั้น |
| `--test-ratio R` | `train` | สัดส่วนชุด Test ภาพจริง (ค่าเริ่มต้น `0.25`) |
| `--hidden N`, `--iters N`, `--lr R` | `train` | ตั้งค่าโครงข่าย `ANN_MLP` (ค่าเริ่มต้น `15`, `3000`, `0.001`) |
| `--seed N` | `train` | seed สำหรับการสุ่มแบ่งข้อมูลและ augmentation (ค่าเริ่มต้น `42`) |
| `--use-raw` | `train` | ใช้ภาพเต็มโดยไม่ผ่านขั้นตัด ROI |

---

## ผลการทดสอบ (`SeamFlangeCrack`, 16 รูป)

- **การสกัด ROI:** สำเร็จ **`16/16`** รูป (กู้ `Good (3).jpg` และ `Good (5).jpg` ด้วย broken-rim fallback)
- **ความนิ่งของผลลัพธ์ (Determinism):** รันซ้ำได้ผลเหมือนกัน 100%
- **Train split (augmented):** `100.00% (770/770)` (จาก 11 รูป: Bad 7, Good 4 × 70 augmented/รูป)
- **Held-out raw Test split (AI อย่างเดียว):** `80.00% (4/5)` (Bad 3, Good 2 — AI พลาด `Bad (1).jpg`)

| โหมดตัดสิน (ทั้งโฟลเดอร์ 16 รูป*) | ผลลัพธ์ |
|---|---|
| `width` อย่างเดียว (`45–57` หรือ `0`) | `68.75% (11/16)` |
| `ai` อย่างเดียว (`ANN_MLP`) | `93.75% (15/16)` |
| **`hybrid` (Width Rule AND AI)** | **`100.00% (16/16)`** *(Width rule จับ `Bad (1)` ได้ / AI จับ `Bad (3),(4),(6),(8),(10)` ได้)* |

*\*หมายเหตุ: ในการทดสอบทั้งโฟลเดอร์ 16 รูป มี 11 รูปที่อยู่ในชุด Train และ 5 รูปที่เป็น Held-out Test*

---

## ข้อจำกัดและแนวทางต่อยอด

- ชุดข้อมูล `SeamFlangeCrack` มีภาพต้นฉบับเพียง **16 รูป** ค่า Test accuracy จึงอาจเปลี่ยนได้ตาม `--seed` ควรเก็บภาพจริงเพิ่มก่อนนำไปใช้กับงาน QC จริง
- สำหรับอาการ **`SeamInsideNoPowder`** กฎความกว้าง `width == 0 -> Normal` ไม่เหมาะใช้งานโดยตรง เพราะอาการไม่มีแป้งทำให้ขอบ seam หาย (`w=0` ในรูป `No *.jpg` เกือบทั้งหมด) แนะนำให้เทรนโมเดลแยกด้วย `--bad-prefix No` และทดสอบด้วย `--mode ai`
- Repository นี้ไม่รวมไฟล์ภาพต้นฉบับ (`SeamFlangeCrack/`, `SeamInsideNoPowder/`) เพื่อลดขนาด repo
