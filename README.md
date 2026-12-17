# garbage-yolo: AI Robotics Garbage Classification & Grasping (YOLOv11-OBB)

![Demo](demo.gif)

這是一個專為**機器手臂平行雙指夾爪 (Parallel Gripper)** 設計的 **YOLOv11-OBB (Oriented Bounding Box，旋轉邊界框)** 垃圾辨識與抓取姿態預測系統。

系統直接在機器人真實俯瞰視角（鳥瞰、純黑工作台桌面）上進行端到端訓練，輸出帶有**平面旋轉姿態角度 ($\text{Yaw}, \theta$)**、中心抓取點與長短軸的旋轉邊界框，提供機械手臂最即時且精準的抓取資訊。

專案資料集已全面託管於 Hugging Face：🤗 [**`0326BlueW/robotic-garbage-obb`**](https://huggingface.co/datasets/0326BlueW/robotic-garbage-obb)，並以 Git Submodule 形式無縫整合。

---

## 📊 獨立測試集評估指標 (Test Set Benchmark)

在 102 張未參與訓練的測試集上的評估表現（2026-12-17 重訓版）：

| 指標 | 數值 | 說明 |
| :--- | :--- | :--- |
| **mAP@50** | **0.952** | 主流 IoU 0.50 綜合指標 |
| **mAP@50-95** | **0.833** | 嚴格多尺度綜合指標 |
| **Precision** | **0.919** | 預測有垃圾時的準確率 |
| **Recall** | **0.918** | 真實垃圾中被成功偵測的比例 |

> 測試集＝原本的 81 張＋12/11 自動夾取時存下的 21 張（依拍攝時段切出，同一時段前面的 48 張進訓練）。同一份 102 張 test 上，2026-10-26 版權重為 mAP@50 0.939 / mAP@50-95 0.808。訓練集 429 張（AI 生成 239＋實拍 190），各張來源記在資料集的 `image_sources.json`。
>
> **AI 生成圖的對照實驗**：同樣超參數只用 190 張實拍訓練，mAP@50 在 21 張自動拍攝照片上 0.933（含 AI 圖 0.959）、30 張 RealSense 實拍上 0.902（含 AI 圖 0.970）。每組只訓練一次。

### 各類別詳細指標 (Test Metrics)

| 類別名稱 (Class) | Precision | Recall | mAP@50 | 夾爪抓取特性 |
| :--- | :--- | :--- | :--- | :--- |
| `0: plastic` (塑膠容器) | 0.923 | 0.917 | 0.967 | 寶特瓶、手搖杯等，沿長短軸對位閉合 |
| `1: metal` (金屬罐) | 0.948 | 0.946 | 0.975 | 鋁罐、鐵罐，以柱狀對稱軸計算中心 |
| `2: paper` (立體紙容器) | 0.918 | 0.963 | 0.972 | 具備高度與剛性（新鮮屋、紙碗、便當盒） |
| `3: general_waste` (一般垃圾) | 0.888 | 0.846 | 0.894 | 衛生紙團、塑膠袋，以及**平鋪在桌面夾不起來的薄紙** |

> **平鋪紙張歸類為一般垃圾的物理考量**：
> 平行雙指夾爪在平坦桌面上無法直接夾取平鋪的薄紙張（缺乏高度與抓取縫隙）；且揉成團的廢紙屑與衛生紙在俯瞰視角下極具外觀紋理歧義。因此平鋪紙張被歸為 `general_waste`，將 `paper` 聚焦在夾爪可精準閉合的高價值立體容器。

---

## 專案工作流程 (Workflow)

```mermaid
graph TD
    A[Hugging Face Dataset: robotic-garbage-obb] --> B(label_tool.py: 旋轉框互動標註)
    A --> C[dataset.yaml & train / val / test]
    
    D[yolo11x-obb.pt 預訓練權重] --> E(train.py)
    C --> E
    
    E -->|端到端全權重訓練| F[最優 4 類 OBB 模型 best.pt]
    F --> G(test_gui.py: 夾爪抓取姿態 3D 可視化)
    F --> H(evaluate.py: OBB mAP 評估分析)
```

---

## 快速開始 (Quickstart)

### 1. 複製專案與資料集 Submodule

```bash
# 包含資料集子模組一併下載
git clone --recurse-submodules <REPO_URL>
cd garbage-yolo

# 若已經 clone 但尚未拉取子模組：
git submodule update --init --recursive
```

### 2. 環境建置

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 核心工具與操作說明

### 1. 圖形化推論與夾爪姿態測試 ([`test_gui.py`](test_gui.py))
即時預測 OBB 旋轉框，支援跨類別 Agnostic NMS 消除重複，並可視化展示夾爪抓取輔助線、3D 相機空間座標與可夾寬度（mm）。
```bash
python test_gui.py
```
- **資料夾切換**：下拉選單自動列出 `robotic-garbage-obb/` 下所有圖片資料夾（`test/images`、`val/images`、`demo/captures` 等）。
- **2×2 四格顯示**：原圖、OBB 標注、JET 深度圖、深度＋OBB 標注。
- **hover-to-inspect**：滑鼠移到偵測框即時顯示 3D 空間相機座標 (`pos`)、Yaw 抓取旋轉角 (`angle`) 與夾爪開合寬度 (`grip mm`)。
- **Grasp Order**：標籤左邊的數字＝第幾層；紅色 `NEXT` 是目前建議第一個夾的物件，第一層其他物件為綠色，第二層起各層使用不同顏色。層級由 `order_model.pt` 判斷，同層再依不確定風險、偵測信心、邊界安全程度與物件間距離排序。**Show Conf** 切換標籤是否附信心值。

### 2. 端到端 OBB 訓練 ([`train.py`](train.py))
以 `yolo11x-obb.pt` 為基底進行全權重訓練，內建餘弦退火排程與旋轉資料增強：
```bash
python train.py --batch 16 --imgsz 1024 --epochs 300 --lr0 0.002
```

### 3. 模型評估與 mAP 分析 ([`evaluate.py`](evaluate.py))
在獨立測試集上計算 Precision, Recall, mAP@50 與 mAP@50-95：
```bash
python evaluate.py --split test
```

### 4. 旋轉框標註與檢查工具 ([`label_tool.py`](label_tool.py))
互動式 OBB 標註軟體，支援旋轉把手拖曳與微調：
```bash
python label_tool.py
```
- `[` / `]`：逆時針 / 順時針旋轉 2°（`{` / `}` 為 ±10°）。
- `0` ~ `3`：快速切換類別。
- `T` 鍵：在 `train`、`val`、`test`、`unlabeled`（待標區）間切換。新拍的圖先放 `unlabeled/images/`，跑 `auto_label.py` 預標、這裡微調，標完再整批移到 train / test。
- `A` / `D` / `Space`：上一張 / 下一張並自動存檔。
- 雙擊左鍵 / `Del`：刪除框。
- `Z`：復原（框與順序都可）。
- `Tab`：切換**框模式 / 順序模式**。順序模式下框鎖住，同一疊**由上往下依序點**，自動標出「上壓下」黃色箭頭；右鍵結束這一串再點下一疊。點已有的一組＝取消；同位置連點＝在重疊框間切換；亮綠框＝現在可夾。存到 `grasp_order/<檔名>.json`。
- 新放進 `images/` 的圖片開啟時會自動改名為**內容 SHA-256 前 8 碼**（如 `004d33fb.jpg`），label 與 `grasp_order/` 一併改名。
- train / val / test 分法固定，舊圖片不再重新洗牌；新圖片放進哪一份由人決定（同一場景的照片放同一份）。

### 5. AI 半自動預標註工具 ([`auto_label.py`](auto_label.py))
使用 `best.pt` 為未標註圖片自動生成初始 OBB 框：
```bash
python auto_label.py
```

### 6. RealSense 拍照採集工具 ([`capture_dataset.py`](capture_dataset.py))
一鍵儲存同一物理幀的 RGB 與對齊深度圖至 `robotic-garbage-obb/demo/captures/`，另存 `NNNN_info.json`（相機內參＋拍攝當下手臂 TCP）：
```bash
source /opt/ros/humble/setup.bash
source <repo>/install/setup.bash   # TCP 需要 tm_msgs；沒 source 照樣拍，只是 tcp_pose 為 null
python3 capture_dataset.py --side left  # 或 right
```

### 7. 抓取順序模型 ([`train_order_model.py`](train_order_model.py))
兩兩判斷「誰壓在誰上面」的小模型（只用 RGB），訓練資料是 `label_tool.py` 按 `Tab` 標的 `grasp_order/*.json`。筆電 GPU 約 3 分鐘：
```bash
python train_order_model.py --architecture tiny_cnn --patience 0 --epochs 30 --output order_runs/order_model_tiny_fixed30.pt
python evaluate_order_model.py --model order_runs/order_model_tiny_fixed30.pt --split test
```
`--patience 0`＝不提早停、存最後一輪（val 只有 3 張有順序標註，不適合拿來挑 epoch）。目前的 `order_model.pt` 在 test（21 張）上第一夾安全率 1.00、三類 macro-F1 0.79、畫出的關係 precision 0.90 / recall 0.49。設計與實驗紀錄見 [`GRASP_SEQUENCE.md`](GRASP_SEQUENCE.md)。

---

## 授權聲明 (License)
- 本專案程式碼採用 [MIT License](LICENSE) 授權。
- 資料集採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授權（詳見 Hugging Face [`robotic-garbage-obb`](https://huggingface.co/datasets/0326BlueW/robotic-garbage-obb)）。

## 本地實驗：深度輔助順序（不重新訓練）

`Depth Order (experimental)` 已接到 `test_gui.py`，預設開啟，可隨時關閉比較 RGB 結果。
這是 **同層排序的幾何輔助**：不修改 `best.pt` / `order_model.pt`，不新增、刪除或反轉
RGB 模型接受的依賴邊，也不改變層級。它不能修正已經判反的 RGB 先後關係，也不是
夾爪避碰或可執行性判定。本次修改只在此桌面儲存庫，未同步到 Recycle_Robot。

處理方式：

1. 讀取原始 aligned depth（`uint16`，mm）及該張圖的內參，拒絕尺寸不符或有明確時間差的配對。
2. 排除所有 OBB 區域後擬合桌面，檢查平面支持率、方向與量測雜訊。
3. 每個物體只使用侵蝕後、**不與其他 OBB 共用**的可見像素；檢查像素數、有效率、表面混雜程度。
   上層完全落在下層框內時，無法獨立歸屬的區域視為未知，不把同一塊上表面算給兩個物體。
4. 保留 RGB 的層級與 soft-risk 優先度。同組候選都有可靠量測，且高度區間有明顯間隔時，
   才優先較高表面；無法區分者維持 RGB 次序。任一候選量測未知，整組保留原排序。

GUI 顯示可靠物體數與是否重排；`ready` 只表示桌面估計通過，不代表每個物體都可靠。
若出現 `missing_depth` / `missing_intrinsics` 等訊息，使用的是原本 RGB 排序，不是假設深度為零。
Top Surface 是原本的抓取表面預覽，與 Depth Order 分開控制。

支援的資料配置：

- 拍照格式：`0001_color.png` + `0001_depth.npy` + `0001_info.json`。
- 資料集格式：`test/images/<stem>.png` + `test/depth/<stem>.npy` +
  `test/metadata/<stem>.capture.json`（也接受 `<stem>.json`）。
- 內參可來自 metadata 的 `intrinsics: {fx, fy, cx, cy}` 或 `camera_info.k`。
- GUI 若要明確覆蓋內參，請同時傳入 `--fx --fy --cx --cy`；未完整提供時，深度排序只使用 metadata。
  舊版 920 像素預設仍供原本預覽使用，**不拿來冒充深度排序的校正值**。
- JET 圖只供顯示，絕不作為深度量測。

目前本地 `.venv` 已建立，GUI 啟動方式：

```bash
cd ~/Desktop/garbage-yolo
.venv/bin/python test_gui.py
```

按 **Select Image File** 選取有配對深度與內參的照片，保持 **Grasp Order** 與
**Depth Order (experimental)** 開啟。側欄可捲動。若沒有相片，資料集子模組需要另外下載；
本次未自動下載完整資料集。

命令列會自動尋找配對深度，也可明確指定（內參仍需 metadata 或四個校正參數）：

```bash
.venv/bin/python predict_grasp_sequence.py --image /path/to/image.png --json order_runs/depth_plan.json
.venv/bin/python predict_grasp_sequence.py --image /path/to/image.png --no-depth-order
.venv/bin/python predict_grasp_sequence.py --image /path/to/image.png --depth /path/to/depth.npy \
  --fx 912.93 --fy 913.17 --cx 643.40 --cy 376.50 --json order_runs/depth_plan.json
```

上面的數值僅為格式示例，必須換成該相機、解析度實際的內參。JSON 的 `depth_order` 包含
每個物體的判斷原因、量測品質與是否改變排序；`--annotated` 人工答案模式不啟用深度重排。

評估時預設保留 RGB 基線；加 `--depth-order` 做對照：

```bash
.venv/bin/python evaluate_order_model.py --model order_model.pt --dataset /path/to/dataset --split test
.venv/bin/python evaluate_order_model.py --model order_model.pt --dataset /path/to/dataset --split test \
  --depth-order --details-json order_runs/depth_evaluation.json
.venv/bin/python -m pytest -q tests
```

門檻是初始工程設定：背景至少 3000 點、物體獨占區至少 80 點且佔框 20%、有效深度至少 70%；
物體表面 MAD 不超過 8 mm、P90−P10 不超過 25 mm；高度差需超過雙方不確定區間再加 12 mm。
這些不是相機精度保證，需用獨立的現場 RGB-D 場景驗證，不應為了讓畫面變動而降低門檻。

校正 RGB-D 堆疊範例已附於 `examples/depth_order/`；執行 `git lfs pull` 後，可用 `python test_gui.py --path examples/depth_order` 離線開啟。
