# minipick：一台 webcam + SO-101，把疊在一起的東西從最上面開始夾走

這是「物體分揀」專題的**最小可執行版本**，給第一次接觸的人照著架起來用。主要步驟：

```
webcam 拍一張 ─▶ SAM2 分割 ─▶ Depth Anything V2 + 桌面 AprilTag → 公尺深度 ─▶ 高度圖補漏掉的物體
             ─▶ 在手臂底座座標判斷「誰壓在誰上面」→ pick order
             ─▶ 手臂自己產生做得到的夾法(5 軸限制)→ IK / 直線下降 / 防撞檢查
             ─▶ 安全高度 → 垂直下降 → 慢慢閉合偵測接觸 → 垂直抬起 → 放到旁邊 → 再拍一張
```

- 只有一台斜拍的 RGB webcam，沒有深度相機。物體不用事先建模。
- 網頁介面可以用眼睛檢查每一步：即時畫面上會疊 tag 座標軸、ROI、手臂模型骨架，也看得到分割、高度圖、俯視圖和規劃出的路徑。
- **拉滑桿就看得到手臂會變成什麼姿態**：「手臂」分頁有 3D 預覽(橘色 = 滑桿的目標，藍色 = 手臂現在的位置)，按「移動」之前就能看；目標或路上會碰到桌面會跳紅字。它只檢查桌面，不檢查桌上的東西和手臂自己。
- **沒有手臂、沒有相機也能玩**：`--no-arm --no-camera` 搭配內附的兩張實拍範例照片和校正檔，整個流程都能跑。

> 原理的完整說明見 workshop 簡報與講稿。這個 repo 的程式盡量一個檔案對應一個步驟，並在檔頭寫上原理。

---

## 1. 需要的設備

| 項目 | 規格 / 原專題用的 | 備註 |
|---|---|---|
| 手臂 | **SO-101 follower**(6 顆 Feetech STS3215，12V 電源) | USB 串列埠，Linux 通常是 `/dev/ttyACM0`，Windows 是 `COMx` |
| 相機 | 1080p USB webcam(原專題：AVerMedia PW310P) | 架在手臂斜前上方俯拍，仰角約 45~50°，離桌約 60~80cm；手臂、桌面 tag 和整個 ROI 都要在畫面裡 |
| 桌面 tag | AprilTag **tag36h11 id 0，80mm** | 平貼在桌上，位置在手臂前方約 20~30cm、ROI 旁邊。**貼好就不要再動**：它是整個系統的座標原點 |
| 夾爪 tag | AprilTag **tag36h11 id 1，20mm** | 貼在固定爪外側，待命姿態時要朝向相機。只有校正時用到 |
| ChArUco 板 | 11×8 格、每格 15mm、marker 11mm、DICT_4X4_50 | 內參校正用，網頁上可以下載 PNG，用 A4 印 |
| 電腦 | Ubuntu 24.04 或 Windows 11、NVIDIA GPU(筆電級顯示卡就夠，模型常駐約 0.4GB VRAM) | 沒有 GPU 也能跑，但 SAM2 一張要 1~2 分鐘 |
| 其他 | 夾具(把手臂底座固定在桌邊)、尺(量夾爪開口和 tag 大小) | 桌面最好是不反光的素色 |

**列印 tag**：執行 `python tools/print_tags.py` 會產生 `workspace/tags_A4.png`，用「實際大小 / 100%」列印。印好後**用尺量黑色方框**，要剛好 80mm 和 20mm。尺寸錯了，所有距離都會等比例錯。

## 2. 安裝

```bash
git clone https://github.com/Rayyang800/minipick.git && cd minipick
```

```bash
conda env create -f environment.yml
```

```bash
conda activate minipick && python tools/download_models.py
```

### Windows 安裝

需要 [Python 3.12](https://www.python.org/downloads/) 和 Git，不需要 conda。在 PowerShell 裡一行一行執行：

```powershell
git clone https://github.com/Rayyang800/minipick.git; cd minipick
```

```powershell
py -3.12 -m venv .venv; .\.venv\Scripts\python.exe -m pip install -U pip "setuptools<82" wheel
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
```

```powershell
$env:SAM2_BUILD_CUDA=0; .\.venv\Scripts\python.exe -m pip install --no-build-isolation "SAM-2 @ git+https://github.com/facebookresearch/sam2.git"
```

```powershell
.\.venv\Scripts\python.exe tools/download_models.py
```

- 之後 README 裡的 `python` 都換成 `.\.venv\Scripts\python.exe`。環境變數要先設再執行，例如 `$env:MINIPICK_WEBCAM="1"`、`$env:SO101_PORT="COM3"`。
- 專案路徑請用純英文：OpenCV 在 Windows 上讀不到含中文路徑的圖檔。
- `charuco_calib.py` 的 `capture` / `undistort` 要開視窗，但這裡裝的是沒有視窗功能的 OpenCV(headless，LeRobot 指定)，內參校正請用網頁做。

### 安裝說明(共通)

- 模型總共約 300MB：SAM2.1 hiera-small 和 Depth Anything V2 Small，都從 HuggingFace 下載。
- 只想練習視覺或 `--no-arm` 模式的話，可以把 `environment.yml` 裡的 `lerobot` 那一行刪掉。
- 校正結果、拍的照片和分析結果都放在 `workspace/`，用環境變數 `MINIPICK_HOME` 可以換位置。

## 3. 先不接硬體試一次

```bash
python tools/offline_demo.py samples/images/demo1.jpg
```

這會用範例照片跑完整個 pipeline，依 pick order 規劃，再讓假手臂執行。結果圖在 `workspace/results/demo1/`：

- `annotated.jpg`：分割結果。圈內數字是 pick 順序，紅箭頭從上面的物體指向被壓的物體。
- `height.jpg`：對齊後的高度圖。
- `top_view.jpg`：底座座標的俯視圖。紅色弧線是往下夾的極限(28cm)。
- `result.json`：每個物體的位置、高度、尺寸、姿態，以及疊放關係和被剔除的原因。

網頁版：

```bash
python -m minipick.web --no-arm --no-camera
```

打開 http://127.0.0.1:8000，在「操作」分頁選 `samples/images/demo1.jpg` → 分析 → 在表格裡按某個物體的「規劃」→ 看路徑 → 執行(假手臂)。

## 4. 接上真的手臂與相機

```bash
python -m minipick.web
```

**想跳過校正、直接用原專題的整套校正資料跑**(內附在 `samples/calibration`，clone 下來就有)：

```bash
python -m minipick.web --use-original
```

會一次換上原專題的相機內參、夾爪開口表、「初始」/「夾到旁邊放開」姿態、關節零點、夾爪 tag 安裝位置、
桌面 tag → 底座、碰桌面校正、ROI，以及 LeRobot 馬達校正。之後每次都可以帶著這個參數啟動，
你在 minipick 裡重做過的校正會保留；要全部蓋回原專題的加 `--force-original`。

> ⚠ 馬達校正是原專題那一隻手臂量的。你的手臂不是同一隻，關節角度會偏掉：第一次連線後先到「手臂」分頁慢慢動、
> 確認角度合理，不對就跑 `lerobot-calibrate` 重做(你原本的檔會先備份)。桌面 tag 擺法跟原專題不同時，
> 即時畫面的綠色骨架會對不上手臂，到「校正」分頁做一次**快捷校正**就好。細節見第 5 節。

| 環境變數 | 用途 |
|---|---|
| `SO101_PORT` | 手臂串列埠。不設 = 自動找(USB 串列埠一個一個試，能跟 6 顆馬達握手的就是手臂)；要指定再填，例如 `/dev/ttyACM0`、Windows 的 `COM3` |
| `SO101_ROBOT_ID` | LeRobot 的馬達校正檔名稱(預設 `main_follower`) |
| `MINIPICK_WEBCAM` | webcam。不設 = 自動找(內參記錄的那台 > 外接相機 > 筆電內建鏡頭 > 虛擬相機)；要指定填 `/dev/video2`(Windows 填編號，例如 `1`)或名稱片段，例如 `AVerMedia` |

**先接好 USB、打開手臂電源，再啟動伺服器。** 第一次連線時，LeRobot 會帶你做馬達校正，見下一節第 0 步。

### 切換鏡頭

不設定時，minipick 會照這個順序自動選：**內參檔記錄的那台相機 > 外接 USB 相機 > 筆電內建鏡頭**。要換成別台：

```bash
python tools/charuco_calib.py list                       # 1. 看電腦上有哪些相機
```

```bash
MINIPICK_WEBCAM=/dev/video2 python -m minipick.web       # 2a. 用裝置路徑指定
```

```bash
MINIPICK_WEBCAM=AVerMedia python -m minipick.web         # 2b. 或用名字片段指定(拔插後 videoN 編號變了也找得到)
```

**換了相機一定要重做內參**(下一節 A)：每台鏡頭的焦距和畸變都不一樣，用別台的內參，tag 姿態和高度都會歪。
內參檔會記住是哪台相機，之後不設 `MINIPICK_WEBCAM` 也會優先選它。

## 5. 校正：照順序做一次

> **想直接用原專題的整套校正？** 啟動時加 `--use-original`(不給資料夾 = 用 repo 內附的 `samples/calibration`，clone 下來就有；
> 也可以給原專題資料夾，例如 `--use-original ~/物體分揀`，只讀不寫)：
> 內參、夾爪開口表、「初始」/「夾到旁邊放開」姿態、關節零點、夾爪 tag 安裝位置、桌面 tag → 底座、碰桌面、ROI 全部沿用，
> 再加上 LeRobot 馬達校正(`samples/calibration/motor/main_follower.json`)。
> ⚠ **馬達校正是原專題那一隻手臂量的**：你的手臂不是同一隻，關節角度會偏掉。第一次連線後先在「手臂」分頁看角度合不合理、慢慢動，
> 不對就跑 `lerobot-calibrate` 重做(你原本的檔會先備份成 `.bak_日期`)。
> 桌面 tag 的位置 / 方向跟原專題不一樣時，即時畫面的綠色骨架會對不上手臂 → 做一次**快捷校正**就好(只改 `tag_to_base.json`)。
> 可以每次都帶著 `--use-original` 啟動：之後你在 minipick 裡重做過的檔(例如快捷校正)會保留；要全部蓋回原專題的加 `--force-original`。

每一步都在網頁的「校正」或「手臂」分頁做，也都說明了**為什麼要做**。

| # | 校正 | 做什麼 | 為什麼 | 什麼時候要重做 |
|---|---|---|---|---|
| 0 | 馬達校正(LeRobot) | 每個關節轉到中間和兩端 | 把馬達的編碼器讀數換成角度，訂出 0° 與可動範圍 | 換馬達或拆裝之後 |
| A | 相機內參 | 拍 15~25 張 ChArUco 板 | 算 fx、fy、cx、cy 和鏡頭畸變；tag 姿態和深度反投影都要用 | 換相機或換解析度 |
| B | 夾爪開口表 | 夾爪開到 0 / 25 / 50%，用尺量兩指距離 | 夾爪 % 跟開口不是線性關係；規劃要知道「5cm 寬要開幾 %」 | 換手指 |
| — | 存姿態 | 在「手臂」分頁存「初始」(待命，夾爪 tag 朝相機)和「夾到旁邊放開」(放置點) | 待命姿態是校正和拍照的起點 | 想換位置時 |
| C | **webcam 自動校正** | 手臂自己走約 20 個姿態，相機同時看桌面 tag 和夾爪 tag | 解出「桌面 tag → 底座」、夾爪 tag 的位置、3 個關節零點偏移(X·Mᵢ = FK(qᵢ+δ)·Y)。原專題伸到桌面的誤差從 12mm 降到 2mm | 手臂底座被移動、重做馬達校正 |
| D | 快捷校正 | 手臂停在待命姿態，拍 12 張 | 相機或桌面被碰到時，只重算「桌面 tag → 底座」，幾秒就好；各張分散超過 3mm 不准存 | 相機或 tag 被碰到 |
| E | ROI | 輸入底座座標的矩形 | 手臂只夾 ROI 裡的東西；四個角最好在 28cm 弧線內 | 換工作範圍 |
| F | 碰桌面校正 | 指尖在 5~7 個點垂直往下探，碰到桌面就停 | 量出模型指尖和真實指尖的差(原專題的手指比 URDF 短 16.6mm)，規劃時修正 | C 重做之後 |

### A. 相機內參：網頁或命令列都可以

**一般用網頁就好**：「校正 → A 相機內參」→ 讓板子對焦清楚後按**鎖定焦距** → 拍 15~25 張 → 計算並存。
- 鎖定的焦距會跟內參一起存，之後開相機自動鎖回(拍到一半或用到一半自動對焦一變，內參就不準)。定焦相機會顯示「不用鎖」。
- 照片存在 `workspace/charuco_images/`，伺服器重開也還在；記錄會列出誤差特別大的照片，刪掉再按一次「計算並存」。
- **跟原專題同一台 PW310P 的話，用 `--use-original` 直接沿用原專題的內參，不用自己校。**

想在終端機做、或要即時看去畸變效果，用命令列工具(跟網頁共用同一個照片資料夾)：

```bash
python tools/charuco_calib.py board                      # 產生 board.png，A4「實際大小 / 100%」列印，用尺量一格要 15.0mm
```

```bash
python tools/charuco_calib.py capture                    # 即時預覽：先按 f 鎖焦距，空白鍵存圖，q 離開(拍 15~25 張)
```

```bash
python tools/charuco_calib.py calibrate                  # 算內參，直接寫進 workspace/calibration/camera_intrinsics.yaml
```

```bash
python tools/charuco_calib.py undistort                  # 左原圖 / 右去畸變，桌邊、門框這些直線要變直
```

- 拍的時候：不同距離、不同傾斜角度，板子要輪流出現在畫面四個角落和中間；角點數字變綠(≥ 20)再存。
- RMS < 1 px 算好；工具會標出誤差特別大的照片，刪掉再跑一次 `calibrate`。
- 不是用預設那台相機：`capture` / `undistort` 加 `--cam 2`、`--cam /dev/video2`(Linux)或 `--cam AVerMedia`。
- 照片存在 `workspace/charuco_images/`(跟網頁同一個)，舊的內參會備份成 `.bak`。

**怎麼確認校正正確**：看「操作」分頁的即時畫面，**綠色的模型骨架要疊在畫面裡的手臂上**，黃色 ROI 框要落在你想要的位置。

## 6. 開始夾

1. 讓手臂回「初始」，桌上放幾樣東西，可以互相疊。
2. 「操作」→「拍照並分析」→ 檢查分割、高度和 pick order。分析完會自動算**夾法預覽**(跟原專題一樣，不動手臂)：
   洋紅框 = 夾取時的夾爪、黃線 = 指尖下降路徑、紅點 = 夾取點、紅 X = 規劃不出來(原因在記錄)。
3. 對 pick 1 的物體按「規劃」→ 看黃色路徑 → 「執行這個夾取」。
4. 熟悉流程後再用「自動夾取迴圈」。勾「每次夾之前先暫停」會在每次夾之前停下來給你看夾法預覽，按「繼續」才夾。
   跑到一半可以按右上的**暫停**(或空白鍵)：手臂停在原地保持扭力，再按一次繼續。
   右上的**做完這個就停**：目前這一個照常夾完、放好，回待命後結束迴圈(扭力保持，跟原專題的「停止(做完這一個)」一樣)。
   抬起後發現滑掉會自動打開、沿原路下去再夾一次；兩次都滑掉才算失敗。
5. 嫌搬運太慢可以調「操作」分頁的**夾取速度**(0.5×~2.5×，預設 1×)。它只加快空手的搬運段(轉手腕、移到安全高度、回待命)；夾著東西搬到放置點那段最多 1×(跟原專題一樣，太快會甩掉)；垂直下降、上抬、夾爪閉合和所有校正(包含碰桌面)維持原速。建議從 1.25× 開始慢慢加。
6. 網頁記錄每天存一個檔在 `workspace/logs/minipick_日期.log`，伺服器關掉後還查得到。

**安全**：網頁右上的「立刻停止」或按 Esc，手臂約 0.1 秒內會停在原地並保持扭力。**不要用手去擋手臂。** 程式只知道桌面和照片裡看得到的東西，照片外的障礙物要自己移開。

## 7. 程式地圖

| 檔案 | 步驟 |
|---|---|
| `minipick/config.py` | 所有可調參數(單位：公尺、度) |
| `minipick/camera.py`、`minipick/tags.py` | webcam、去畸變；AprilTag 偵測(**只接受 id 0 當桌面**) |
| `minipick/vision/segment.py` | ② SAM2 自動分割(32×32 點)，濾掉反光、背景和 tag 紙 |
| `minipick/vision/depth.py` | ③ 相對深度 → 公尺：1/Z = a·rel + b + c·u + e·v，用 tag、整張桌面(±8mm)和手臂錨點擬合 |
| `minipick/vision/proposals.py` | ③b 高度圖 top-hat → 凸起區塊 → 密集 prompt SAM2，把細長的小東西補回來 |
| `minipick/vision/spatial.py` | ④ 底座座標 3D 分析：剔除非物體、去重複、疊放三種證據(接觸、俯視重疊、切成兩段)、拓撲排序 |
| `minipick/vision/pipeline.py` | 把上面串起來；`python -m minipick.vision.pipeline <照片>` |
| `minipick/kinematics.py` | 讀 URDF 自己算 FK(已跟 LeRobot/placo 比對，差 < 1e-15)、多起點 IK、關節零點和手指長度修正 |
| `minipick/planner.py` | 5 軸可行候選 → 寬度 / 指尖高度 → IK → 直線下降 → 防撞 → 上抬 |
| `minipick/executor.py` | 「C 字」動作執行 |
| `minipick/arm/` | LeRobot SO101Follower 包裝 + 假手臂；閉迴路移動原語 |
| `minipick/calib/` | 校正檔讀寫、內參、夾爪開口表、手眼 + 零點(`python -m minipick.calib.handeye` 會跑合成資料自我測試)、快捷、碰桌面 |
| `minipick/web/` | Flask 網頁 |
| `tools/` | 印 tag、下載模型、離線 demo、相機內參命令列工具(`charuco_calib.py`)、(維護用)從 URDF 網格取樣手臂表面點、產生 3D 預覽用的簡化網格 |
| `samples/` | 兩張實拍照片(已去畸變，附拍照當下的關節角度和內參)和一組原專題的校正檔 |

## 8. 跟原專題的差異

- **GraspNet 投票沒有放進來**。原專題用 GraspNet baseline 給候選加分(support 分數)，但真正決定夾法的是「手臂自己產生的幾何候選 + 驗證鏈」，所以 minipick 只保留幾何候選。GraspNet 要編譯 CUDA 擴充(pointnet2、knn)，對第一次架設的人門檻太高。想加回去的話，在 `planner.Planner.candidates` 把投影到手臂平面、偏離 ≤ 20° 的 GraspNet 夾取加進候選，或加到分數裡。
- 規劃的 IK 用 scipy 多起點最小平方法，取代 placo。
- 手臂表面點從 URDF 的 STL 網格取樣(`minipick/assets/arm_points.npz`)。它是深度對齊的高度錨點，也用來把手臂本體從物體裡剔除。網頁的 3D 預覽用另一份簡化網格(`arm_mesh.npz`，`tools/build_arm_mesh.py` 產生)，用瀏覽器的 WebGL 直接畫，不用連外網。
- 執行部分沒有原專題的「高處繞底座」路徑規劃，搬運就是「先抬到待命高度 → 轉 pan → 到放置姿態」。放置點周圍要淨空。
- 不包含原專題的其他延伸：自訓模型、雙鏡頭、重建、cuRobo、串流等等。

## 9. 常見問題

| 狀況 | 原因 / 處理 |
|---|---|
| 「看不到桌面 tag(id 0)」 | tag 被擋住、線壓到白邊，或反光。tag 四周要留白邊 |
| 高度圖整片歪斜、物體高度是負的 | 內參沒做或做錯；tag 尺寸印錯(用尺量) |
| 綠色骨架跟手臂對不上 | tag 或相機被移動過 → 做快捷校正；手臂被移動過 → 做 webcam 自動校正 |
| 夾的時候指尖撞桌或夾太高 | 做碰桌面校正；確認夾爪開口表 |
| 規劃不出來：「離轉軸 xx cm，太遠」 | 往下夾的極限大約是 28cm，把東西放近一點 |
| `CUDA out of memory` | 同時開了兩個用 GPU 的程式(例如網頁伺服器 + offline_demo)，關掉其中一個 |

## 10. 作者

- [Rayyang800](https://github.com/Rayyang800)
- [Y0uchengLin](https://github.com/Y0uchengLin)

## 11. 授權與致謝

本專案以 [Apache License 2.0](LICENSE) 授權，第三方素材的說明見 [NOTICE](NOTICE)。


- SO-101 URDF 與網格：[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)(Apache-2.0，見 `minipick/assets/SO-ARM100-LICENSE`)
- [SAM 2](https://github.com/facebookresearch/sam2)(Apache-2.0)、[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)(Apache-2.0)
- [LeRobot](https://github.com/huggingface/lerobot)(Apache-2.0)、[pupil-apriltags](https://github.com/pupil-labs/apriltags)、OpenCV
