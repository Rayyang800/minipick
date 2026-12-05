"""產生要列印的 AprilTag(tag36h11)。

  id 0  80mm  桌面 tag：平貼在桌上、手臂前方 20~30cm、相機看得到的地方；整個系統的座標原點，貼好就不要再動
  id 1  20mm  夾爪 tag：貼在固定爪外側(待命姿態時朝相機)，只有校正用

注意「80mm」指的是黑色方框外緣(含最外圈黑邊)的邊長，不含白邊。印出來用尺量，不對就改印表機縮放。
用法：python tools/print_tags.py  → workspace/tags_A4.png(600dpi，用「實際大小 / 100%」列印)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minipick import config  # noqa: E402

DPI = 600
MM = DPI / 25.4


def tag(tag_id, size_mm):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # tag36h11 是 8×8 格(含黑邊)，外面再加 1 格白邊讓偵測器看得到邊界
    px = int(round(size_mm * MM))
    img = cv2.aruco.generateImageMarker(d, tag_id, 8 * 50)
    img = cv2.resize(img, (px, px), interpolation=cv2.INTER_NEAREST)
    pad = int(round(size_mm / 8 * MM)) * 2
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def main():
    page = np.full((int(297 * MM), int(210 * MM)), 255, np.uint8)
    t0, t1 = tag(config.TABLE_TAG_ID, config.TABLE_TAG_SIZE_M * 1000), tag(config.EE_TAG_ID, config.EE_TAG_SIZE_M * 1000)
    y = int(25 * MM)
    for t, label in ((t0, f"id {config.TABLE_TAG_ID} - {config.TABLE_TAG_SIZE_M * 1000:.0f} mm (table)"),
                     (t1, f"id {config.EE_TAG_ID} - {config.EE_TAG_SIZE_M * 1000:.0f} mm (gripper)")):
        x = (page.shape[1] - t.shape[1]) // 2
        page[y:y + t.shape[0], x:x + t.shape[1]] = t
        cv2.putText(page, label, (x, y + t.shape[0] + int(8 * MM)), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 6)
        y += t.shape[0] + int(30 * MM)
    cv2.putText(page, "Print at 100% (actual size). Measure the black square: must be 80 mm / 20 mm.",
                (int(15 * MM), page.shape[0] - int(15 * MM)), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 0, 4)
    config.ensure_dirs()
    out = config.HOME / "tags_A4.png"
    cv2.imwrite(str(out), page)
    print("->", out)


if __name__ == "__main__":
    main()
