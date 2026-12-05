"""(維護用，一般不用跑) 從 SO-101 URDF 的 STL 網格取樣表面點，存成 minipick/assets/arm_points.npz。

每個連桿一組點(連桿自己的座標系)，執行時用 FK 轉到底座座標 → 手臂在照片上的輪廓、深度的高度錨點。
用法：python tools/build_arm_points.py <SO101 URDF 路徑(旁邊要有 assets/*.stl)>
STL 來源：TheRobotStudio/SO-ARM100(Apache-2.0)。
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minipick.geometry import rpy_matrix  # noqa: E402


def read_stl(p):
    b = Path(p).read_bytes()
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    rec = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3, 3).astype(np.float64)


def sample_tris(tris, spacing=0.003, rng=np.random.default_rng(0)):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = rng.poisson(area / spacing ** 2 * 2)
    idx = np.repeat(np.arange(len(tris)), n)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    s = np.sqrt(r1)
    P = (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]
    q = np.round(P / spacing).astype(np.int64)          # 體素去重複
    _, keep = np.unique(q, axis=0, return_index=True)
    return P[keep]


def main(urdf):
    urdf = Path(urdf)
    root = ET.parse(urdf).getroot()
    out = {}
    for link in root.findall("link"):
        pts = []
        for vis in link.findall("visual"):
            o = vis.find("origin")
            xyz = [float(v) for v in o.get("xyz").split()]
            rpy = [float(v) for v in o.get("rpy").split()]
            tris = read_stl(urdf.parent / vis.find("geometry/mesh").get("filename"))
            P = sample_tris(tris)
            pts.append(P @ rpy_matrix(*rpy).T + xyz)
        if pts:
            out[link.get("name")] = np.vstack(pts).astype(np.float32)
            print(link.get("name"), len(out[link.get("name")]))
    dst = Path(__file__).resolve().parents[1] / "minipick" / "assets" / "arm_points.npz"
    np.savez_compressed(dst, **out)
    print("->", dst, dst.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
