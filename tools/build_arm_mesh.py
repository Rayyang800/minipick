"""(維護用，一般不用跑) 把 SO-101 URDF 的 STL 網格簡化成 minipick/assets/arm_mesh.npz，給網頁的 3D 姿態預覽用。

原始 STL 約 16MB；這裡把頂點併到小格子裡(vertex clustering)，縮到幾百 KB，外形看起來一樣。
每個連桿分兩份：3D 列印件(print)和馬達(motor)，網頁上用不同顏色畫。
用法：python tools/build_arm_mesh.py <SO101 URDF 路徑(旁邊要有 assets/*.stl)>
STL 來源：TheRobotStudio/SO-ARM100(Apache-2.0)。
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_arm_points import read_stl        # noqa: E402
from minipick.geometry import rpy_matrix     # noqa: E402

CELL_M = 0.0025          # 格子大小：越大檔案越小、越粗糙
UNIT_M = 0.00005         # 座標存成 int16，一格 0.05mm(範圍 ±1.6m)


def simplify(tris, cell=CELL_M):
    """(T,3,3) → 頂點 (V,3)、面 (F,3)。同一格的頂點併成平均值，壓扁的和重複的三角形丟掉。"""
    P = tris.reshape(-1, 3)
    _, inv = np.unique(np.round(P / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    V = np.stack([np.bincount(inv, P[:, k]) / n for k in range(3)], 1)
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    _, keep = np.unique(np.sort(F, 1), axis=0, return_index=True)
    F = F[np.sort(keep)]
    used, F = np.unique(F, return_inverse=True)
    return V[used], F.reshape(-1, 3)


def main(urdf):
    urdf = Path(urdf)
    out = {"unit_m": np.float64(UNIT_M)}
    for link in ET.parse(urdf).getroot().findall("link"):
        parts = {}
        for vis in link.findall("visual"):
            o = vis.find("origin")
            xyz = [float(v) for v in o.get("xyz").split()]
            rpy = [float(v) for v in o.get("rpy").split()]
            name = vis.find("geometry/mesh").get("filename")
            tris = read_stl(urdf.parent / name) @ rpy_matrix(*rpy).T + xyz
            parts.setdefault("motor" if "sts3215" in name else "print", []).append(simplify(tris))
        for part, meshes in parts.items():
            base, V, F = 0, [], []
            for v, f in meshes:
                V.append(v)
                F.append(f + base)
                base += len(v)
            assert base < 65536, "頂點太多，uint16 放不下：把 CELL_M 調大"
            out[f"{link.get('name')}|{part}|v"] = np.round(np.vstack(V) / UNIT_M).astype(np.int16)
            out[f"{link.get('name')}|{part}|f"] = np.vstack(F).astype(np.uint16)
            print(link.get("name"), part, base, "頂點", len(np.vstack(F)), "面")
    dst = Path(__file__).resolve().parents[1] / "minipick" / "assets" / "arm_mesh.npz"
    np.savez_compressed(dst, **out)
    print("->", dst, dst.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
