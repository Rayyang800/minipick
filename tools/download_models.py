"""先把模型下載好(第一次約 300MB)：SAM2.1 hiera-small + Depth Anything V2 Small。
python tools/download_models.py"""
from huggingface_hub import snapshot_download

for rid in ("facebook/sam2.1-hiera-small", "depth-anything/Depth-Anything-V2-Small-hf"):
    print("下載", rid, "→", snapshot_download(rid))
