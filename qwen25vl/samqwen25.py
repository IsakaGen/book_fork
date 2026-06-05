import torch
import numpy as np
import matplotlib.pyplot as plt
import json
import time
import os
import cv2
from datetime import datetime
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# === 显存监控函数 ===
def print_gpu_mem(tag=""):
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[GPU][{tag}] allocated={allocated:.2f}GB  reserved={reserved:.2f}GB  peak={peak:.2f}GB")


# === 分段计时器 ===
class Timer:
    def __init__(self):
        self.records = []
        self.start = time.time()
        self.last = self.start

    def lap(self, tag):
        now = time.time()
        elapsed = now - self.last
        self.records.append((tag, elapsed))
        print(f"⏱ [{tag}] {elapsed:.2f}s")
        self.last = now

    def summary(self):
        total = time.time() - self.start
        print("\n" + "="*40)
        print("📊 计时汇总")
        print("="*40)
        for tag, elapsed in self.records:
            pct = elapsed / total * 100
            print(f"  {tag:<20} {elapsed:>6.2f}s  ({pct:>5.1f}%)")
        print("-"*40)
        print(f"  {'总耗时':<20} {total:>6.2f}s")
        print("="*40)


timer = Timer()
torch.cuda.reset_peak_memory_stats()
print_gpu_mem("脚本开始")

# 创建输出文件夹
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join("outputs", f"sam3_{timestamp}")
os.makedirs(output_dir, exist_ok=True)

# === 加载模型（关键修改：指定 load_from_HF=False）===
device = "cuda" if torch.cuda.is_available() else "cpu"
model = build_sam3_image_model(
    checkpoint_path="/home/book/models/sam3/sam3.pt",
    load_from_HF=False
)
model.to(device)
processor = Sam3Processor(model)
print_gpu_mem("模型加载后")
timer.lap("模型加载")

# === 加载图像 ===
image = Image.open("/home/book/デスクトップ/0018_Color.png").convert("RGB")
img_array = np.array(image)
H, W = img_array.shape[:2]
print(f"📐 图像尺寸: {W}x{H}")
timer.lap("图像加载")

# === 推理（关键修改：用 inference_mode + autocast 包裹）===
torch.cuda.reset_peak_memory_stats()

with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16):
    inference_state = processor.set_image(image)
    print_gpu_mem("set_image后")
    timer.lap("set_image")

    output = processor.set_text_prompt(state=inference_state, prompt="book spine")
    print_gpu_mem("推理后(关键峰值)")
    timer.lap("文本提示推理")

masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
print(f"✅ 检测到 {len(masks)} 个实例, mask shape: {masks.shape}, dtype: {masks.dtype}")

# === 转 CPU 并释放 GPU ===
masks_np = masks.cpu().numpy()
boxes_np = boxes.cpu().float().numpy()    # 加 .float()
scores_np = scores.cpu().float().numpy()  # 加 .float()

del masks, boxes, scores, output, inference_state
torch.cuda.empty_cache()
print_gpu_mem("释放GPU tensor后")
timer.lap("转CPU+释放GPU")

# === 一次性 resize ===
resized_masks = []
for mask in masks_np:
    if mask.ndim == 3:
        mask = mask[0]
    if mask.shape != (H, W):
        mask_uint8 = (mask > 0.5).astype(np.uint8)
        mask_bool = cv2.resize(mask_uint8, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        mask_bool = mask > 0.5
    resized_masks.append(mask_bool)

del masks_np
mask_mem_mb = len(resized_masks) * H * W / 1024**2
print(f"💾 resized_masks 内存占用约 {mask_mem_mb:.1f}MB ({len(resized_masks)}个 bool mask)")
timer.lap("mask resize")

# === 保存 JSON ===
output_data = []
for i, (box, score) in enumerate(zip(boxes_np, scores_np)):
    x1, y1, x2, y2 = box.tolist()
    output_data.append({
        "name": f"book{i + 1}",
        "score": float(score),
        "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    })

json_path = os.path.join(output_dir, "sam3_output_books.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=4)
print(f"📄 JSON 已保存：{json_path}")
timer.lap("保存JSON")

# === 保存 NPZ ===
mask_data = {f"mask_{i}": m for i, m in enumerate(resized_masks)}
npz_path = os.path.join(output_dir, "sam3_masks.npz")
np.savez_compressed(npz_path, **mask_data)
print(f"🧩 NPZ 掩码文件已保存：{npz_path}")
print_gpu_mem("NPZ保存后")
timer.lap("保存NPZ")

# === 可视化构建 ===
colors = plt.cm.Set3(np.linspace(0, 1, len(resized_masks)))
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.ravel()

# 1. 原图
axes[0].imshow(image)
axes[0].set_title("Original Image")
axes[0].axis('off')

# 2. 所有 mask overlay
all_masks_overlay = img_array.copy()
for mask_bool, color in zip(resized_masks, colors):
    rgb_color = color[:3]
    all_masks_overlay[mask_bool] = (
        all_masks_overlay[mask_bool] * 0.4 + np.array(rgb_color) * 255 * 0.6
    )
axes[1].imshow(all_masks_overlay.astype(np.uint8))
axes[1].set_title(f"All Masks Overlay ({len(resized_masks)} instances)")
axes[1].axis('off')

# 3. 带框原图
axes[2].imshow(image)
for i, (box, score, color) in enumerate(zip(boxes_np, scores_np, colors)):
    x1, y1, x2, y2 = box
    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, color=color, linewidth=3)
    axes[2].add_patch(rect)
    axes[2].text(x1, y1-5, f"Obj {i+1}: {score:.3f}",
                 bbox=dict(boxstyle="round,pad=0.3", fc=color, alpha=0.7),
                 fontsize=8, color='black')
axes[2].set_title("Bounding Boxes with Scores")
axes[2].axis('off')

# 4. 合并 mask
combined_mask = np.zeros((H, W), dtype=bool)
for mask_bool in resized_masks:
    combined_mask |= mask_bool

axes[3].imshow(combined_mask, cmap='gray')
axes[3].set_title(f"Combined Mask ({len(resized_masks)} instances)")
axes[3].axis('off')

plt.tight_layout()
timer.lap("matplotlib构建")

# === 保存 PNG ===
save_path = os.path.join(output_dir, "all_instances_result.png")
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"🖼️ all_instances_result.png 已保存：{save_path}")
timer.lap("保存PNG")

# === 清理 ===
del resized_masks, all_masks_overlay, combined_mask
torch.cuda.empty_cache()
print_gpu_mem("脚本结束(清理后)")

# === 最终汇总 ===
print(f"\n📊 全程GPU显存峰值: {torch.cuda.max_memory_allocated() / 1024**3:.2f}GB")
timer.summary()