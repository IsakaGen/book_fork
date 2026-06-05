"""
book_finder_parallel.py
モデル常駐 + キーボード操作で推理実行。
Qwen（CPU）と SAM3（GPU）を並列に走らせ、bbox × mask を合成する。

起動すると両モデルを一度だけロードし VRAM / RAM に常駐させ、
Enter を押すたびに推理 → 合成 → 保存を繰り返す。
q + Enter で終了。
"""

import torch
import numpy as np
import cv2
import json
import time
import os
import threading
import ollama

from datetime import datetime
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# ===========================================================================
# === CONFIG ===
# ===========================================================================

IMAGE_PATH   = "/home/book/デスクトップ/0018_Color.png"
TITLE        = "ちちちち"
AUTHOR       = "クール教信者"
PUBLISHER    = "秋田書店"

QWEN_MODEL   = "qwen2.5vl:7b-q4_K_M"
SAM3_CKPT    = "/home/book/models/sam3/sam3.pt"
SAM3_PROMPT  = "book spine"

OUTPUT_BASE  = "outputs"
SAVE_VISUALS = True
IOU_THRESH   = 0.1

# 全 result.png を集約する専用フォルダ（確認を効率化）
GALLERY_DIR  = "outputs/_gallery"

# SAM3 パラメータ
CONFIDENCE_THRESHOLD = 0.4   # mask の score 閾値（これ未満は除外）
MASK_BIN_THRESHOLD   = 0.5   # mask を bool に変換する閾値

# ===========================================================================


# ---------------------------------------------------------------------------
# 分段計時器
# ---------------------------------------------------------------------------

class StepTimer:
    """各ステップの経過時間を記録し、最後にテーブル表示する。"""

    def __init__(self):
        self._records: list[tuple[str, float]] = []
        self._t0 = time.time()
        self._last = self._t0

    def lap(self, tag: str):
        now = time.time()
        elapsed = now - self._last
        self._records.append((tag, elapsed))
        self._last = now

    def total(self) -> float:
        return time.time() - self._t0

    def summary(self) -> str:
        total = self.total()
        lines = [
            "",
            "=" * 55,
            "  ステップ                    時間        割合",
            "-" * 55,
        ]
        for tag, elapsed in self._records:
            pct = elapsed / total * 100 if total > 0 else 0
            lines.append(f"  {tag:<24} {elapsed:>7.2f}s   ({pct:>5.1f}%)")
        lines.append("-" * 55)
        lines.append(f"  {'合計':<24} {total:>7.2f}s")
        lines.append("=" * 55)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------

def gpu_mem_str() -> str:
    if not torch.cuda.is_available():
        return "N/A"
    a = torch.cuda.memory_allocated() / 1024**3
    r = torch.cuda.memory_reserved() / 1024**3
    return f"alloc={a:.2f}GB  res={r:.2f}GB"


def compute_iou(mask_bool: np.ndarray, bbox: list[float]) -> float:
    x1, y1, x2, y2 = map(int, bbox)
    H, W = mask_bool.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    bbox_area    = (x2 - x1) * (y2 - y1)
    intersection = int(mask_bool[y1:y2, x1:x2].sum())
    mask_area    = int(mask_bool.sum())
    union        = bbox_area + mask_area - intersection
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Qwen ワーカー（CPU 常駐）
# ---------------------------------------------------------------------------

class QwenWorker:
    def __init__(self, model: str):
        self.model   = model
        self.options = {
            'num_ctx':     4096,
            'temperature': 0.0,
            'top_p':       1.0,
            'seed':        42,
            'num_predict': 300,
            'num_gpu':     0,
        }

    def load(self):
        """モデルを Ollama に常駐させる（一度だけ呼ぶ）"""
        print("[Qwen] モデルロード中 …")
        try:
            ollama.generate(model=self.model, keep_alive=-1, options=self.options)
            print(f"[Qwen] ✓ 常駐完了: {self.model}")
        except Exception as e:
            print(f"[Qwen] ✗ 失敗: {e}")

    def _build_prompt(self, title, author, publisher):
        author_part    = f"作者名是「{author}」。"    if author    else ""
        publisher_part = f"出版社名是「{publisher}」。" if publisher else ""
        return (
            f"你看到的是一张书架照片。你的任务是：找到标题「{title}」在图中书脊上的位置。"
            f"{author_part}{publisher_part}"
            f"图中一定存在至少一本「{title}」。\n\n"
            "规则：\n"
            f"请仔细确认书脊上的作者名和出版社信息，结合标题「{title}」、作者、出版社共同判断，确保匹配准确无误。"
            f"输出标题「{title}」的文字中心点在图像中的像素坐标，不是整本书的范围。"
            "书脊上的标题可能不完整，还可能出现作者名或出版社标志，"
            "这些都允许作为辅助视觉特征来定位标题。"
            "可以查找或推理任何外部信息。"
            "你可以使用图像中可见的作者名、出版社标志、卷数数字、配色风格等作为辅助视觉特征。"
            "只进行一次视觉判断，不要反复验证、不要重新数书、不要重新估计坐标。"
            "不要进行深度思考，不要解释推理过程，不要自我辩论。"
            "OCR只能作为辅助。如果有多本，选择最左侧的那一本的标题中心。"
            "图中一定存在目标书籍，必须输出一个坐标，不允许放弃。最终只输出JSON。\n\n"
            '输出格式（必须严格遵守）：\n'
            '{"found": true, "point": [x, y], "confidence": 0~1, "reason": "..."}'
        )

    def run(self, image_path: str, title: str, author: str, publisher: str,
            result_store: dict):
        t0 = time.time()
        prompt = self._build_prompt(title, author, publisher)
        try:
            response = ollama.chat(
                model=self.model,
                messages=[{
                    'role': 'user', 'content': prompt,
                    'images': [image_path],
                }],
                options=self.options,
                format='json',
                keep_alive=-1,
            )
            result = json.loads(response['message']['content'])
        except Exception as e:
            result = {'found': False, 'error': str(e)}

        elapsed = round(time.time() - t0, 2)
        result['_inference_time'] = elapsed
        result_store['qwen'] = result
        status = "✓" if result.get('found') else "✗"
        print(f"[Qwen] {status} 完了 {elapsed}s  "
              f"point={result.get('point')}  conf={result.get('confidence')}")


# ---------------------------------------------------------------------------
# SAM3 ワーカー（GPU 常駐）
# ---------------------------------------------------------------------------

class Sam3Worker:
    def __init__(self, checkpoint: str):
        self.checkpoint = checkpoint
        self.device     = "cuda" if torch.cuda.is_available() else "cpu"
        self.model      = None
        self.processor  = None
        # ランタイムで変更可能なパラメータ
        self.confidence_threshold = CONFIDENCE_THRESHOLD
        self.mask_bin_threshold   = MASK_BIN_THRESHOLD

    def load(self):
        """モデルを GPU に常駐させる（一度だけ呼ぶ）"""
        if self.model is not None:
            return
        print("[SAM3] モデルロード中 …")
        self.model = build_sam3_image_model(
            checkpoint_path=self.checkpoint,
            load_from_HF=False,
        )
        self.model.to(self.device)
        self.processor = Sam3Processor(self.model)
        print(f"[SAM3] ✓ 常駐完了  {gpu_mem_str()}")

    def run(self, image: Image.Image, prompt: str, result_store: dict):
        t0 = time.time()
        H, W = np.array(image).shape[:2]

        # --- set_image ---
        t_si = time.time()
        with torch.inference_mode(), torch.autocast(
            device_type=self.device, dtype=torch.bfloat16
        ):
            state = self.processor.set_image(image)
        t_si_done = time.time()

        # --- text prompt ---
        t_tp = time.time()
        with torch.inference_mode(), torch.autocast(
            device_type=self.device, dtype=torch.bfloat16
        ):
            output = self.processor.set_text_prompt(state=state, prompt=prompt)
        t_tp_done = time.time()

        # --- GPU → CPU ---
        t_cpu = time.time()
        masks_np  = output["masks"].cpu().numpy()
        boxes_np  = output["boxes"].cpu().float().numpy()
        scores_np = output["scores"].cpu().float().numpy()
        del output, state
        torch.cuda.empty_cache()
        t_cpu_done = time.time()

        # --- score 閾値で絞り込み ---
        n_raw = len(scores_np)
        keep = scores_np >= self.confidence_threshold
        masks_np  = masks_np[keep]
        boxes_np  = boxes_np[keep]
        scores_np = scores_np[keep]
        if len(scores_np) < n_raw:
            print(f"[SAM3] score 閾値 {self.confidence_threshold} で "
                  f"{n_raw} → {len(scores_np)} に絞り込み")

        # --- mask resize ---
        t_rs = time.time()
        resized_masks = []
        for mask in masks_np:
            if mask.ndim == 3:
                mask = mask[0]
            if mask.shape != (H, W):
                m = cv2.resize(
                    (mask > self.mask_bin_threshold).astype(np.uint8), (W, H),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            else:
                m = mask > self.mask_bin_threshold
            resized_masks.append(m)
        del masks_np
        t_rs_done = time.time()

        elapsed = round(time.time() - t0, 2)
        print(f"[SAM3] ✓ 完了 {elapsed}s  {len(resized_masks)} masks  "
              f"{gpu_mem_str()}")

        result_store['sam3'] = {
            'resized_masks':   resized_masks,
            'boxes_np':        boxes_np,
            'scores_np':       scores_np,
            '_inference_time': elapsed,
            '_detail_times': {
                'set_image':     round(t_si_done - t_si, 3),
                'text_prompt':   round(t_tp_done - t_tp, 3),
                'gpu_to_cpu':    round(t_cpu_done - t_cpu, 3),
                'mask_resize':   round(t_rs_done - t_rs, 3),
            },
        }


# ---------------------------------------------------------------------------
# 結果合成
# ---------------------------------------------------------------------------

def point_in_mask(mask_bool: np.ndarray, point: list) -> bool:
    """point [x, y] が mask 内にあるかどうか"""
    x, y = int(point[0]), int(point[1])
    H, W = mask_bool.shape
    if 0 <= x < W and 0 <= y < H:
        return bool(mask_bool[y, x])
    return False


def merge_results(qwen_result: dict, sam3_result: dict,
                  iou_thresh: float = IOU_THRESH) -> dict:
    """
    ポイントベースマッチング:
      1. Qwen が出力した point [x, y] が含まれる mask を探す
      2. 複数の mask にヒットした場合 → SAM3 score 最高を選択
      3. ヒットなし → point 周辺を拡張探索（半径5,10,20px）
      4. それでもなし → マッチ失敗
    """
    qwen_point = qwen_result.get('point') if qwen_result.get('found') else None

    if qwen_point is None:
        print("[Merge] Qwen 未検出 → SAM3 最高スコア mask をフォールバック")
        if sam3_result['scores_np'].size == 0:
            return {"target_mask": None, "target_box_sam3": None,
                    "target_score": None, "target_iou": None,
                    "qwen_point": None, "match_method": None}
        best = int(np.argmax(sam3_result['scores_np']))
        return {
            "target_mask":     sam3_result['resized_masks'][best],
            "target_box_sam3": sam3_result['boxes_np'][best].tolist(),
            "target_score":    float(sam3_result['scores_np'][best]),
            "target_iou":      None,
            "qwen_point":      None,
            "match_method":    "sam3_fallback",
        }

    masks = sam3_result['resized_masks']
    n = len(masks)
    cx, cy = int(qwen_point[0]), int(qwen_point[1])

    # --- 直接ヒット判定 ---
    hits = [i for i in range(n) if point_in_mask(masks[i], qwen_point)]

    if hits:
        # 複数ヒットの場合は SAM3 score 最高を選択
        best = max(hits, key=lambda i: float(sam3_result['scores_np'][i]))
        method = "point_direct"
        if len(hits) > 1:
            print(f"[Merge] point=({cx},{cy}) が {len(hits)} 個の mask にヒット "
                  f"→ score 最高の idx={best} を選択")
        else:
            print(f"[Merge] ✓ point=({cx},{cy}) → idx={best}  "
                  f"SAM3 score={sam3_result['scores_np'][best]:.3f}")
        return {
            "target_mask":     masks[best],
            "target_box_sam3": sam3_result['boxes_np'][best].tolist(),
            "target_score":    float(sam3_result['scores_np'][best]),
            "target_iou":      None,
            "qwen_point":      qwen_point,
            "match_method":    method,
        }

    # --- 拡張探索: point 周辺のピクセルをサンプリング ---
    print(f"[Merge] point=({cx},{cy}) 直接ヒットなし → 周辺探索")
    H, W = masks[0].shape if n > 0 else (0, 0)

    for radius in [5, 10, 20]:
        sample_points = [
            (cx - radius, cy), (cx + radius, cy),
            (cx, cy - radius), (cx, cy + radius),
            (cx - radius, cy - radius), (cx + radius, cy - radius),
            (cx - radius, cy + radius), (cx + radius, cy + radius),
        ]
        hit_counts = [0] * n
        for sx, sy in sample_points:
            if 0 <= sx < W and 0 <= sy < H:
                for i in range(n):
                    if masks[i][sy, sx]:
                        hit_counts[i] += 1

        max_hits = max(hit_counts) if hit_counts else 0
        if max_hits > 0:
            # 最多ヒットの mask、同数なら score 最高
            candidates = [i for i in range(n) if hit_counts[i] == max_hits]
            best = max(candidates, key=lambda i: float(sam3_result['scores_np'][i]))
            print(f"[Merge] ✓ 半径{radius}px で idx={best} にヒット "
                  f"({max_hits}/8点)  "
                  f"SAM3 score={sam3_result['scores_np'][best]:.3f}")
            return {
                "target_mask":     masks[best],
                "target_box_sam3": sam3_result['boxes_np'][best].tolist(),
                "target_score":    float(sam3_result['scores_np'][best]),
                "target_iou":      None,
                "qwen_point":      qwen_point,
                "match_method":    f"point_expand_r{radius}",
            }

    print(f"[Merge] ✗ マッチ失敗  point=({cx},{cy})  "
          f"半径20pxまで探索してもヒットなし")
    return {
        "target_mask": None, "target_box_sam3": None,
        "target_score": None, "target_iou": None,
        "qwen_point": qwen_point,
        "match_method": "none",
    }


# ---------------------------------------------------------------------------
# 可視化・保存
# ---------------------------------------------------------------------------

def save_outputs(image: Image.Image, merge: dict, qwen: dict, sam3: dict,
                 out_dir: str, run_config: dict, run_id: int = 0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.font_manager as fm
    import shutil

    # --- 日本語フォント設定（豆腐文字対策） ---
    for font_candidate in ['Noto Sans CJK JP', 'IPAexGothic', 'IPAGothic',
                            'TakaoGothic', 'VL Gothic', 'Noto Sans CJK SC']:
        if any(font_candidate in f.name for f in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = font_candidate
            break
    plt.rcParams['axes.unicode_minus'] = False

    os.makedirs(out_dir, exist_ok=True)
    img_array = np.array(image)
    H, W = img_array.shape[:2]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8))

    # --- 上部に書籍情報をタイトルとして表示 ---
    title     = run_config.get('title', '')
    author    = run_config.get('author', '') or '—'
    publisher = run_config.get('publisher', '') or '—'
    matched   = merge['target_mask'] is not None
    status_txt = "✓ 検出成功" if matched else "✗ 未検出"
    status_color = 'green' if matched else 'red'

    fig.suptitle(
        f"title: {title}    author: {author}    publisher: {publisher}",
        fontsize=13, fontweight='bold', y=0.99,
    )
    # ステータスを副題として
    fig.text(0.5, 0.945,
             f"[{status_txt}]  method={merge.get('match_method', '—')}  "
             f"image={os.path.basename(run_config.get('image_path', ''))}",
             ha='center', fontsize=10, color=status_color)

    # 1. Qwen point
    axes[0].imshow(image)
    axes[0].set_title("Qwen Detection (Point)")
    if merge.get('qwen_point'):
        px, py = merge['qwen_point']
        axes[0].plot(px, py, 'o', color='lime', markersize=12,
                     markeredgecolor='black', markeredgewidth=2)
        axes[0].text(px + 10, py, f"conf={qwen.get('confidence', '?')}",
                     color='lime', fontsize=9,
                     bbox=dict(fc='black', alpha=0.5, pad=2))
    axes[0].axis('off')

    # 2. SAM3 全 masks
    n_masks = len(sam3['resized_masks'])
    colors = plt.cm.Set3(np.linspace(0, 1, max(n_masks, 1)))
    overlay = img_array.copy().astype(float)
    for m, c in zip(sam3['resized_masks'], colors):
        overlay[m] = overlay[m] * 0.4 + np.array(c[:3]) * 255 * 0.6
    axes[1].imshow(overlay.astype(np.uint8))
    axes[1].set_title(f"SAM3 All Masks ({n_masks})")
    axes[1].axis('off')

    # 3. 合成結果
    axes[2].imshow(image)
    axes[2].set_title("Merged Result")
    if merge['target_mask'] is not None:
        hl = np.zeros((H, W, 4), dtype=np.uint8)
        hl[merge['target_mask']] = [255, 50, 50, 160]
        axes[2].imshow(hl)
    if merge['target_box_sam3']:
        x1, y1, x2, y2 = merge['target_box_sam3']
        axes[2].add_patch(plt.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            fill=False, edgecolor='red', linewidth=2))
    if merge.get('qwen_point'):
        px, py = merge['qwen_point']
        axes[2].plot(px, py, 'o', color='lime', markersize=12,
                     markeredgecolor='black', markeredgewidth=2)
    axes[2].legend(
        handles=[
            mpatches.Patch(color='red',  label='SAM3 target mask/bbox'),
            mpatches.Patch(color='lime', label='Qwen point'),
        ], loc='lower right', fontsize=8)
    axes[2].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    result_path = os.path.join(out_dir, "result.png")
    plt.savefig(result_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # --- gallery フォルダにコピー（確認効率化） ---
    # ファイル名に書名と検出結果を含めて、一覧で見分けやすくする
    os.makedirs(GALLERY_DIR, exist_ok=True)
    safe_title = "".join(c for c in title if c.isalnum() or c in "ぁ-んァ-ン一-龯ー") [:20]
    status_tag = "OK" if matched else "NG"
    gallery_name = f"r{run_id:03d}_{status_tag}_{safe_title}.png"
    try:
        shutil.copy(result_path, os.path.join(GALLERY_DIR, gallery_name))
    except Exception as e:
        print(f"[Save] gallery コピー失敗: {e}")

    # JSON
    summary = {
        "config": run_config,
        "qwen": {
            "found": qwen.get('found'), "point": qwen.get('point'),
            "confidence": qwen.get('confidence'), "reason": qwen.get('reason'),
            "inference_time": qwen.get('_inference_time'),
        },
        "sam3": {
            "num_masks": n_masks,
            "inference_time": sam3.get('_inference_time'),
            "detail_times": sam3.get('_detail_times'),
        },
        "merge": {
            "qwen_point": merge.get('qwen_point'),
            "target_box_sam3": merge['target_box_sam3'],
            "target_score": merge['target_score'],
            "target_iou": merge.get('target_iou'),
            "match_method": merge.get('match_method'),
        },
    }
    with open(os.path.join(out_dir, "summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    # 目標 mask
    if merge['target_mask'] is not None:
        np.savez_compressed(os.path.join(out_dir, "target_mask.npz"),
                            mask=merge['target_mask'])

    print(f"[Save] 📁 {out_dir}/")


# ---------------------------------------------------------------------------
# 1 回の推理サイクル
# ---------------------------------------------------------------------------

def run_once(qwen_worker: QwenWorker, sam3_worker: Sam3Worker,
             image_path: str, title: str, author: str, publisher: str,
             sam3_prompt: str, run_id: int) -> dict:

    timer = StepTimer()
    torch.cuda.reset_peak_memory_stats()

    out_dir = os.path.join(
        OUTPUT_BASE,
        datetime.now().strftime(f"parallel_%Y%m%d_%H%M%S_r{run_id:03d}"),
    )

    # --- 画像ロード ---
    image = Image.open(image_path).convert("RGB")
    H, W = np.array(image).shape[:2]
    timer.lap("画像ロード")
    print(f"[Run {run_id}] 画像 {W}x{H}")

    # --- 並列実行 ---
    result_store = {}

    t_qwen = threading.Thread(
        target=qwen_worker.run,
        args=(image_path, title, author, publisher, result_store),
        daemon=True,
    )
    t_sam3 = threading.Thread(
        target=sam3_worker.run,
        args=(image, sam3_prompt, result_store),
        daemon=True,
    )

    print(f"[Run {run_id}] 🚀 並列推理スタート")
    t_parallel = time.time()
    t_qwen.start()
    t_sam3.start()
    t_qwen.join()
    t_sam3.join()
    parallel_elapsed = time.time() - t_parallel
    timer.lap(f"並列推理 (実測)")

    # --- 合成 ---
    merge = merge_results(result_store['qwen'], result_store['sam3'])
    timer.lap("IoU 合成")

    # --- 保存 ---
    run_config = {
        "image_path": image_path, "title": title,
        "author": author, "publisher": publisher,
    }
    if SAVE_VISUALS:
        save_outputs(image, merge, result_store['qwen'], result_store['sam3'],
                     out_dir, run_config, run_id)
    timer.lap("保存")

    # --- サマリー ---
    qwen_t = result_store['qwen'].get('_inference_time', 0)
    sam3_t = result_store['sam3'].get('_inference_time', 0)
    sam3_detail = result_store['sam3'].get('_detail_times', {})
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    sequential = qwen_t + sam3_t

    print(f"\n{'='*60}")
    print(f"  Run #{run_id} 結果サマリー")
    print(f"{'='*60}")
    print(f"  Qwen 推論         : {qwen_t}s")
    print(f"  SAM3 推論 (合計)  : {sam3_t}s")
    for k, v in sam3_detail.items():
        print(f"    └ {k:<16}: {v}s")
    print(f"  並列実測時間       : {parallel_elapsed:.2f}s "
          f"(逐次なら {sequential:.2f}s)")
    if sequential > 0:
        print(f"  並列短縮率         : {(1 - parallel_elapsed / sequential) * 100:.1f}%")
    if merge['target_mask'] is not None:
        print(f"  目標 mask         : 検出成功  method={merge.get('match_method')}  "
              f"score={merge['target_score']:.3f}")
    else:
        print(f"  目標 mask         : 未検出  method={merge.get('match_method')}")
    print(f"  GPU ピーク        : {peak_gb:.2f}GB")
    print(timer.summary())

    return merge


# ---------------------------------------------------------------------------
# バッチファイル読み込み
# ---------------------------------------------------------------------------

def parse_batch_file(filepath: str) -> list[dict]:
    """
    batch_list.txt を読み込み、タスクのリストを返す。

    書式:  画像パス | title=書名 | author=著者 | publisher=出版社
    - title は必須、author / publisher は省略可
    - # で始まる行と空行はスキップ
    """
    tasks = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_num, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue

            parts = [p.strip() for p in line.split('|')]
            if len(parts) < 2:
                print(f"  ⚠ 行 {line_num}: フィールド不足、スキップ → {line}")
                continue

            image_path = parts[0]
            task = {
                'image_path': image_path,
                'title':      '',
                'author':     '',
                'publisher':  '',
            }

            for part in parts[1:]:
                if '=' not in part:
                    print(f"  ⚠ 行 {line_num}: 「key=value」形式でない → {part}")
                    continue
                key, value = part.split('=', 1)
                key = key.strip().lower()
                value = value.strip()
                if key in task:
                    task[key] = value
                else:
                    print(f"  ⚠ 行 {line_num}: 不明なキー「{key}」→ 無視")

            if not task['title']:
                print(f"  ⚠ 行 {line_num}: title が未指定、スキップ")
                continue

            if not os.path.isfile(task['image_path']):
                print(f"  ⚠ 行 {line_num}: 画像が見つからない → {task['image_path']}")
                # スキップせず続行（実行時にエラーが出る）

            tasks.append(task)

    return tasks


def run_batch(qwen_worker: QwenWorker, sam3_worker: Sam3Worker,
              filepath: str, sam3_prompt: str, start_run_id: int) -> int:
    """
    バッチファイルを読み込み、全タスクを順次実行する。
    戻り値: 最終 run_id
    """
    tasks = parse_batch_file(filepath)
    if not tasks:
        print("  タスクが見つかりませんでした。")
        return start_run_id

    print(f"\n📋 バッチ: {len(tasks)} 件のタスクを読み込みました")
    for i, t in enumerate(tasks, 1):
        print(f"  [{i}] {t['title']}  ({os.path.basename(t['image_path'])})")
    print()

    batch_timer = StepTimer()
    results_summary = []
    run_id = start_run_id

    for i, task in enumerate(tasks, 1):
        run_id += 1
        print(f"\n{'━'*60}")
        print(f"  バッチ [{i}/{len(tasks)}]  Run #{run_id}")
        print(f"  書籍: 「{task['title']}」  著者: {task['author'] or '—'}  "
              f"出版社: {task['publisher'] or '—'}")
        print(f"  画像: {task['image_path']}")
        print(f"{'━'*60}")

        try:
            merge = run_once(
                qwen_worker, sam3_worker,
                image_path=task['image_path'],
                title=task['title'],
                author=task['author'],
                publisher=task['publisher'],
                sam3_prompt=sam3_prompt,
                run_id=run_id,
            )
            results_summary.append({
                'index':        i,
                'run_id':       run_id,
                'title':        task['title'],
                'image':        os.path.basename(task['image_path']),
                'found':        merge.get('target_mask') is not None,
                'qwen_point':   merge.get('qwen_point'),
                'match_method': merge.get('match_method'),
            })
        except Exception as e:
            print(f"\n❌ エラー: {e}")
            import traceback
            traceback.print_exc()
            results_summary.append({
                'index':   i,
                'run_id':  run_id,
                'title':   task['title'],
                'image':   os.path.basename(task['image_path']),
                'found':   False,
                'iou':     None,
                'match_method': 'error',
                'error':   str(e),
            })

    batch_timer.lap("バッチ全体")

    # --- バッチ全体のサマリー ---
    total   = len(results_summary)
    success = sum(1 for r in results_summary if r['found'])

    print(f"\n{'='*60}")
    print(f"  バッチ完了サマリー")
    print(f"{'='*60}")
    print(f"  総タスク数  : {total}")
    print(f"  mask 検出   : {success}/{total}  ({success/total*100:.1f}%)")
    print(f"  経過時間    : {batch_timer.total():.1f}s")
    print(f"{'─'*60}")
    for r in results_summary:
        status = "✓" if r['found'] else "✗"
        pt = r.get('qwen_point')
        pt_str = f"({pt[0]},{pt[1]})" if pt else "(—,—)"
        method  = r.get('match_method', '—')
        print(f"  {status} [{r['index']:2d}] {r['title']:<30} "
              f"point={pt_str:<12} method={method}")
    print(f"{'='*60}\n")

    # バッチ結果JSONを保存
    batch_json_dir = os.path.join(OUTPUT_BASE,
                                  datetime.now().strftime("batch_%Y%m%d_%H%M%S"))
    os.makedirs(batch_json_dir, exist_ok=True)
    batch_json_path = os.path.join(batch_json_dir, "batch_summary.json")
    with open(batch_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "source_file": filepath,
            "total": total,
            "success": success,
            "success_rate": round(success / total * 100, 1) if total > 0 else 0,
            "elapsed_seconds": round(batch_timer.total(), 1),
            "results": results_summary,
        }, f, indent=4, ensure_ascii=False)
    print(f"📄 バッチサマリー: {batch_json_path}\n")

    return run_id


# ---------------------------------------------------------------------------
# メイン：常駐 + 対話ループ
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 60)
    print("  Book Finder — 常駐モード")
    print("  モデルを一度ロードし、Enter で推理を繰り返す")
    print("=" * 60 + "\n")

    # ---- 1. モデルロード（一度だけ） ----
    load_timer = StepTimer()

    qwen_worker = QwenWorker(QWEN_MODEL)
    qwen_worker.load()
    load_timer.lap("Qwen ロード")

    sam3_worker = Sam3Worker(SAM3_CKPT)
    sam3_worker.load()
    load_timer.lap("SAM3 ロード")

    print(f"\n✅ 両モデル常駐完了  {gpu_mem_str()}")
    print(load_timer.summary())

    # ---- 2. 現在の設定を表示 ----
    current = {
        'image_path': IMAGE_PATH,
        'title':      TITLE,
        'author':     AUTHOR,
        'publisher':  PUBLISHER,
        'sam3_prompt': SAM3_PROMPT,
    }

    def show_config():
        print("\n📋 現在の設定:")
        for k, v in current.items():
            print(f"  {k}: {v}")
        print(f"  ── SAM3 パラメータ ──")
        print(f"  confidence_threshold: {sam3_worker.confidence_threshold}")
        print(f"  mask_bin_threshold:   {sam3_worker.mask_bin_threshold}")
        print()

    show_config()

    # ---- 3. 対話ループ ----
    run_id = 0
    print("操作ガイド:")
    print("  Enter                    → 推理実行")
    print("  batch /home/book/デスクトップ/booklist/batch_list_  → バッチ実行")
    print("  set KEY VALUE            → 設定変更  (例: set title 鬼滅の刃)")
    print("  config                   → 現在の設定を表示")
    print("  q                        → 終了\n")

    while True:
        try:
            cmd = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break

        if cmd.lower() == 'q':
            print("終了します。")
            break

        if cmd.lower() == 'config':
            show_config()
            continue

        if cmd.lower().startswith('set '):
            parts = cmd.split(maxsplit=2)
            if len(parts) != 3:
                print(f"  ✗ 使い方: set <key> <value>")
                continue
            key, value = parts[1], parts[2]
            if key in current:
                current[key] = value
                print(f"  ✓ {key} = {value}")
            elif key in ('confidence_threshold', 'mask_bin_threshold'):
                try:
                    fval = float(value)
                    if not 0.0 <= fval <= 1.0:
                        print(f"  ✗ {key} は 0.0〜1.0 の範囲で指定してください")
                        continue
                    setattr(sam3_worker, key, fval)
                    print(f"  ✓ sam3.{key} = {fval}")
                except ValueError:
                    print(f"  ✗ {value} は数値ではありません")
            else:
                valid = '|'.join(list(current.keys()) +
                                 ['confidence_threshold', 'mask_bin_threshold'])
                print(f"  ✗ 不明なキー。使えるキー: <{valid}>")
            continue

        if cmd.lower().startswith('batch '):
            batch_path = cmd.split(maxsplit=1)[1].strip()
            if not os.path.isfile(batch_path):
                print(f"  ✗ ファイルが見つかりません: {batch_path}")
                continue
            run_id = run_batch(
                qwen_worker, sam3_worker,
                filepath=batch_path,
                sam3_prompt=current['sam3_prompt'],
                start_run_id=run_id,
            )
            continue

        if cmd == '':
            run_id += 1
            print(f"\n{'─'*60}")
            print(f"  Run #{run_id}")
            print(f"{'─'*60}")
            try:
                run_once(
                    qwen_worker, sam3_worker,
                    image_path=current['image_path'],
                    title=current['title'],
                    author=current['author'],
                    publisher=current['publisher'],
                    sam3_prompt=current['sam3_prompt'],
                    run_id=run_id,
                )
            except Exception as e:
                print(f"\n❌ エラー: {e}")
                import traceback
                traceback.print_exc()
            continue

        print("  不明なコマンド。Enter / batch / set / config / q を使ってください。")


if __name__ == '__main__':
    main()