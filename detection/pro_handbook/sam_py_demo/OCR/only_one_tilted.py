import json
from rapidfuzz import fuzz

from pathlib import Path
import json
from datetime import datetime
import numpy as np
import cv2
def unrotate_poly_to_original(poly, angle: int, w: int, h: int):
    """
    poly: [[x,y]x4]  (OCRが返す座標: 回転後画像座標)
    angle: doc_preprocessor_res["angle"] (0/90/180/270)
           ※ここでは「時計回り(angle)だけ回転された画像上の座標」を元に戻す前提
    w,h: 元画像サイズ（SAMと同じ画像の width/height）
    return: 元画像座標系に戻したpoly
    """
    pts = np.asarray(poly, dtype=np.float32)  # (4,2)
    x = pts[:, 0]
    y = pts[:, 1]

    a = int(angle) % 360
    if a == 0:
        xo, yo = x, y
    elif a == 90:
        # 90° clockwise の逆変換
        xo = y
        yo = (h - 1) - x
    elif a == 180:
        xo = (w - 1) - x
        yo = (h - 1) - y
    elif a == 270:
        # 270° clockwise (= 90° CCW) の逆変換
        xo = (w - 1) - y
        yo = x
    else:
        # 想定外はそのまま返す
        xo, yo = x, y

    return np.stack([xo, yo], axis=1).tolist()

def compute_min_arearect_list(masks, min_area_px=50):
    """
    masks: バイナリマスクのリスト/iterable
    return: 各マスクの minAreaRect（取れなければ None）のリスト
            rect = ((cx,cy),(w,h),angle)
    """
    min_arearect = []
    for m in masks:
        b = (np.asarray(m) > 0).astype(np.uint8)
        if b.sum() < min_area_px:
            min_arearect.append(None); continue
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            min_arearect.append(None); continue
        rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        min_arearect.append(rect if rect[1][0] * rect[1][1] > 1e-6 else None)
    return min_arearect

def rects_to_pts(rects):
    """rects: list of minAreaRect or None -> list of quad(4,2)"""
    quads = []
    for r in rects:
        if r is None:
            continue
        quads.append(cv2.boxPoints(r).astype(np.float32))
    return quads


def load_text_data(shot_dir):
    with open(shot_dir, "r", encoding="utf-8") as f:
        data = json.load(f)
    all_min_arearect = data.get("dt_polys", [])
    all_mojis = data.get("rec_texts", [])
    return all_min_arearect, all_mojis

def match_text_to_mask(all_boxes, all_mojis, sam_quads, rgb_path, forced_angle=None):
    img = cv2.imread(str(rgb_path))
    h, w = img.shape[:2]

    if forced_angle in (90, 180, 270):
        all_boxes = [unrotate_poly_to_original(p, forced_angle, w=w, h=h) for p in all_boxes]

    names = [f"mask_{i+1}" for i in range(len(sam_quads))]
    book_texts = {n: [] for n in names}

    # 返り値用に AABB も作る（必要なければ消してOK）
    book_boxes = {}
    for n, q in zip(names, sam_quads):
        q = np.asarray(q, np.float32)
        book_boxes[n] = {"x1": float(q[:,0].min()), "y1": float(q[:,1].min()),
                         "x2": float(q[:,0].max()), "y2": float(q[:,1].max())}

    for moji, quad in zip(all_mojis, all_boxes):
        pts = np.asarray(quad, np.float32)
        c = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))  # 重心

        matched = None
        for n, q in zip(names, sam_quads):
            poly = cv2.convexHull(np.asarray(q, np.float32).reshape(-1, 1, 2))
            if cv2.pointPolygonTest(poly, c, False) >= 0:  # 内部 or 辺上
                matched = n
                break

        if matched is not None:
            book_texts[matched].append(moji)  # どこにも入らなければ捨てる

    return book_texts, book_boxes

def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def match_book_name(query, book_texts, shot_dir, threshold=40.0):
    matches = []
    all_scores = []

    for name, text in book_texts.items():
        combined = " ".join(text) if isinstance(text, (list, tuple)) else str(text)
        score = int(fuzz.partial_ratio(query, combined))
        all_scores.append({"name": name, "score": score, "text": combined})

        if score > threshold:
            matches.append((name, score))

    matches.sort(key=lambda x: x[1], reverse=True)
    all_scores.sort(key=lambda d: d["score"], reverse=True)
    # 全スコアを保存（可視化=見れる形）
    save_json(Path(shot_dir) / "similarity_scores.json", {
        "query": query,
        "threshold": threshold,
        "scores": all_scores, # [{"name","score","text"}, ...]
    })


    return matches, all_scores



def match_text_to_mask_main(query, masks, shot_dir, threshold = 40, forced_angle = 90):
    # forced_angle: OCR が画像を時計回りに何度回して認識したかに合わせる。
    #   90  → OCRが90°回した画像で認識した場合（旧来の既定）。座標を元に戻す。
    #   0   → OCRが回さずに元画像で認識した場合。座標変換しない。
    ocr_json_path = shot_dir / "ocr_result.json"
    rgb_path = shot_dir / "after_init_rgb.png"
    sam_min_arearect = compute_min_arearect_list(masks)
    sam_rect_points = rects_to_pts(sam_min_arearect)
    all_text_min_arearects, all_texts = load_text_data(ocr_json_path)
    book_texts, book_boxes = match_text_to_mask(all_text_min_arearects, all_texts, sam_rect_points, 
                                                rgb_path, forced_angle=forced_angle)                                               
    matches, all_scores = match_book_name(query, book_texts, shot_dir, threshold)  # ★ここ

    results = []
    for name, score in matches:
        results.append({
            "name": name,
            "score": score,
            "box": book_boxes.get(name),
            "forced_angle": forced_angle
        })
    return results