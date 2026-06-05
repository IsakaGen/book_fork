#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ocr_server.py  ―― PaddleOCR 常駐ワーカー

【役割】
  PaddleOCR を「1回だけ」初期化して常駐させ、親プロセス（ベンチマーク本体）から
  stdin で「この shot_dir を処理しろ」という指示を受け取り、OCR を実行して
  ocr_result.json を書き出し、stdout で結果（所要時間など）を返す。

  → これにより、画像ごとに PaddleOCR を再ロードする無駄が無くなり、
    SAM 側の「モデル常駐」と計測条件を揃えられる。

【動かす環境】
  必ず PaddleOCR が入っている環境（例: .paadle_ocr の conda/venv）で実行すること。
  ベンチマーク本体（run_benchmark.py）とは別環境でよい。本体が subprocess で
  この python を起動する。

【プロトコル】(1行1メッセージ, JSON, 改行区切り)
  親→子 (stdin):
    {"cmd": "ocr",  "shot_dir": "/path/to/shotdir"}
    {"cmd": "ping"}
    {"cmd": "quit"}
  子→親 (stdout):
    {"event": "ready"}                                  起動完了（モデルロード済）
    {"event": "ocr_done", "shot_dir": "...",
     "ok": true, "infer_sec": 1.23, "n_texts": 12}      OCR 1枚完了
    {"event": "ocr_done", "shot_dir": "...",
     "ok": false, "error": "..."}                       失敗
    {"event": "pong"}
    {"event": "bye"}

  ※ stdout は「機械可読の JSON 行」専用にする。PaddleOCR が吐く大量のログは
    stderr に流れる（PaddleOCR は通常 stderr/標準ログに出す）ので、stdout を
    汚さないため print 系は一切使わず、sys.stdout には JSON 行だけを書く。

【向き補正について】
  旧 paddle_ocr_test.OCR_main では「必ず時計回り90°回す」処理が入っていたが、
  本サーバでは回転を行わない。下流の match_text_to_mask_main 側の forced_angle
  も 0 に揃えること。
"""
from __future__ import annotations

import sys
import json
import time
from pathlib import Path

import cv2
import numpy as np

# PaddleOCR はこの環境にだけ入っている想定
from paddleocr import PaddleOCR


def _write(obj: dict) -> None:
    """stdout に JSON を1行で書いて即 flush。"""
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build_ocr() -> PaddleOCR:
    """
    ユーザが実際に使っている paddle_ocr_test.py 末尾の設定に合わせる。
    ★ポイント: ocr_version="PP-OCRv5" だと mobile(軽量)モデルが既定で入るが、
      実運用は server 版を明示指定していた。対照組も実運用と揃える。
    """
    return PaddleOCR(
        lang="japan",
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="PP-OCRv5_server_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def run_ocr_once(ocr: PaddleOCR, shot_dir: Path) -> dict:
    """
    1枚分の OCR。after_init_rgb.png を読んでそのまま predict、
    ocr_result.json / ocr_overlay.png / before_init_rgb.png を保存。
    返り値: 計測用の dict（純粋な推論時間 infer_sec を含む）
    """
    img_path = shot_dir / "after_init_rgb.png"
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"image not found: {img_path}")

    t0 = time.time()
    result = ocr.predict(img)
    infer_sec = time.time() - t0

    res0 = result[0]

    # 旧コードと同じ成果物を残す（回転していない画像をそのまま保存）
    cv2.imwrite(str(shot_dir / "before_init_rgb.png"), img)
    res0.save_to_json(str(shot_dir / "ocr_result.json"))
    res0.save_to_img(str(shot_dir / "ocr_overlay.png"))

    # n_texts は計測用（ocr_result.json から数える）
    n_texts = 0
    try:
        data = json.loads((shot_dir / "ocr_result.json").read_text(encoding="utf-8"))
        n_texts = len(data.get("rec_texts", []))
    except Exception:
        pass

    return {"infer_sec": infer_sec, "n_texts": n_texts}


def main():
    # --- モデルロード（1回だけ・常駐）---
    t_load0 = time.time()
    ocr = build_ocr()
    load_sec = time.time() - t_load0
    _write({"event": "ready", "load_sec": load_sec})

    # --- コマンドループ ---
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as e:
            _write({"event": "error", "error": f"bad json: {e}"})
            continue

        cmd = msg.get("cmd")

        if cmd == "quit":
            _write({"event": "bye"})
            break

        elif cmd == "ping":
            _write({"event": "pong"})

        elif cmd == "ocr":
            shot_dir = Path(msg["shot_dir"])
            try:
                info = run_ocr_once(ocr, shot_dir)
                _write({
                    "event": "ocr_done",
                    "shot_dir": str(shot_dir),
                    "ok": True,
                    "infer_sec": info["infer_sec"],
                    "n_texts": info["n_texts"],
                })
            except Exception as e:
                _write({
                    "event": "ocr_done",
                    "shot_dir": str(shot_dir),
                    "ok": False,
                    "error": repr(e),
                })

        else:
            _write({"event": "error", "error": f"unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()