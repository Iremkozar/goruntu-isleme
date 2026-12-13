import os
import glob
import json
import cv2
import numpy as np


def resolve_file(patterns):
    for p in patterns:
        if os.path.exists(p):
            return p
        matches = glob.glob(f"/content/**/{p}", recursive=True)
        if matches:
            return matches[0]
    return None


def get_template(video_path: str, boxes_json_path: str = None) -> np.ndarray:
    tmpl_path = resolve_file(["sablon_konveyor.png", "*sablon_konveyor*"])
    if tmpl_path is not None:
        tmpl = cv2.imread(tmpl_path, cv2.IMREAD_GRAYSCALE)
        if tmpl is not None:
            return tmpl

    cap = cv2.VideoCapture(video_path)
    if boxes_json_path and os.path.exists(boxes_json_path):
        with open(boxes_json_path, "r", encoding="utf-8") as f:
            bdata = json.load(f)
        for f_idx, objs in enumerate(bdata.get("kareler", [])):
            for obj in objs:
                if obj.get("tur") == "hedef":
                    cx, cy = obj["merkez_xy"]
                    if 50 <= cx <= 850 and 50 <= cy <= 480:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                        ret, frame = cap.read()
                        cap.release()
                        if ret:
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            w_s, h_s = 66, 66
                            x0 = max(0, int(round(cx - w_s / 2)))
                            y0 = max(0, int(round(cy - h_s / 2)))
                            return gray[y0 : y0 + h_s, x0 : x0 + w_s].copy()
    cap.release()
    raise FileNotFoundError("sablon_konveyor.png bulunamadı ve şablon karesi okunamadı.")


def count_conveyor(
    video_path: str,
    gt_path: str,
    out_video_path: str,
    boxes_json_path: str = None,
    threshold: float = 0.75,
    nms_threshold: float = 0.3,
    line_x: int = 480,
    belt_speed_px: float = 6.0,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {video_path}")

    tmpl = get_template(video_path, boxes_json_path)
    h_t, w_t = tmpl.shape[:2]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-3:
        fps = 30.0
    w_v = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_v = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (w_v, h_v))

    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    tracks = []
    next_id = 1
    counted_total = 0
    crossing_frames = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)

        ys, xs = np.where(res >= threshold)
        boxes = [[int(x), int(y), int(w_t), int(h_t)] for (x, y) in zip(xs, ys)]
        scores = [float(res[y, x]) for (x, y) in zip(xs, ys)]

        idxs = cv2.dnn.NMSBoxes(
            boxes, scores, score_threshold=threshold, nms_threshold=nms_threshold
        )

        detections = []
        if len(idxs) > 0:
            for i in np.array(idxs).flatten():
                x, y, w, h = boxes[i]
                detections.append({
                    "box": (x, y, w, h),
                    "cx": x + w / 2.0,
                    "cy": y + h / 2.0,
                    "score": scores[i],
                })

        used_det = set()
        for tr in tracks:
            best_idx = None
            best_dist = 35.0
            pred_x = tr["cx"] + belt_speed_px
            pred_y = tr["cy"]

            for d_i, det in enumerate(detections):
                if d_i in used_det:
                    continue
                dist = np.hypot(det["cx"] - pred_x, det["cy"] - pred_y)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = d_i

            if best_idx is not None:
                det = detections[best_idx]
                prev_cx = tr["cx"]
                tr["cx"] = det["cx"]
                tr["cy"] = det["cy"]
                tr["missed"] = 0
                used_det.add(best_idx)

                if (not tr["counted"]) and (prev_cx < line_x <= tr["cx"]):
                    tr["counted"] = True
                    counted_total += 1
                    crossing_frames.append(frame_idx)

                x1, y1, w_b, h_b = det["box"]
                col = (0, 255, 0) if tr["counted"] else (255, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x1 + w_b, y1 + h_b), col, 2)
                cv2.circle(
                    frame,
                    (int(round(tr["cx"])), int(round(tr["cy"]))),
                    4,
                    (0, 0, 255),
                    -1,
                )
                cv2.putText(
                    frame,
                    f"#{tr['id']} ({det['score']:.2f})",
                    (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    col,
                    1,
                    cv2.LINE_AA,
                )
            else:
                tr["missed"] += 1

        for d_i, det in enumerate(detections):
            if d_i not in used_det:
                tracks.append({
                    "id": next_id,
                    "cx": det["cx"],
                    "cy": det["cy"],
                    "counted": det["cx"] >= line_x,
                    "missed": 0,
                })
                next_id += 1

        tracks = [tr for tr in tracks if tr["missed"] <= 5]

        cv2.line(frame, (line_x, 0), (line_x, h_v), (0, 0, 255), 2)
        cv2.rectangle(frame, (15, 15), (380, 72), (25, 25, 25), -1)
        cv2.putText(
            frame,
            f"Sayac (x={line_x}): {counted_total} | Kare: {frame_idx}",
            (25, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    cap.release()
    writer.release()

    gt_count = gt.get("cizgiyi_gecen_hedef_parca")
    gt_frames = [g["kare"] for g in gt.get("gecisler", []) if g.get("tur") == "hedef"]

    print(f"Çıktı videosu kaydedildi: {out_video_path}")
    print(f"Bulunan Sayı : {counted_total} | Doğru Cevap : {gt_count} | Fark : {counted_total - gt_count:+d}")
    print(f"Bulunan Geçiş Kareleri ({len(crossing_frames)}): {crossing_frames}")
    print(f"GT Geçiş Kareleri      ({len(gt_frames)}): {gt_frames}")
    return counted_total, crossing_frames


video_kolay = resolve_file(["konveyor_kolay_2.mp4", "video_1.mp4", "konveyor_kolay.mp4"])
gt_kolay = resolve_file(["konveyor_kolay_dogru_cevap_2.json", "konveyor_kolay_dogru_cevap.json"])
boxes_kolay = resolve_file(["konveyor_kolay_kare_kutulari_2.json", "konveyor_kolay_kare_kutulari.json"])

if video_kolay and gt_kolay:
    count_conveyor(
        video_path=video_kolay,
        gt_path=gt_kolay,
        out_video_path="cikti_konveyor_kolay_sayac.mp4",
        boxes_json_path=boxes_kolay,
        threshold=0.75,
        line_x=480,
    )
else:
    print("Kolay video veya doğru cevap JSON dosyası bulunamadı.")

video_zor = resolve_file(["konveyor_zor.mp4", "konveyor_zor_2.mp4"])
if video_zor is None:
    print("\nNot: konveyor_zor.mp4 dosyası eklerde yer almadığı için zor video çalıştırılamadı.")




Çıktı videosu kaydedildi: cikti_konveyor_kolay_sayac.mp4
Bulunan Sayı : 19 | Doğru Cevap : 19 | Fark : +0
Bulunan Geçiş Kareleri (19): [116, 143, 178, 208, 242, 261, 285, 320, 345, 362, 395, 420, 440, 467, 498, 520, 546, 575, 599]
GT Geçiş Kareleri      (19): [115, 142, 177, 207, 241, 260, 284, 319, 344, 361, 394, 420, 439, 466, 497, 519, 545, 574, 598]
