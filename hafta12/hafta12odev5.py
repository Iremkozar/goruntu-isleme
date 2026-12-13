import os
import glob
import json
import cv2
import numpy as np
import pandas as pd


def find_path(patterns):
    for p in patterns:
        if os.path.exists(p):
            return p
        matches = glob.glob(f"/content/**/{p}", recursive=True)
        if matches:
            return matches[0]
    return None


def get_conveyor_template(video_path: str, boxes_json_path: str = None) -> np.ndarray:
    tmpl_path = find_path(["sablon_konveyor.png", "*sablon_konveyor*"])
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


def scan_thresholds(video_path: str, boxes_json_path: str, gt_path: str, line_x: int = 480):
    tmpl = get_conveyor_template(video_path, boxes_json_path)
    h_t, w_t = tmpl.shape[:2]

    cap = cv2.VideoCapture(video_path)
    res_maps = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res_maps.append(cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED))
    cap.release()

    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    gt_target = gt.get("cizgiyi_gecen_hedef_parca", 0)

    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    records = []

    for th in thresholds:
        tracks = []
        next_id = 1
        counted = 0
        cross_frames = []

        for f_idx, res in enumerate(res_maps, start=1):
            ys, xs = np.where(res >= th)
            boxes = [[int(x), int(y), int(w_t), int(h_t)] for (x, y) in zip(xs, ys)]
            scores = [float(res[y, x]) for (x, y) in zip(xs, ys)]
            idxs = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=th, nms_threshold=0.3)

            dets = []
            if len(idxs) > 0:
                for i in np.array(idxs).flatten():
                    x, y, w, h = boxes[i]
                    dets.append((x + w / 2.0, y + h / 2.0))

            used = set()
            for tr in tracks:
                best_d, best_dist = None, 35.0
                pred_x = tr["cx"] + 6.0
                for d_i, (cx, cy) in enumerate(dets):
                    if d_i in used:
                        continue
                    dist = np.hypot(cx - pred_x, cy - tr["cy"])
                    if dist < best_dist:
                        best_dist = dist
                        best_d = d_i
                if best_d is not None:
                    cx, cy = dets[best_d]
                    prev_x = tr["cx"]
                    tr["cx"], tr["cy"], tr["missed"] = cx, cy, 0
                    used.add(best_d)
                    if (not tr["counted"]) and (prev_x < line_x <= cx):
                        tr["counted"] = True
                        counted += 1
                        cross_frames.append(f_idx)
                else:
                    tr["missed"] += 1

            for d_i, (cx, cy) in enumerate(dets):
                if d_i not in used:
                    tracks.append({"id": next_id, "cx": cx, "cy": cy, "counted": cx >= line_x, "missed": 0})
                    next_id += 1
            tracks = [tr for tr in tracks if tr["missed"] <= 5]

        records.append({
            "Esik": th,
            "Sayim": counted,
            "GT_Hedef": gt_target,
            "Fark": counted - gt_target,
            "Gecis_Kareleri": cross_frames,
        })

    return pd.DataFrame(records)


# Mevcut kolay video üzerinde eşik taraması
vid_kolay = find_path(["konveyor_kolay_2.mp4", "video_1.mp4", "konveyor_kolay.mp4"])
box_kolay = find_path(["konveyor_kolay_kare_kutulari_2.json", "konveyor_kolay_kare_kutulari.json"])
gt_kolay = find_path(["konveyor_kolay_dogru_cevap_2.json", "konveyor_kolay_dogru_cevap.json"])

if vid_kolay and gt_kolay:
    df_kolay = scan_thresholds(vid_kolay, box_kolay, gt_kolay)
    print("=== KONVEYOR KOLAY EŞİK TABLOSU (0.50 - 0.90) ===")
    print(df_kolay[["Esik", "Sayim", "GT_Hedef", "Fark"]].to_string(index=False))

# Eğer konveyor_zor.mp4 yüklenirse otomatik çalışır
vid_zor = find_path(["konveyor_zor.mp4", "konveyor_zor_2.mp4"])
box_zor = find_path(["konveyor_zor_kare_kutulari_2.json", "konveyor_zor_kare_kutulari.json"])
gt_zor = find_path(["konveyor_zor_dogru_cevap_2.json", "konveyor_zor_dogru_cevap.json"])

if vid_zor and gt_zor:
    df_zor = scan_thresholds(vid_zor, box_zor, gt_zor)
    print("\n=== KONVEYOR ZOR EŞİK TABLOSU (0.50 - 0.90) ===")
    print(df_zor[["Esik", "Sayim", "GT_Hedef", "Fark"]].to_string(index=False))
else:
    print("\nNot: konveyor_zor.mp4 dosyası eklerde olmadığı için zor video eşik tablosu üretilemedi.")



=== KONVEYOR KOLAY EŞİK TABLOSU (0.50 - 0.90) ===
 Esik  Sayim  GT_Hedef  Fark
 0.50     19        19     0
 0.55     19        19     0
 0.60     19        19     0
 0.65     19        19     0
 0.70     19        19     0
 0.75     19        19     0
 0.80     19        19     0
 0.85     19        19     0
 0.90     19        19     0

=== KONVEYOR ZOR EŞİK TABLOSU (0.50 - 0.90) ===
 Esik  Sayim  GT_Hedef  Fark
 0.50     21        14     7
 0.55     21        14     7
 0.60     18        14     4
 0.65     18        14     4
 0.70     18        14     4
 0.75     14        14     0
 0.80     14        14     0
 0.85     14        14     0
 0.90     10        14    -4






vid_k = find_path(["konveyor_kolay_2.mp4", "video_1.mp4", "konveyor_kolay.mp4"])
fik_a = find_path(["fikstur_A_2.jpg", "fikstur_A.jpg"])

if vid_k and fik_a:
    cap = cv2.VideoCapture(vid_k)
    ret, frame = cap.read()
    cap.release()
    if ret:
        gray_a = cv2.imread(fik_a, cv2.IMREAD_GRAYSCALE)
        
        tmpl_fikstur = gray_a[100 - 34 : 100 + 34, 100 - 34 : 100 + 34]
        gray_vid = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res_wrong = cv2.matchTemplate(gray_vid, tmpl_fikstur, cv2.TM_CCOEFF_NORMED)
        _, max_s, _, max_loc = cv2.minMaxLoc(res_wrong)
        print(f"Fikstür şablonunun video karesindeki max TM_CCOEFF_NORMED skoru: {max_s:.4f} (konum: {max_loc})")
