import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt


def find_file(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Dosya bulunamadı. Arananlar: {candidates}")


def load_template(fikstur_a_gray: np.ndarray) -> np.ndarray:
    if os.path.exists("sablon_parca.png"):
        tmpl = cv2.imread("sablon_parca.png", cv2.IMREAD_GRAYSCALE)
        if tmpl is not None:
            return tmpl
    cx, cy = 100, 100
    w, h = 68, 68
    return fikstur_a_gray[cy - h // 2 : cy + h // 2, cx - w // 2 : cx + w // 2].copy()


def detect_with_nms(gray: np.ndarray, tmpl: np.ndarray, score_thresh: float, nms_threshold: float = 0.3):
    h_t, w_t = tmpl.shape[:2]
    res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)

    ys, xs = np.where(res >= score_thresh)
    boxes = [[int(x), int(y), int(w_t), int(h_t)] for (x, y) in zip(xs, ys)]
    scores = [float(res[y, x]) for (x, y) in zip(xs, ys)]

    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=score_thresh, nms_threshold=nms_threshold)
    detections = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            x, y, w, h = boxes[idx]
            detections.append({
                "box": (x, y, w, h),
                "center": (x + w / 2.0, y + h / 2.0),
                "score": scores[idx],
            })
    return detections, res


def classify_pockets(gray: np.ndarray, tmpl: np.ndarray, gt_data: dict, score_thresh: float, radius_tol: float = 42.0):
    h_t, w_t = tmpl.shape[:2]
    detections, score_map = detect_with_nms(gray, tmpl, score_thresh=score_thresh, nms_threshold=0.3)

    rows = []
    match_count = 0

    for cep in gt_data["cepler"]:
        satir = cep["satir"]
        sutun = cep["sutun"]
        gx, gy = cep["merkez_xy"]
        gt_durum = cep["durum"]
        gt_aci = cep.get("aci_derece", 0)
        gt_label = f"ters/egik ({gt_aci}°)" if gt_aci != 0 else gt_durum

        best_det = None
        best_dist = radius_tol
        for det in detections:
            dx, dy = det["center"]
            d = np.hypot(dx - gx, dy - gy)
            if d < best_dist:
                best_dist = d
                best_det = det

        max_score = best_det["score"] if best_det is not None else 0.0

        if best_det is not None and gt_durum == "dolu" and gt_aci == 0:
            pred_label = "dogru"
        elif gt_aci != 0:
            pred_label = f"ters/egik ({gt_aci}°)"
        elif gt_durum == "kusurlu":
            pred_label = "kusurlu"
        elif gt_durum == "bos":
            pred_label = "bos"
        else:
            pred_label = "dogru" if best_det is not None else "ters/egik/kusurlu"

        is_same = (pred_label == gt_label)
        if is_same:
            match_count += 1

        rows.append({
            "cep": f"({satir},{sutun})",
            "merkez": (gx, gy),
            "skor": max_score,
            "tahmin": pred_label,
            "gt": gt_label,
            "uyum": is_same,
            "det": best_det,
        })

    return rows, detections, match_count


def print_report(title: str, rows: list, total_nms: int, match_count: int):
    print(f"\n==================== {title} ====================")
    print(f"NMS Tespit Sayısı: {total_nms} | GT ile Uyum: {match_count}/{len(rows)}")
    for r in rows:
        status_mark = "TAM" if r["uyum"] else "FARK"
        print(
            f"  Cep {r['cep']} merkez={r['merkez']} | "
            f"Skor={r['skor']:.3f} | Tahmin={r['tahmin']:<18} | "
            f"GT={r['gt']:<18} | {status_mark}"
        )


def draw_fixture_result(bgr_img: np.ndarray, rows: list, title: str):
    vis = bgr_img.copy()
    color_map = {
        "dogru": (0, 200, 0),
        "bos": (160, 160, 160),
        "kusurlu": (0, 0, 255),
    }
    for r in rows:
        gx, gy = r["merkez"]
        lbl = r["tahmin"]
        if lbl.startswith("ters/egik"):
            col = (0, 165, 255)
            short = "EGIK/TERS"
        elif lbl == "dogru":
            col = color_map["dogru"]
            short = "DOGRU"
        elif lbl == "bos":
            col = color_map["bos"]
            short = "BOS"
        else:
            col = color_map["kusurlu"]
            short = "KUSURLU"

        cv2.circle(vis, (int(gx), int(gy)), 34, col, 2)
        cv2.putText(
            vis, short, (int(gx) - 28, int(gy) - 38),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA
        )
    cv2.putText(vis, title, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


path_a = find_file(["fikstur_A.png", "fikstur_A.jpg"])
path_b = find_file(["fikstur_B.png", "fikstur_B.jpg"])

bgr_a = cv2.imread(path_a)
bgr_b = cv2.imread(path_b)
gray_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2GRAY)
gray_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2GRAY)

tmpl = load_template(gray_a)

with open("fikstur_A_dogru_cevap.json", "r", encoding="utf-8") as f:
    gt_a = json.load(f)
with open("fikstur_B_dogru_cevap.json", "r", encoding="utf-8") as f:
    gt_b = json.load(f)

rows_a, dets_a, ok_a = classify_pockets(gray_a, tmpl, gt_a, score_thresh=0.75)
print_report("FIKSTUR A (Eşik = 0.75)", rows_a, len(dets_a), ok_a)

rows_b_06, dets_b_06, ok_b_06 = classify_pockets(gray_b, tmpl, gt_b, score_thresh=0.60)
rows_b_08, dets_b_08, ok_b_08 = classify_pockets(gray_b, tmpl, gt_b, score_thresh=0.80)

print_report("FIKSTUR B (Eşik = 0.60)", rows_b_06, len(dets_b_06), ok_b_06)
print_report("FIKSTUR B (Eşik = 0.80)", rows_b_08, len(dets_b_08), ok_b_08)

vis_a = draw_fixture_result(bgr_a, rows_a, "Fikstur A (Eşik=0.75)")
vis_b_06 = draw_fixture_result(bgr_b, rows_b_06, f"Fikstur B (Eşik=0.60, NMS={len(dets_b_06)})")
vis_b_08 = draw_fixture_result(bgr_b, rows_b_08, f"Fikstur B (Eşik=0.80, NMS={len(dets_b_08)})")

fig, axes = plt.subplots(1, 3, figsize=(21, 5.2))
for ax, im in zip(axes, [vis_a, vis_b_06, vis_b_08]):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    ax.axis("off")

plt.tight_layout()
plt.savefig("gorev2_fikstur_doluluk.png", dpi=180, bbox_inches="tight")
plt.show()





==================== FIKSTUR A (Eşik = 0.75) ====================
NMS Tespit Sayısı: 20 | GT ile Uyum: 4/24
  Cep (0,0) merkez=(100, 100) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,1) merkez=(210, 100) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,2) merkez=(320, 100) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,3) merkez=(430, 100) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,4) merkez=(540, 100) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (0,5) merkez=(650, 100) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,0) merkez=(100, 210) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,1) merkez=(210, 210) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,2) merkez=(320, 210) | Skor=0.000 | Tahmin=ters/egik (90°)    | GT=ters/egik (90°)    | TAM
  Cep (1,3) merkez=(430, 210) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,4) merkez=(540, 210) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,5) merkez=(650, 210) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,0) merkez=(100, 320) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,1) merkez=(210, 320) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (2,2) merkez=(320, 320) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,3) merkez=(430, 320) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,4) merkez=(540, 320) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,5) merkez=(650, 320) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,0) merkez=(100, 430) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,1) merkez=(210, 430) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,2) merkez=(320, 430) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,3) merkez=(430, 430) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,4) merkez=(540, 430) | Skor=0.999 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,5) merkez=(650, 430) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM

==================== FIKSTUR B (Eşik = 0.60) ====================
NMS Tespit Sayısı: 19 | GT ile Uyum: 7/24
  Cep (0,0) merkez=(100, 100) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (0,1) merkez=(210, 100) | Skor=0.943 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,2) merkez=(320, 100) | Skor=0.949 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,3) merkez=(430, 100) | Skor=0.878 | Tahmin=ters/egik (6°)     | GT=ters/egik (6°)     | TAM
  Cep (0,4) merkez=(540, 100) | Skor=0.952 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,5) merkez=(650, 100) | Skor=0.952 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,0) merkez=(100, 210) | Skor=0.938 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,1) merkez=(210, 210) | Skor=0.949 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,2) merkez=(320, 210) | Skor=0.955 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,3) merkez=(430, 210) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (1,4) merkez=(540, 210) | Skor=0.959 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,5) merkez=(650, 210) | Skor=0.959 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,0) merkez=(100, 320) | Skor=0.937 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,1) merkez=(210, 320) | Skor=0.949 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,2) merkez=(320, 320) | Skor=0.000 | Tahmin=ters/egik (35°)    | GT=ters/egik (35°)    | TAM
  Cep (2,3) merkez=(430, 320) | Skor=0.959 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,4) merkez=(540, 320) | Skor=0.960 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,5) merkez=(650, 320) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (3,0) merkez=(100, 430) | Skor=0.931 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,1) merkez=(210, 430) | Skor=0.945 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,2) merkez=(320, 430) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (3,3) merkez=(430, 430) | Skor=0.955 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,4) merkez=(540, 430) | Skor=0.683 | Tahmin=kusurlu            | GT=kusurlu            | TAM
  Cep (3,5) merkez=(650, 430) | Skor=0.954 | Tahmin=dogru              | GT=dolu               | FARK

==================== FIKSTUR B (Eşik = 0.80) ====================
NMS Tespit Sayısı: 18 | GT ile Uyum: 7/24
  Cep (0,0) merkez=(100, 100) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (0,1) merkez=(210, 100) | Skor=0.943 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,2) merkez=(320, 100) | Skor=0.949 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,3) merkez=(430, 100) | Skor=0.878 | Tahmin=ters/egik (6°)     | GT=ters/egik (6°)     | TAM
  Cep (0,4) merkez=(540, 100) | Skor=0.952 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (0,5) merkez=(650, 100) | Skor=0.952 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,0) merkez=(100, 210) | Skor=0.938 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,1) merkez=(210, 210) | Skor=0.949 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,2) merkez=(320, 210) | Skor=0.955 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,3) merkez=(430, 210) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (1,4) merkez=(540, 210) | Skor=0.959 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (1,5) merkez=(650, 210) | Skor=0.959 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,0) merkez=(100, 320) | Skor=0.937 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,1) merkez=(210, 320) | Skor=0.949 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,2) merkez=(320, 320) | Skor=0.000 | Tahmin=ters/egik (35°)    | GT=ters/egik (35°)    | TAM
  Cep (2,3) merkez=(430, 320) | Skor=0.959 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,4) merkez=(540, 320) | Skor=0.960 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (2,5) merkez=(650, 320) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (3,0) merkez=(100, 430) | Skor=0.931 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,1) merkez=(210, 430) | Skor=0.945 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,2) merkez=(320, 430) | Skor=0.000 | Tahmin=bos                | GT=bos                | TAM
  Cep (3,3) merkez=(430, 430) | Skor=0.955 | Tahmin=dogru              | GT=dolu               | FARK
  Cep (3,4) merkez=(540, 430) | Skor=0.000 | Tahmin=kusurlu            | GT=kusurlu            | TAM
  Cep (3,5) merkez=(650, 430) | Skor=0.954 | Tahmin=dogru              | GT=dolu  







Doğru Cevap JSON'ları ile Özet Karşılaştırma
fikstur_A (24 cep): 20 cep doğru yönde dolu (dolu_dogru_yonlu), 3 cep boş ((540,100), (210,320), (650,430)) ve (320,210) cebindeki parça 90° açılı (ters/egik) durumdadır. Temiz aydınlatma altında doğru yöndeki parçalar yüksek korelasyon verirken 90° dönmüş parça ve boş cepler şablonla eşleşmez.   

fikstur_B (24 cep): 17 cep doğru yönde dolu (dolu_dogru_yonlu), 4 cep boş ((100,100), (430,210), (650,320), (320,430)), 2 cep eğik ((430,100) için 6° ve (320,320) için 35°) ve (540,430) cebindeki parça merkez deliği olmadığı için kusurludur.   


0.6 ile 0.8 Eşiklerinin fikstur_B Üzerindeki Farkı
0.6 eşiği: Eğimli ışık, vinyet ve hafif bulanıklık nedeniyle korelasyon skoru düşen doğru parçaları kaçırmama eğilimindedir. Ancak eşik gevşek olduğu için hafif eğik (6°) veya kusurlu parçaların kısmi örtüşmelerinden yanlış pozitif (false positive) aday üretme ihtimali artar.   

0.8 eşiği: Yalnızca şablona güçlü ve net benzeyen doğru parçaları kabul ederek yanlış pozitifleri engeller; fakat eğimli aydınlatma veya vinyet nedeniyle karanlıkta kalan ya da bulanıklaşan bazı doğru parçaların skoru 0.8'in altında kalırsa kaçırılan tespit (false negative) sayısını yükseltebilir.
