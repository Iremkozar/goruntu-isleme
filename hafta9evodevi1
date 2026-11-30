import cv2
import numpy as np
from matplotlib import pyplot as plt
from google.colab import files
from IPython.display import display, Javascript
from google.colab.output import eval_js
import base64


def request_camera_permission() -> bool:
    print("=== KAMERA ERİŞİM İZNİ TALEBİ ===")
    print("Bu uygulama hareket tespiti ve hareketli ROI içinde ten rengi analizi için kamera/video erişimi istiyor.")
    cevap = input("Kameraya erişim izni veriyor musunuz? (e/h): ").strip().lower()
    if cevap in ("e", "evet", "y", "yes"):
        print("[OK] İzin onaylandı.\n")
        return True
    print("[İPTAL] İzin verilmedi.")
    return False


def capture_webcam_frames(num_frames: int = 12, delay_ms: int = 180):
    """Colab'de tarayıcı kamerasından ardışık kareler yakalar (tarayıcı kamera izni ister)."""
    js = f"""
    async function captureFrames() {{
        const div = document.createElement('div');
        const video = document.createElement('video');
        video.style.display = 'block';
        video.autoplay = true;
        div.appendChild(video);
        document.body.appendChild(div);

        const stream = await navigator.mediaDevices.getUserMedia({{video: true, audio: false}});
        video.srcObject = stream;
        await new Promise((resolve) => video.onloadedmetadata = resolve);

        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        const ctx = canvas.getContext('2d');

        const frames = [];
        for (let i = 0; i < {num_frames}; i++) {{
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            frames.push(canvas.toDataURL('image/jpeg', 0.85));
            await new Promise((r) => setTimeout(r, {delay_ms}));
        }}

        stream.getTracks().forEach(track => track.stop());
        div.remove();
        return frames;
    }}
    captureFrames();
    """
    display(Javascript(js))
    data_urls = eval_js("captureFrames()")
    frames = []
    for url in data_urls:
        b64_str = url.split(",")[1]
        img_bytes = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
        bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if bgr is not None:
            frames.append(bgr)
    return frames


def segment_skin_in_roi(roi_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77], dtype=np.uint8),
                                   np.array([255, 173, 127], dtype=np.uint8))
    mask_hsv = cv2.inRange(hsv, np.array([0, 25, 50], dtype=np.uint8),
                               np.array([25, 180, 255], dtype=np.uint8))

    skin_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_DILATE, kernel, iterations=1)
    return skin_mask


def process_frames(frames, min_moved_pixels: int = 1500):
    if len(frames) < 2:
        print("[HATA] Hareket tespiti için en az 2 ardışık kare gerekli.")
        return

    prev_gray = cv2.GaussianBlur(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (21, 21), 0)
    results = []

    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)

        frame_delta = cv2.absdiff(prev_gray, gray_blur)
        _, thresh = cv2.threshold(frame_delta, 20, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        moved_pixels = int(cv2.countNonZero(thresh))
        output = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.45).astype(np.uint8)

        if moved_pixels >= min_moved_pixels:
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 400]

            if boxes:
                x1 = max(0, min(x for x, _, _, _ in boxes))
                y1 = max(0, min(y for _, y, _, _ in boxes))
                x2 = min(frame.shape[1], max(x + w for x, _, w, _ in boxes))
                y2 = min(frame.shape[0], max(y + h for _, y, _, h in boxes))

                roi = frame[y1:y2, x1:x2].copy()
                skin_mask = segment_skin_in_roi(roi)

                colored_roi = roi.copy()
                overlay = np.zeros_like(roi)
                overlay[:, :] = (255, 0, 255)  # Ten bölgesi renklendirme (mor/pembe)
                colored_roi[skin_mask > 0] = cv2.addWeighted(
                    roi[skin_mask > 0], 0.35, overlay[skin_mask > 0], 0.65, 0
                )

                output[y1:y2, x1:x2] = colored_roi
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

        results.append(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        prev_gray = gray_blur

    n = min(4, len(results))
    fig, axes = plt.subplots(1, n, figsize=(16, 4))
    if n == 1:
        axes = [axes]
    for i in range(n):
        axes[i].imshow(results[i])
        axes[i].set_title(f"Kare {i+1}")
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()


if request_camera_permission():
    print("Tarayıcı kamera izni istenecek; ön kameranın önünde elinizi/başınızı hafif hareket ettirin...")
    frames = capture_webcam_frames(num_frames=10, delay_ms=200)
    process_frames(frames, min_moved_pixels=1500)
