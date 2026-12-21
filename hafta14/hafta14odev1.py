import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

CLASSES = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
OUTPUT_DIR = "/content/dataset"

# 1. Grafik: Sınıflara göre Eğitim (%70) / Test (%30) dağılımı
train_counts = [len(os.listdir(os.path.join(OUTPUT_DIR, "train", c))) for c in CLASSES]
test_counts = [len(os.listdir(os.path.join(OUTPUT_DIR, "test", c))) for c in CLASSES]

x = np.arange(len(CLASSES))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 4.5))
bars1 = ax.bar(x - width/2, train_counts, width, label="Eğitim (%70)", color="#4C72B0")
bars2 = ax.bar(x + width/2, test_counts, width, label="Test (%30)", color="#DD8452")

ax.set_ylabel("Görsel Sayısı")
ax.set_title("Caltech-101 Seçili Sınıflar - Eğitim ve Test Dağılımı")
ax.set_xticks(x)
ax.set_xticklabels(CLASSES)
ax.set_ylim(0, max(train_counts) + 15)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)

for bar in bars1 + bars2:
    h = bar.get_height()
    ax.annotate(f"{h}", (bar.get_x() + bar.get_width()/2, h),
                ha="center", va="bottom", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.show()

# 2. Grafik: Her sınıftan 3 Eğitim + 2 Test örnek görsel
fig, axes = plt.subplots(len(CLASSES), 5, figsize=(12, 10))
fig.suptitle("Her Sınıftan Örnek Görseller (İlk 3: Eğitim | Son 2: Test)", fontsize=14, y=1.01)

for row, cls in enumerate(CLASSES):
    tr_dir = os.path.join(OUTPUT_DIR, "train", cls)
    te_dir = os.path.join(OUTPUT_DIR, "test", cls)

    tr_imgs = sorted(os.listdir(tr_dir))[:3]
    te_imgs = sorted(os.listdir(te_dir))[:2]

    samples = []
    for f in tr_imgs:
        samples.append((os.path.join(tr_dir, f), "Train"))
    for f in te_imgs:
        samples.append((os.path.join(te_dir, f), "Test"))

    for col, (img_path, split) in enumerate(samples):
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[row, col].imshow(img)
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(
                split, fontsize=11, fontweight="bold",
                color="#4C72B0" if split == "Train" else "#DD8452"
            )
        if col == 0:
            axes[row, col].text(
                -0.15, 0.5, cls, va="center", ha="right",
                transform=axes[row, col].transAxes,
                fontsize=11, fontweight="bold"
            )

plt.tight_layout()
plt.show()
