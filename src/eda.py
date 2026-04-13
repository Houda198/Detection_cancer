import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif
import matplotlib.pyplot as plt
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def count_images(base_dir):
    """Compte les images par classe dans un dossier."""
    counts = {}
    for cls in config.CLASS_NAMES:
        cls_dir = os.path.join(base_dir, cls)
        if os.path.exists(cls_dir):
            n = len([f for f in os.listdir(cls_dir)
                     if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
        else:
            n = 0
        counts[cls] = n
    return counts


def plot_class_distribution(train_counts, test_counts):
    """Histogramme de la distribution des classes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Train
    classes = list(train_counts.keys())
    values = list(train_counts.values())
    colors = ['#e74c3c', '#2ecc71']
    axes[0].bar(classes, values, color=colors, edgecolor='white', linewidth=1.5)
    axes[0].set_title('Distribution — Train', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Nombre d\'images')
    for i, v in enumerate(values):
        axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

    # Test
    values_test = list(test_counts.values())
    axes[1].bar(classes, values_test, color=colors, edgecolor='white', linewidth=1.5)
    axes[1].set_title('Distribution — Test', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Nombre d\'images')
    for i, v in enumerate(values_test):
        axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    path = os.path.join(config.OUTPUTS_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {path}")


def plot_sample_images():
    """Grille de 2x5 échantillons par classe."""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))

    for row, cls in enumerate(config.CLASS_NAMES):
        cls_dir = os.path.join(config.TRAIN_DIR, cls)
        if not os.path.exists(cls_dir):
            continue
        files = sorted(os.listdir(cls_dir))[:5]
        for col, fname in enumerate(files):
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[row][col].imshow(img_rgb)
            axes[row][col].axis('off')
            if col == 0:
                axes[row][col].set_ylabel(cls.upper(), fontsize=12, fontweight='bold')

    plt.suptitle('Échantillons d\'images (Train)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(config.OUTPUTS_DIR, "sample_images.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {path}")


def plot_pixel_histogram():
    """Histogramme de la distribution des pixels par canal RGB."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, cls in enumerate(config.CLASS_NAMES):
        cls_dir = os.path.join(config.TRAIN_DIR, cls)
        if not os.path.exists(cls_dir):
            continue

        all_pixels = {"R": [], "G": [], "B": []}
        files = sorted(os.listdir(cls_dir))[:100]  # Échantillon de 100 images

        for fname in files:
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            all_pixels["R"].extend(img_rgb[:, :, 0].flatten().tolist())
            all_pixels["G"].extend(img_rgb[:, :, 1].flatten().tolist())
            all_pixels["B"].extend(img_rgb[:, :, 2].flatten().tolist())

        for channel, color in zip(["R", "G", "B"], ["red", "green", "blue"]):
            axes[idx].hist(all_pixels[channel], bins=50, alpha=0.5,
                          color=color, label=channel, density=True)

        axes[idx].set_title(f'Distribution pixels — {cls.upper()}',
                           fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Valeur pixel')
        axes[idx].set_ylabel('Densité')
        axes[idx].legend()

    plt.tight_layout()
    path = os.path.join(config.OUTPUTS_DIR, "pixel_histogram.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {path}")


def main():
    print("[EDA] Analyse exploratoire des données...")

    train_counts = count_images(config.TRAIN_DIR)
    test_counts = count_images(config.TEST_DIR)

    print("[EDA] Distribution des classes :")
    for cls in config.CLASS_NAMES:
        print(f"  {cls} : {train_counts[cls]} (train) / {test_counts[cls]} (test)")

    print("[EDA] Graphiques sauvegardés dans outputs/")
    plot_class_distribution(train_counts, test_counts)
    plot_sample_images()
    plot_pixel_histogram()

    print("[EDA] Analyse terminée !")


if __name__ == "__main__":
    main()