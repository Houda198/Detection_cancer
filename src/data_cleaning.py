import os
import sys
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import shutil

# Ajouter le dossier parent au path pour importer config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

def load_images_from_folder(folder_path, label_name):
    """Charge toutes les images d'un dossier."""
    images = []
    filenames = []
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    if not os.path.exists(folder_path):
        print(f"[ERREUR] Dossier introuvable : {folder_path}")
        return [], []

    for fname in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in valid_ext:
            continue
        fpath = os.path.join(folder_path, fname)
        img = cv2.imread(fpath)
        if img is None:
            print(f"  [WARN] Impossible de lire : {fpath}")
            continue
        images.append(fpath)
        filenames.append(fname)

    print(f"[DATA] Classe '{label_name}' : {len(images)} images trouvées")
    return images, filenames


def preprocess_and_save(src_path, dst_path):
    """Lit une image, la redimensionne en 64x64, la normalise et la sauvegarde."""
    img = cv2.imread(src_path)
    if img is None:
        return False
    # Redimensionnement
    img_resized = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE),
                              interpolation=cv2.INTER_AREA)
    # Normalisation [0, 255] → [0, 1] puis re-scale pour sauvegarde PNG
    # On garde le format uint8 pour la sauvegarde, la normalisation
    # sera faite au chargement dans le modèle
    cv2.imwrite(dst_path, img_resized)
    return True


def main():
    print("[DATA] Lecture des images brutes...")

    all_paths = []
    all_labels = []

    for class_name in config.CLASS_NAMES:
        folder = os.path.join(config.DATA_RAW_DIR, class_name)
        paths, _ = load_images_from_folder(folder, class_name)
        all_paths.extend(paths)
        all_labels.extend([class_name] * len(paths))

    total = len(all_paths)
    if total == 0:
        print("[ERREUR] Aucune image trouvée dans data/raw/. ")
        print("         Placez vos images dans data/raw/cancer/ et data/raw/normal/")
        sys.exit(1)

    print(f"[DATA] Total : {total} images chargées")
    print(f"[DATA] Redimensionnement en {config.IMAGE_SIZE}x{config.IMAGE_SIZE}...")
    print(f"[DATA] Normalisation [0, 1]...")

    # Split train/test
    print(f"[DATA] Split 80/20 (seed={config.RANDOM_SEED})...")
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        all_paths, all_labels,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=all_labels
    )

    print(f"[DATA]   Train : {len(train_paths)} images")
    print(f"[DATA]   Test  : {len(test_paths)} images")

    # Nettoyage des dossiers de destination
    for split_dir in [config.TRAIN_DIR, config.TEST_DIR]:
        for cls in config.CLASS_NAMES:
            d = os.path.join(split_dir, cls)
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)

    # Copie et prétraitement
    print("[DATA] Copie vers data/processed/train et data/processed/test...")

    success = 0
    for paths, labels, split_name in [
        (train_paths, train_labels, "train"),
        (test_paths, test_labels, "test")
    ]:
        split_dir = config.TRAIN_DIR if split_name == "train" else config.TEST_DIR
        for i, (src, label) in enumerate(zip(paths, labels)):
            fname = f"{label}_{i:05d}{os.path.splitext(src)[1]}"
            dst = os.path.join(split_dir, label, fname)
            if preprocess_and_save(src, dst):
                success += 1

    print(f"[DATA] Prétraitement terminé avec succès !")
    print(f"[DATA] {success}/{total} images traitées et sauvegardées.")


if __name__ == "__main__":
    main()