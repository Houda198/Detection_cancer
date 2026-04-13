import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import cv2


def main():
    # Charger le modèle
    print(f"[EVAL] Chargement du modèle : {config.BEST_MODEL_PATH}")
    if not os.path.exists(config.BEST_MODEL_PATH):
        print("[ERREUR] Modèle introuvable. Exécutez d'abord train.py")
        sys.exit(1)

    model = load_model(config.BEST_MODEL_PATH)

    # Générateur de test
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = test_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        classes=config.CLASS_NAMES,
        shuffle=False
    )

    # Évaluation globale
    print("[EVAL] Évaluation sur le jeu de test...")
    loss, accuracy = model.evaluate(test_gen, verbose=0)
    print(f"[EVAL] Loss : {loss:.4f} — Accuracy : {accuracy:.4f}")

    # Prédictions
    y_pred_prob = model.predict(test_gen, verbose=0).flatten()
    y_pred = (y_pred_prob > 0.27).astype(int)
    y_true = test_gen.classes

    # Rapport de classification
    print("\n[EVAL] Rapport de classification :")
    print(classification_report(y_true, y_pred,
                                target_names=config.CLASS_NAMES))

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.CLASS_NAMES,
                yticklabels=config.CLASS_NAMES, ax=ax,
                annot_kws={'size': 16})
    ax.set_xlabel('Prédit', fontsize=12)
    ax.set_ylabel('Réel', fontsize=12)
    ax.set_title('Matrice de Confusion', fontsize=14, fontweight='bold')
    path_cm = os.path.join(config.OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(path_cm, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {path_cm}")

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    print(f"[EVAL] AUC-ROC : {roc_auc:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#3498db', linewidth=2.5,
            label=f'ROC (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.fill_between(fpr, tpr, alpha=0.1, color='#3498db')
    ax.set_xlabel('Taux de Faux Positifs', fontsize=12)
    ax.set_ylabel('Taux de Vrais Positifs', fontsize=12)
    ax.set_title('Courbe ROC', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    path_roc = os.path.join(config.OUTPUTS_DIR, "roc_curve.png")
    plt.savefig(path_roc, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {path_roc}")

    # Échantillons de prédictions
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    filenames = test_gen.filenames

    # 5 correctes + 5 incorrectes
    correct_idx = np.where(y_pred == y_true)[0][:5]
    wrong_idx = np.where(y_pred != y_true)[0][:5]

    for col, idx in enumerate(correct_idx):
        img_path = os.path.join(config.TEST_DIR, filenames[idx])
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[0][col].imshow(img)
        pred_label = config.CLASS_NAMES[y_pred[idx]]
        conf = y_pred_prob[idx] if y_pred[idx] == 1 else 1 - y_pred_prob[idx]
        axes[0][col].set_title(f'✓ {pred_label}\n{conf:.1%}',
                               color='green', fontsize=10)
        axes[0][col].axis('off')

    for col, idx in enumerate(wrong_idx):
        if col >= 5:
            break
        img_path = os.path.join(config.TEST_DIR, filenames[idx])
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[1][col].imshow(img)
        pred_label = config.CLASS_NAMES[y_pred[idx]]
        true_label = config.CLASS_NAMES[y_true[idx]]
        axes[1][col].set_title(f'✗ {pred_label} (vrai: {true_label})',
                               color='red', fontsize=9)
        axes[1][col].axis('off')

    # Cacher les axes vides
    for row in range(2):
        for col in range(5):
            if not axes[row][col].has_data():
                axes[row][col].axis('off')

    axes[0][0].set_ylabel('Correctes', fontsize=11, fontweight='bold')
    axes[1][0].set_ylabel('Incorrectes', fontsize=11, fontweight='bold')
    plt.suptitle('Échantillons de Prédictions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path_pred = os.path.join(config.OUTPUTS_DIR, "prediction_samples.png")
    plt.savefig(path_pred, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {path_pred}")

    print("\n[EVAL] Évaluation terminée !")


if __name__ == "__main__":
    main()