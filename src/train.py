import os
import sys
import numpy as np
import random       
import tensorflow as tf 
from model import get_simple_cnn, get_dropout_cnn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
random.seed(7)
np.random.seed(7)
tf.random.set_seed(7)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def create_generators():
    """Crée les générateurs de données avec augmentation pour le train."""

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0
    )

    train_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        classes=config.CLASS_NAMES,
        shuffle=True,
        seed=config.RANDOM_SEED
    )

    test_gen = test_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        classes=config.CLASS_NAMES,
        shuffle=False
    )

    return train_gen, test_gen


def get_callbacks(model_path):
    """Retourne les callbacks d'entraînement."""
    return [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]


def plot_training_curves(histories, model_names):
    """Trace les courbes de loss et accuracy pour chaque modèle."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#3498db', '#e74c3c']

    for i, (history, name) in enumerate(zip(histories, model_names)):
        # Accuracy
        axes[0].plot(history.history['accuracy'], color=colors[i],
                     linestyle='-', label=f'{name} (train)', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], color=colors[i],
                     linestyle='--', label=f'{name} (val)', linewidth=2)

        # Loss
        axes[1].plot(history.history['loss'], color=colors[i],
                     linestyle='-', label=f'{name} (train)', linewidth=2)
        axes[1].plot(history.history['val_loss'], color=colors[i],
                     linestyle='--', label=f'{name} (val)', linewidth=2)

    axes[0].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(config.OUTPUTS_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[TRAIN] Courbes sauvegardées → {path}")


def train_model(model, model_name, model_path, train_gen, test_gen, class_weights, learning_rate):
    """Entraîne un modèle et retourne l'historique."""
    print(f"\n{'='*60}")
    print(f"[TRAIN] Entraînement du {model_name}...")
    print(f"{'='*60}")

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        train_gen,
        epochs=config.EPOCHS,
        validation_data=test_gen,
        callbacks=get_callbacks(model_path),
        class_weight=class_weights,
        verbose=1
    )

    return history


def main():
    print("[TRAIN] Chargement des données d'entraînement...")
    train_gen, test_gen = create_generators()
    weights = {0: 1.0, 1: 3.0}
    print(f"[TRAIN] Utilisation des poids de classe : {weights}")

    # Modèle 1 : Simple CNN
    simple_cnn = get_simple_cnn()
    h1 = train_model(simple_cnn, "Simple CNN", config.SIMPLE_CNN_PATH,
                     train_gen, test_gen, weights, learning_rate=0.001)

    # Modèle 2 : Dropout CNN
    dropout_cnn = get_dropout_cnn()
    h2 = train_model(dropout_cnn, "Dropout CNN", config.DROPOUT_CNN_PATH,
                     train_gen, test_gen, weights, learning_rate=0.001)


    # Comparaison et sélection du meilleur
    val_acc_simple = max(h1.history['val_accuracy'])
    val_acc_dropout = max(h2.history['val_accuracy'])

    # ON DEFINIT LA VARIABLE ICI :
    best_acc = max(val_acc_simple, val_acc_dropout)

    print(f"\n[TRAIN] Résultats :")
    print(f"  Simple CNN   — Best val_accuracy : {val_acc_simple:.4f}")
    print(f"  Dropout CNN  — Best val_accuracy : {val_acc_dropout:.4f}")

    # Sauvegarder le meilleur
    if  best_acc == val_acc_dropout:
        dropout_cnn.save(config.BEST_MODEL_PATH)
        print(f"[TRAIN] Meilleur modèle : Dropout CNN → {config.BEST_MODEL_PATH}")
    else:
        simple_cnn.save(config.BEST_MODEL_PATH)
        print(f"[TRAIN] Meilleur modèle : Simple CNN → {config.BEST_MODEL_PATH}")

    # Courbes
    plot_training_curves([h1, h2], ["Simple CNN", "Dropout CNN"])

    print("\n[TRAIN] Entraînement terminé !")


if __name__ == "__main__":
    main()