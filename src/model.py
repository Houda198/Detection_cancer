import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, Input
)


def get_simple_cnn():
    """
    CNN simple à 3 couches convolutives.
    Architecture :
      Conv2D(32) → ReLU → MaxPool
      Conv2D(64) → ReLU → MaxPool
      Conv2D(128) → ReLU → MaxPool
      Flatten → Dense(128, ReLU) → Dense(1, Sigmoid)
    """
    model = Sequential([
        Input(shape=config.INPUT_SHAPE),

        # Bloc 1
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),

        # Bloc 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),

        # Bloc 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),

        # Classification
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    return model


def get_dropout_cnn():
    """
    CNN avec Dropout + BatchNormalization pour réduire l'overfitting.
    Architecture :
      Conv2D(32) → BN → ReLU → MaxPool → Dropout(0.25)
      Conv2D(64) → BN → ReLU → MaxPool → Dropout(0.25)
      Conv2D(128) → BN → ReLU → MaxPool → Dropout(0.25)
      Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)
    """
    model = Sequential([
        Input(shape=config.INPUT_SHAPE),

        # Bloc 1
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Bloc 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Bloc 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Classification
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])

    return model

if __name__ == "__main__":
    print("[MODEL] Architecture Simple CNN :")
    m1 = get_simple_cnn()
    m1.summary()

    print("\n" + "="*60 + "\n")

    print("[MODEL] Architecture Dropout CNN :")
    m2 = get_dropout_cnn()
    m2.summary()
