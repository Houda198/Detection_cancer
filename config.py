import os
# CONFIG.PY — Paramètres centralisés du pipeline
# ----- Chemins -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
TRAIN_DIR = os.path.join(DATA_PROCESSED_DIR, "train")
TEST_DIR = os.path.join(DATA_PROCESSED_DIR, "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# ----- Images -----
IMAGE_SIZE = 128          # Redimensionnement en 64x64 pixels
CHANNELS = 3             # Images RGB
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, CHANNELS)

# ----- Entraînement -----
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2   # 80% train / 20% test
RANDOM_SEED = 7

# ----- Classes -----
CLASS_NAMES = ["normal", "cancer"]
NUM_CLASSES = 1           # Sortie binaire (sigmoid)

# ----- Modèles -----
SIMPLE_CNN_PATH = os.path.join(MODELS_DIR, "simple_cnn.keras")
DROPOUT_CNN_PATH = os.path.join(MODELS_DIR, "dropout_cnn.keras")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")

# ----- Création auto des dossiers -----
for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, TRAIN_DIR, TEST_DIR,
          MODELS_DIR, OUTPUTS_DIR,
          os.path.join(TRAIN_DIR, "cancer"),
          os.path.join(TRAIN_DIR, "normal"),
          os.path.join(TEST_DIR, "cancer"),
          os.path.join(TEST_DIR, "normal")]:
    os.makedirs(d, exist_ok=True)

print("[CONFIG] Paramètres chargés avec succès.")
print(f"  IMAGE_SIZE  : {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"  BATCH_SIZE  : {BATCH_SIZE}")
print(f"  EPOCHS      : {EPOCHS}")
print(f"  LR          : {LEARNING_RATE}")