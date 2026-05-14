import argparse
import csv
import os
import random
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical


IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
KLASY = ["banana", "orange", "lemon"]
NAZWY_KLAS_PL = ["Banan", "Pomarancza", "Cytryna"]
NUM_CLASSES = len(KLASY)
SEED = 123

PATCH_SIZE = 16
PROJECTION_DIM = 64
TRANSFORMER_LAYERS = 4
NUM_HEADS = 4
MLP_DIM = 128
DROPOUT = 0.1

RESULTS_DIR = Path("results_lab7")


def ustaw_losowosc(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def przygotuj_katalog_wynikow():
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "plots").mkdir(exist_ok=True)
    (RESULTS_DIR / "models").mkdir(exist_ok=True)
    (RESULTS_DIR / "predictions").mkdir(exist_ok=True)


def zapisz_tabele_wynikow(results):
    path = RESULTS_DIR / "summary.csv"
    pola = ["model", "eksperyment", "accuracy", "loss", "czas_treningu_s", "parametry"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pola)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def wczytaj_dane(sciezka_danych, klasy=KLASY, img_size=IMG_SIZE):
    X = []
    y = []

    for idx, klasa in enumerate(klasy):
        sciezka_klasy = Path(sciezka_danych) / klasa
        if not sciezka_klasy.exists():
            raise FileNotFoundError(f"Brak katalogu klasy: {sciezka_klasy}")

        for plik in os.listdir(sciezka_klasy):
            sciezka = sciezka_klasy / plik
            img = cv2.imread(str(sciezka))
            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            img = img / 255.0

            X.append(img)
            y.append(idx)

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype="int32")
    y_cat = to_categorical(y, num_classes=len(klasy))
    return X, y_cat, y


def podziel_dane(X, y_cat, y_int, train_ratio=0.70, val_ratio=0.15):
    train_idx, val_idx, test_idx = [], [], []

    for klasa in np.unique(y_int):
        idx = np.where(y_int == klasa)[0].tolist()
        random.shuffle(idx)

        n = len(idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])

    random.shuffle(train_idx)
    random.shuffle(val_idx)
    random.shuffle(test_idx)

    return (
        X[train_idx], y_cat[train_idx],
        X[val_idx], y_cat[val_idx],
        X[test_idx], y_cat[test_idx],
    )


def ogranicz_zbior(X, y, procent=0.4):
    n = max(1, int(len(X) * procent))
    return X[:n], y[:n]


def przygotuj_augmentacje():
    return tf.keras.Sequential(
        [
            layers.RandomRotation(20 / 360),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomFlip("horizontal"),
            layers.RandomZoom(0.1),
            layers.RandomBrightness(0.2),
        ],
        name="augmentacja",
    )


def zbuduj_model_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), liczba_klas=NUM_CLASSES, augmentacja=False):
    wejscie = layers.Input(shape=input_shape)
    x = wejscie

    if augmentacja:
        x = przygotuj_augmentacje()(x)

    x = layers.Conv2D(32, (3, 3), activation="relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)

    x = layers.Conv2D(64, (3, 3), activation="relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)

    x = layers.Conv2D(128, (3, 3), activation="relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    wyjscie = layers.Dense(liczba_klas, activation="softmax")(x)

    return models.Model(wejscie, wyjscie, name="CNN_LAB5")


def create_patches(images, patch_size=PATCH_SIZE):
    batch_size = tf.shape(images)[0]
    patches = tf.image.extract_patches(
        images=images,
        sizes=[1, patch_size, patch_size, 1],
        strides=[1, patch_size, patch_size, 1],
        rates=[1, 1, 1, 1],
        padding="VALID",
    )
    patch_dims = patches.shape[-1]
    return tf.reshape(patches, [batch_size, -1, patch_dims])


class Patches(layers.Layer):
    def __init__(self, patch_size=PATCH_SIZE, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        return create_patches(images, self.patch_size)

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config


class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches,
            output_dim=projection_dim,
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)

    def get_config(self):
        config = super().get_config()
        config.update({"num_patches": self.num_patches, "projection_dim": self.projection_dim})
        return config


def mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = layers.Dense(units, activation=tf.nn.gelu)(x)
        x = layers.Dropout(dropout_rate)(x)
    return x


def transformer_block(x):
    x1 = layers.LayerNormalization(epsilon=1e-6)(x)
    attention_output = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=PROJECTION_DIM,
        dropout=DROPOUT,
    )(x1, x1)
    x2 = layers.Add()([attention_output, x])

    x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
    x3 = mlp(x3, hidden_units=[MLP_DIM, PROJECTION_DIM], dropout_rate=DROPOUT)
    return layers.Add()([x3, x2])


def zbuduj_model_vit(input_shape=(IMG_SIZE, IMG_SIZE, 3), liczba_klas=NUM_CLASSES, augmentacja=False):
    num_patches = (IMG_SIZE // PATCH_SIZE) ** 2

    wejscie = layers.Input(shape=input_shape)
    x = wejscie

    if augmentacja:
        x = przygotuj_augmentacje()(x)

    patches = Patches(PATCH_SIZE)(x)
    x = PatchEncoder(num_patches, PROJECTION_DIM)(patches)

    for _ in range(TRANSFORMER_LAYERS):
        x = transformer_block(x)

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(MLP_DIM, activation=tf.nn.gelu)(x)
    x = layers.Dropout(0.3)(x)
    wyjscie = layers.Dense(liczba_klas, activation="softmax")(x)

    return models.Model(wejscie, wyjscie, name="Vision_Transformer")


def zbuduj_pretrained_vit(liczba_klas=NUM_CLASSES):
    from vit_keras import vit

    base = vit.vit_b16(
        image_size=IMG_SIZE,
        pretrained=True,
        include_top=False,
        pretrained_top=False,
    )
    base.trainable = False

    wejscie = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = przygotuj_augmentacje()(wejscie)
    x = base(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    wyjscie = layers.Dense(liczba_klas, activation="softmax")(x)
    return models.Model(wejscie, wyjscie, name="ViT_pretrained_ImageNet")

def skompiluj_model(model, learning_rate=1e-4):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def trenuj_model(model, X_train, y_train, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE):
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    start = time.time()
    historia = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
    )
    end = time.time()
    return historia, end - start


def ocen_model(model, X_test, y_test):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    return float(loss), float(acc)

def rysuj_wykresy(historia, nazwa):
    plt.figure()
    plt.plot(historia.history["accuracy"], label="train accuracy")
    plt.plot(historia.history["val_accuracy"], label="val accuracy")
    plt.title(f"Dokladnosc - {nazwa}")
    plt.xlabel("Epoka")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS_DIR / "plots" / f"{nazwa}_accuracy.png", dpi=160, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(historia.history["loss"], label="train loss")
    plt.plot(historia.history["val_loss"], label="val loss")
    plt.title(f"Strata - {nazwa}")
    plt.xlabel("Epoka")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS_DIR / "plots" / f"{nazwa}_loss.png", dpi=160, bbox_inches="tight")
    plt.close()


def zapisz_predykcje(model, X_test, y_test, nazwa, max_images=9):
    n = min(max_images, len(X_test))
    pred = model.predict(X_test[:n], verbose=0)
    pred_idx = np.argmax(pred, axis=1)
    true_idx = np.argmax(y_test[:n], axis=1)

    plt.figure(figsize=(10, 10))
    for i in range(n):
        plt.subplot(3, 3, i + 1)
        plt.imshow(X_test[i])
        plt.title(f"T: {NAZWY_KLAS_PL[true_idx[i]]}\nP: {NAZWY_KLAS_PL[pred_idx[i]]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "predictions" / f"{nazwa}_predictions.png", dpi=160)
    plt.close()


def uruchom_model(model, X_train, y_train, X_val, y_val, X_test, y_test, model_name, exp_name, epochs, batch_size):
    print(f"\n=== {model_name} | {exp_name} ===")
    skompiluj_model(model)
    model.summary()

    historia, czas = trenuj_model(model, X_train, y_train, X_val, y_val, epochs, batch_size)
    loss, acc = ocen_model(model, X_test, y_test)

    safe_name = f"{model_name}_{exp_name}".replace(" ", "_")
    rysuj_wykresy(historia, safe_name)
    zapisz_predykcje(model, X_test, y_test, safe_name)
    model.save(RESULTS_DIR / "models" / f"{safe_name}.keras")

    return {
        "model": model_name,
        "eksperyment": exp_name,
        "accuracy": round(acc, 4),
        "loss": round(loss, 4),
        "czas_treningu_s": round(czas, 2),
        "parametry": model.count_params(),
    }


def eksperyment_A_maly_zbior(X_train, y_train, X_val, y_val, X_test, y_test, epochs, batch_size):
    X_small, y_small = ogranicz_zbior(X_train, y_train, procent=0.4)
    wyniki = []
    wyniki.append(uruchom_model(
        zbuduj_model_cnn(augmentacja=False), X_small, y_small, X_val, y_val, X_test, y_test,
        "CNN", "A_maly_zbior", epochs, batch_size
    ))
    wyniki.append(uruchom_model(
        zbuduj_model_vit(augmentacja=False), X_small, y_small, X_val, y_val, X_test, y_test,
        "ViT", "A_maly_zbior", epochs, batch_size
    ))
    return wyniki


def eksperyment_B_pelny_aug(X_train, y_train, X_val, y_val, X_test, y_test, epochs, batch_size):
    wyniki = []
    wyniki.append(uruchom_model(
        zbuduj_model_cnn(augmentacja=True), X_train, y_train, X_val, y_val, X_test, y_test,
        "CNN", "B_pelny_zbior_augmentacja", epochs, batch_size
    ))
    wyniki.append(uruchom_model(
        zbuduj_model_vit(augmentacja=True), X_train, y_train, X_val, y_val, X_test, y_test,
        "ViT", "B_pelny_zbior_augmentacja", epochs, batch_size
    ))
    return wyniki


def eksperyment_C_pretrained(X_train, y_train, X_val, y_val, X_test, y_test, epochs, batch_size):
    try:
        model = zbuduj_pretrained_vit()
    except Exception as exc:
        print("\nEksperyment C pominiety: nie udalo sie wczytac pretrenowanego ViT.")
        print("Zainstaluj: pip install vit-keras tensorflow-addons")
        print("Powod:", exc)
        return []

    return [uruchom_model(
        model, X_train, y_train, X_val, y_val, X_test, y_test,
        "ViT_pretrained", "C_fine_tuning", epochs, batch_size
    )]


def klasyfikuj_obraz(model, sciezka_obrazu):
    img = cv2.imread(sciezka_obrazu)
    if img is None:
        print(f"Nie znaleziono obrazu testowego: {sciezka_obrazu}")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)[0]
    idx = np.argmax(pred)

    print("Rozpoznano:", NAZWY_KLAS_PL[idx])
    print("Prawdopodobienstwa:")
    for i, nazwa in enumerate(NAZWY_KLAS_PL):
        print(f"{nazwa}: {pred[i]:.2f}")


def main():
    parser = argparse.ArgumentParser(description="LAB7: CNN vs Vision Transformer")
    parser.add_argument("--data", type=str, default="dataset", help="Sciezka do katalogu dataset")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Liczba epok")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--skip-pretrained", action="store_true", help="Pomin eksperyment C")
    parser.add_argument("--test-image", type=str, default="test.jpg", help="Obraz do pojedynczej klasyfikacji")
    args = parser.parse_args()

    ustaw_losowosc()
    przygotuj_katalog_wynikow()

    X, y_cat, y_int = wczytaj_dane(args.data)
    X_train, y_train, X_val, y_val, X_test, y_test = podziel_dane(X, y_cat, y_int)

    print("Liczba obrazow:", len(X))
    print("Train/val/test:", len(X_train), len(X_val), len(X_test))
    print("Klasy:", KLASY)

    wszystkie_wyniki = []
    wszystkie_wyniki.extend(eksperyment_A_maly_zbior(
        X_train, y_train, X_val, y_val, X_test, y_test, args.epochs, args.batch_size
    ))
    wszystkie_wyniki.extend(eksperyment_B_pelny_aug(
        X_train, y_train, X_val, y_val, X_test, y_test, args.epochs, args.batch_size
    ))

    if not args.skip_pretrained:
        wszystkie_wyniki.extend(eksperyment_C_pretrained(
            X_train, y_train, X_val, y_val, X_test, y_test, args.epochs, args.batch_size
        ))

    zapisz_tabele_wynikow(wszystkie_wyniki)

    print("\n=== PODSUMOWANIE ===")
    for row in wszystkie_wyniki:
        print(row)

    print(f"\nWyniki zapisano w: {RESULTS_DIR.resolve()}")

    model_path = RESULTS_DIR / "models" / "CNN_B_pelny_zbior_augmentacja.keras"
    if Path(args.test_image).exists() and model_path.exists():
        print("\n=== Klasyfikacja pojedynczego obrazu ===")
        model = tf.keras.models.load_model(model_path)
        klasyfikuj_obraz(model, args.test_image)


if __name__ == "__main__":
    main()
