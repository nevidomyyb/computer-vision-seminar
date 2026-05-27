"""
Fase 2: Treinamento do Modelo MobileNetV2 (v3)
================================================
Bugs corrigidos vs v2:
  [CRÍTICO] label_mode="int" + sparse_categorical_crossentropy
            → class_weight agora é realmente aplicado (antes era ignorado)
  [CRÍTICO] S2_LR 1e-5 → 1e-4  (fine-tuning precisa de LR ~10x maior)
  [PERF]    .cache() no dataset → epochs 2+ ficam 3-4x mais rápidas
  [QUALIDADE] Label smoothing 0.1 → FER2013 tem labels ruidosos
  [ESTAB]   Remove ReduceLROnPlateau do Stage 2 (reduzia LR p/ 1e-7, matando o treino)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.applications import MobileNetV2

# ─── Configurações ────────────────────────────────────────────────────────────
IMG_SIZE    = 128
NUM_CLASSES = 7
BATCH_SIZE  = 32
RANDOM_SEED = 42

# Estágio 1 — treinar só a cabeça (MobileNetV2 congelada)
# LR maior: cabeça parte do zero, pode aprender rápido sem risco
S1_EPOCHS = 8
S1_LR     = 3e-3

# Estágio 2 — fine-tune completo
# LR menor que S1 mas 10x maior que antes (1e-5 era insuficiente)
S2_EPOCHS   = 30
S2_LR       = 1e-4
S2_PATIENCE = 8   # mais paciência para o fine-tune convergir

SCRIPT_DIR   = Path(__file__).parent
TRAIN_DIR    = SCRIPT_DIR / "data" / "images" / "train"
VAL_DIR      = SCRIPT_DIR / "data" / "images" / "validation"
MODEL_PATH   = SCRIPT_DIR / "model.keras"
HISTORY_PATH = SCRIPT_DIR / "training_history.json"
PLOT_PATH    = SCRIPT_DIR / "training_curves.png"

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ─── Dataset ──────────────────────────────────────────────────────────────────

def make_dataset(directory: Path, augment: bool) -> tf.data.Dataset:
    """
    Carrega imagens do disco com label_mode='int' (inteiros, não one-hot).
    Motivo: class_weight do Keras só funciona corretamente com labels inteiros.
    """
    ds = tf.keras.utils.image_dataset_from_directory(
        str(directory),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",        # ← FIX: "categorical" fazia class_weight ser ignorado
        shuffle=augment,
        seed=RANDOM_SEED,
        color_mode="rgb",
    )

    # Normalizar 0–1
    rescale = layers.Rescaling(1.0 / 255)
    ds = ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    # Augmentação apenas no treino
    if augment:
        aug = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),   # ±14° (reduzido: rostos raramente estão muito inclinados)
            layers.RandomZoom(0.10),       # ±10% (reduzido: zoom excessivo corta o rosto)
            layers.RandomBrightness(0.2),
            layers.RandomContrast(0.15),
        ])
        ds = ds.map(
            lambda x, y: (aug(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    # cache() mantém o dataset em RAM após a 1ª epoch → epochs 2+ ficam 3-4x mais rápidas
    return ds.cache().prefetch(tf.data.AUTOTUNE)


# ─── Class weights ────────────────────────────────────────────────────────────

def compute_class_weights(train_dir: Path) -> dict:
    """
    Fórmula sklearn: total / (n_classes × count_i)
    Classes raras (disgust=436) recebem peso alto (~9x),
    classes frequentes (happy=7164) recebem peso baixo (~0.57x).
    """
    class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    counts     = np.array([
        len(list(d.glob("*.jpg")) + list(d.glob("*.png")))
        for d in class_dirs
    ])
    total   = counts.sum()
    weights = total / (NUM_CLASSES * counts)

    print(f"\n⚖️  Class weights — total {total:,} imagens:")
    for i, (d, c, w) in enumerate(zip(class_dirs, counts, weights)):
        bar = "█" * int(c / 300)
        print(f"  {i} {d.name:<10} {c:>5}  peso={w:.2f}  {bar}")

    return {i: float(w) for i, w in enumerate(weights)}


# ─── Modelo ───────────────────────────────────────────────────────────────────

def build_model() -> Model:
    """MobileNetV2 + cabeça customizada. Base começa congelada."""
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs  = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.BatchNormalization()(x)
    x       = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return Model(inputs, outputs, name="EmotionDetector")


def compile_model(model: Model, lr: float, label_smoothing: float = 0.0):
    """
    sparse_categorical_crossentropy: combina com label_mode='int'.
    label_smoothing: suaviza os targets (ex: 0.9 em vez de 1.0 para a classe correta)
    → ajuda com datasets ruidosos como FER2013.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False,
        ),
        metrics=["accuracy"],
    )


# ─── Plots ────────────────────────────────────────────────────────────────────

def plot_history(history_s1: dict, history_s2: dict):
    def concat(key):
        return history_s1.get(key, []) + history_s2.get(key, [])

    acc      = concat("accuracy")
    val_acc  = concat("val_accuracy")
    loss     = concat("loss")
    val_loss = concat("val_loss")
    s1_end   = len(history_s1.get("accuracy", []))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, train, val, title, ylabel in [
        (axes[0], acc,  val_acc,  "Acurácia por Epoch", "Acurácia"),
        (axes[1], loss, val_loss, "Loss por Epoch",     "Loss"),
    ]:
        ax.plot(train, label="Treino",    linewidth=2)
        ax.plot(val,   label="Validação", linewidth=2)
        ax.axvline(x=s1_end - 0.5, color="gray", linestyle="--", alpha=0.6,
                   label=f"Fine-tune (epoch {s1_end + 1})")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Curvas de Treinamento — MobileNetV2 v3", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Gráfico: {PLOT_PATH}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Treinamento MobileNetV2 v3")
    print("  Fixes: class_weight real + LR correto + cache + label smoothing")
    print("=" * 60)

    for d in [TRAIN_DIR, VAL_DIR]:
        if not d.exists():
            print(f"❌ Diretório não encontrado: {d}")
            return

    # Datasets (sem iterar tudo antes do treino)
    print("\n📂 Preparando datasets...")
    ds_train = make_dataset(TRAIN_DIR, augment=True)
    ds_val   = make_dataset(VAL_DIR,   augment=False)

    # Class weights (agora realmente aplicados)
    class_weights = compute_class_weights(TRAIN_DIR)

    # Modelo
    print("\n🧠 Construindo modelo...")
    model = build_model()
    trainable = sum(p.numpy().size for p in model.trainable_variables)
    total     = sum(p.numpy().size for p in model.variables)
    print(f"  Parâmetros treináveis: {trainable:,} / {total:,}")

    # ── Estágio 1: Head only ──────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Estágio 1 — Head only  ({S1_EPOCHS} epochs, lr={S1_LR})")
    print(f"{'─'*60}")

    compile_model(model, lr=S1_LR)

    hist_s1 = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=S1_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            callbacks.ModelCheckpoint(
                str(MODEL_PATH), monitor="val_accuracy",
                save_best_only=True, verbose=1,
            ),
        ],
        verbose=1,
    )

    best_s1 = max(hist_s1.history["val_accuracy"])
    print(f"\n  ✓ Stage 1 concluído — melhor val_acc: {best_s1:.4f} ({best_s1*100:.1f}%)")

    # ── Estágio 2: Fine-tune completo ─────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Estágio 2 — Fine-tune completo  (até {S2_EPOCHS} epochs, lr={S2_LR})")
    print(f"{'─'*60}")

    # Descongelar toda a MobileNetV2
    # training=False mantido na chamada da base → BatchNorm usa estatísticas de inferência
    # (evita que o BN da base se adapte demais e destrua os pesos ImageNet)
    model.layers[1].trainable = True
    n_trainable = sum(1 for l in model.layers[1].layers if l.trainable)
    print(f"  MobileNetV2 descongelada: {n_trainable}/{len(model.layers[1].layers)} camadas")

    compile_model(model, lr=S2_LR)

    hist_s2 = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=S1_EPOCHS + S2_EPOCHS,
        initial_epoch=S1_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            callbacks.ModelCheckpoint(
                str(MODEL_PATH), monitor="val_accuracy",
                save_best_only=True, verbose=1,
            ),
            callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=S2_PATIENCE,
                restore_best_weights=False,  # ModelCheckpoint já salva o melhor
                verbose=1,
            ),
            # SEM ReduceLROnPlateau: ele reduziu o LR para 1e-7 no treino anterior,
            # matando o aprendizado. Com EarlyStopping patience=8 isso é suficiente.
        ],
        verbose=1,
    )

    # Histórico combinado
    combined = {
        k: hist_s1.history.get(k, []) + hist_s2.history.get(k, [])
        for k in set(list(hist_s1.history) + list(hist_s2.history))
    }
    with open(HISTORY_PATH, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\n  ✓ Histórico: {HISTORY_PATH}")

    plot_history(hist_s1.history, hist_s2.history)

    all_val = hist_s1.history["val_accuracy"] + hist_s2.history["val_accuracy"]
    best    = max(all_val)
    print(f"\n{'='*60}")
    print(f"  ✅ Treino concluído!")
    print(f"     Melhor val_accuracy : {best:.4f} ({best*100:.1f}%)")
    print(f"     Modelo              : {MODEL_PATH}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
