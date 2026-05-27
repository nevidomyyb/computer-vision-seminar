"""
Fase 1: Download e Preparação do Dataset FER2013
================================================
- Faz download via Kaggle API
- Usa 70% do dataset (estratificado por classe)
- Split: 70% treino / 15% validação / 15% teste
- Redimensiona para 128x128
- Normaliza pixels (0–1)
- Salva em .npy compactado
- Gera label_mapping.json
"""

import os
import sys
import json
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ─── Configurações ────────────────────────────────────────────────────────────
DATASET_FRACTION = 0.70     # Usar apenas 70% do dataset
IMG_SIZE         = 128       # Resolução final das imagens
TRAIN_RATIO      = 0.70      # 70% treino
VAL_RATIO        = 0.15      # 15% validação
TEST_RATIO       = 0.15      # 15% teste
RANDOM_SEED      = 42

EMOTION_LABELS = {
    0: "Raiva",
    1: "Nojo",
    2: "Medo",
    3: "Felicidade",
    4: "Tristeza",
    5: "Surpresa",
    6: "Neutral",
}

# Diretórios
SCRIPT_DIR   = Path(__file__).parent
DATA_DIR     = SCRIPT_DIR / "data"
DATASET_DIR  = DATA_DIR / "fer2013_images"
OUTPUT_DIR   = SCRIPT_DIR
KAGGLE_SLUG  = "jonathanoheix/face-expression-recognition-dataset"

# ─── Helpers ──────────────────────────────────────────────────────────────────

def download_dataset():
    """Faz download do FER2013 via Kaggle API."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = DATA_DIR / "fer2013.zip"
    if zip_path.exists():
        print("✓ Arquivo zip já existe, pulando download.")
        return

    print("⬇  Baixando FER2013 do Kaggle…")
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("❌ Kaggle não instalado. Execute: pip install kaggle")
        sys.exit(1)

    os.system(f"kaggle datasets download -d {KAGGLE_SLUG} -p {DATA_DIR} --unzip")
    print("✓ Download concluído.")


def find_dataset_root() -> Path:
    """Encontra o diretório raiz com as pastas 'train' e 'validation'."""
    for candidate in [DATA_DIR, DATA_DIR / "images"]:
        if (candidate / "train").exists():
            return candidate
    raise FileNotFoundError(
        f"Estrutura esperada (train/validation) não encontrada em {DATA_DIR}. "
        "Verifique se o download foi realizado corretamente."
    )


def load_images_from_folder(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Carrega imagens de um diretório organizado por classe."""
    images, labels = [], []

    class_dirs = sorted([d for d in folder.iterdir() if d.is_dir()])
    print(f"\n  Classes encontradas em '{folder.name}': {[d.name for d in class_dirs]}")

    for label_idx, class_dir in enumerate(class_dirs):
        img_paths = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        for img_path in tqdm(img_paths, desc=f"  {class_dir.name}", leave=False):
            try:
                img = Image.open(img_path).convert("RGB").resize(
                    (IMG_SIZE, IMG_SIZE), Image.LANCZOS
                )
                images.append(np.array(img, dtype=np.float32) / 255.0)
                labels.append(label_idx)
            except Exception as e:
                print(f"  ⚠ Ignorando {img_path.name}: {e}")

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


def stratified_sample(X, y, fraction: float):
    """Amostragem estratificada mantendo proporção das classes."""
    if fraction >= 1.0:
        return X, y
    _, X_drop, _, y_drop = train_test_split(
        X, y, test_size=fraction, stratify=y, random_state=RANDOM_SEED
    )
    return X_drop, y_drop


def build_label_mapping(folder: Path) -> dict:
    """Constrói mapeamento índice → nome da emoção a partir do diretório."""
    class_dirs = sorted([d for d in folder.iterdir() if d.is_dir()])
    mapping = {str(i): d.name for i, d in enumerate(class_dirs)}
    # Adiciona tradução PT-BR se disponível
    for k, v in mapping.items():
        pt = EMOTION_LABELS.get(int(k))
        if pt:
            mapping[k] = {"en": v, "pt": pt}
    return mapping


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Preparação do Dataset FER2013")
    print("=" * 60)

    # 1. Download
    download_dataset()

    # 2. Localizar dataset
    dataset_root = find_dataset_root()
    train_dir    = dataset_root / "train"
    val_dir      = dataset_root / "validation"

    # 3. Carregar imagens
    print("\n📂 Carregando imagens de treino…")
    X_train_raw, y_train_raw = load_images_from_folder(train_dir)

    print("\n📂 Carregando imagens de validação/teste…")
    X_valtest_raw, y_valtest_raw = load_images_from_folder(val_dir)

    print(f"\n  Treino  → {len(X_train_raw):,} imagens")
    print(f"  Val+Teste → {len(X_valtest_raw):,} imagens")

    # 4. Reduzir para 70% do dataset (estratificado)
    print(f"\n✂  Reduzindo para {int(DATASET_FRACTION*100)}% do dataset…")
    X_train, y_train = stratified_sample(X_train_raw, y_train_raw, DATASET_FRACTION)
    X_valtest, y_valtest = stratified_sample(X_valtest_raw, y_valtest_raw, DATASET_FRACTION)

    # 5. Dividir val+test em 50/50
    X_val, X_test, y_val, y_test = train_test_split(
        X_valtest, y_valtest,
        test_size=0.5, stratify=y_valtest, random_state=RANDOM_SEED
    )

    print(f"\n📊 Splits finais:")
    print(f"  Treino     : {len(X_train):,} imagens")
    print(f"  Validação  : {len(X_val):,}  imagens")
    print(f"  Teste      : {len(X_test):,}  imagens")
    print(f"  Shape      : {X_train.shape[1:]}")

    # 6. Salvar em .npy compactado
    print("\n💾 Salvando arrays .npy…")
    for name, X, y in [
        ("train",      X_train, y_train),
        ("validation", X_val,   y_val),
        ("test",       X_test,  y_test),
    ]:
        np.save(OUTPUT_DIR / f"X_{name}.npy", X)
        np.save(OUTPUT_DIR / f"y_{name}.npy", y)
        print(f"  ✓ X_{name}.npy  y_{name}.npy")

    # 7. Salvar label_mapping.json
    label_mapping = build_label_mapping(train_dir)
    mapping_path  = OUTPUT_DIR / "label_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(label_mapping, f, ensure_ascii=False, indent=2)
    print(f"  ✓ label_mapping.json")

    # 8. Distribuição de classes
    print("\n📈 Distribuição de classes (treino):")
    unique, counts = np.unique(y_train, return_counts=True)
    for u, c in zip(unique, counts):
        info = label_mapping.get(str(u), {})
        name = info.get("pt", str(u)) if isinstance(info, dict) else str(info)
        bar  = "█" * (c // 100)
        print(f"  {u} {name:<12} {c:>5}  {bar}")

    print("\n✅ Dataset preparado com sucesso!")
    print(f"   Arquivos salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
