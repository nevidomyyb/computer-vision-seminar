"""
Fase 3: Avaliação do Modelo Treinado
======================================
Métricas:
- Acurácia geral
- Precision, Recall, F1 por emoção
- Matriz de confusão
- Curvas de treino/validação

Outputs:
- evaluation_report.txt
- evaluation_metrics.json
- confusion_matrix.png
- training_curves.png (re-gerado se histórico disponível)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# ─── Configurações ────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent
MODEL_PATH   = SCRIPT_DIR / "model.keras"
MAPPING_PATH = SCRIPT_DIR / "label_mapping.json"
HISTORY_PATH = SCRIPT_DIR / "training_history.json"

REPORT_PATH  = SCRIPT_DIR / "evaluation_report.txt"
METRICS_PATH = SCRIPT_DIR / "evaluation_metrics.json"
CM_PLOT_PATH = SCRIPT_DIR / "confusion_matrix.png"
CURVES_PATH  = SCRIPT_DIR / "training_curves.png"

NUM_CLASSES  = 7


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_label_names() -> list[str]:
    """Retorna lista de nomes de emoções em ordem de índice."""
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            mapping = json.load(f)
        names = []
        for i in range(NUM_CLASSES):
            entry = mapping.get(str(i), str(i))
            if isinstance(entry, dict):
                names.append(entry.get("pt", entry.get("en", str(i))))
            else:
                names.append(str(entry))
        return names
    return [str(i) for i in range(NUM_CLASSES)]


def load_test_data():
    """Carrega dados de teste."""
    X_test = np.load(SCRIPT_DIR / "X_test.npy")
    y_test = np.load(SCRIPT_DIR / "y_test.npy")
    return X_test, y_test


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str]):
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predito", fontsize=12)
    ax.set_ylabel("Real",    fontsize=12)
    ax.set_title("Matriz de Confusão — Conjunto de Teste", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Matriz de confusão salva em: {CM_PLOT_PATH}")


def plot_training_curves(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["accuracy"],     label="Treino",    linewidth=2)
    axes[0].plot(history["val_accuracy"], label="Validação", linewidth=2)
    axes[0].set_title("Acurácia por Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Acurácia")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["loss"],     label="Treino",    linewidth=2)
    axes[1].plot(history["val_loss"], label="Validação", linewidth=2)
    axes[1].set_title("Loss por Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Curvas de Treinamento — MobileNetV2", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CURVES_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Curvas de treino salvas em: {CURVES_PATH}")


def plot_per_class_f1(report_dict: dict, class_names: list[str]):
    f1_scores = [report_dict.get(name, {}).get("f1-score", 0) for name in class_names]
    colors = plt.cm.RdYlGn(np.array(f1_scores))

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(class_names, f1_scores, color=colors, edgecolor="black", linewidth=0.7)

    for bar, score in zip(bars, f1_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.2f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Emoção",    fontsize=12)
    ax.set_ylabel("F1-Score",  fontsize=12)
    ax.set_title("F1-Score por Classe", fontsize=14, fontweight="bold")
    ax.axhline(y=np.mean(f1_scores), color="navy", linestyle="--", label=f"Média: {np.mean(f1_scores):.2f}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_path = SCRIPT_DIR / "f1_per_class.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ F1 por classe salvo em: {out_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Avaliação do Modelo — FER2013")
    print("=" * 60)

    # Verificar arquivos necessários
    for path in [MODEL_PATH, SCRIPT_DIR / "X_test.npy", SCRIPT_DIR / "y_test.npy"]:
        if not path.exists():
            print(f"❌ Arquivo não encontrado: {path}")
            return

    class_names = load_label_names()
    print(f"\n  Classes: {class_names}")

    # Carregar modelo
    print("\n📦 Carregando modelo…")
    model = load_model(MODEL_PATH)
    print(f"  ✓ Modelo carregado: {MODEL_PATH}")

    # Carregar dados de teste
    print("\n📂 Carregando dados de teste…")
    X_test, y_test = load_test_data()
    print(f"  ✓ {len(X_test):,} amostras de teste")

    # Predições
    print("\n🔮 Gerando predições…")
    y_pred_prob = model.predict(X_test, batch_size=64, verbose=1)
    y_pred      = np.argmax(y_pred_prob, axis=1)
    y_true      = y_test

    # Acurácia geral
    acc = accuracy_score(y_true, y_pred)
    print(f"\n  Acurácia no teste: {acc:.4f} ({acc*100:.1f}%)")

    # Relatório completo
    report_str  = classification_report(y_true, y_pred, target_names=class_names)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    print(f"\n{'─'*50}")
    print("  Relatório de Classificação:")
    print(f"{'─'*50}")
    print(report_str)

    # Salvar relatório em texto
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("Avaliação do Modelo — FER2013\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Acurácia geral: {acc:.4f} ({acc*100:.1f}%)\n\n")
        f.write("Relatório de Classificação:\n")
        f.write(report_str)
    print(f"  ✓ Relatório salvo em: {REPORT_PATH}")

    # Salvar métricas em JSON
    metrics = {
        "accuracy": float(acc),
        "per_class": {
            name: {
                "precision": report_dict[name]["precision"],
                "recall":    report_dict[name]["recall"],
                "f1-score":  report_dict[name]["f1-score"],
                "support":   report_dict[name]["support"],
            }
            for name in class_names
        },
        "macro_avg":    report_dict.get("macro avg", {}),
        "weighted_avg": report_dict.get("weighted avg", {}),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Métricas salvas em: {METRICS_PATH}")

    # Matriz de confusão
    print("\n📊 Gerando visualizações…")
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names)
    plot_per_class_f1(report_dict, class_names)

    # Curvas de treino (se histórico disponível)
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            history = json.load(f)
        plot_training_curves(history)
    else:
        print("  ⚠ Histórico de treino não encontrado — pulando curvas.")

    # Resumo final
    print(f"\n{'='*60}")
    print(f"  ✅ Avaliação concluída!")
    print(f"     Acurácia  : {acc*100:.1f}%")
    print(f"     Macro F1  : {report_dict['macro avg']['f1-score']:.3f}")
    print(f"     Arquivos  : {SCRIPT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
