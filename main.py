"""
Detecção de Expressões Faciais em Tempo Real
=============================================
Uso:
    python main.py

Controles:
    's' → salvar screenshot em results/
    'q' → sair

Requisitos:
    - train/model.h5         (modelo treinado)
    - train/label_mapping.json (mapeamento de emoções)
"""

import cv2
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from tensorflow.keras.models import load_model

# ─── Configurações ────────────────────────────────────────────────────────────
SCRIPT_DIR      = Path(__file__).parent
MODEL_PATH      = SCRIPT_DIR / "train" / "model.keras"
MAPPING_PATH    = SCRIPT_DIR / "train" / "label_mapping.json"
RESULTS_DIR     = SCRIPT_DIR / "results"
IMG_SIZE        = 128          # deve bater com o treino
CAMERA_INDEX    = 0            # 0 = câmera padrão do MacBook
MIN_CONFIDENCE  = 0.40         # confiança mínima para exibir emoção
FACE_SCALE      = 1.1          # parâmetro scaleFactor do Haar Cascade
FACE_NEIGHBORS  = 5            # parâmetro minNeighbors do Haar Cascade
FACE_MIN_SIZE   = (60, 60)     # tamanho mínimo do rosto detectado

# Cores BGR por emoção (índice → cor)
EMOTION_COLORS = {
    0: (0,   0,   255),   # Raiva      (angry)    → Vermelho
    1: (0,   255,  0),    # Nojo       (disgust)  → Verde
    2: (255,  0,  255),   # Medo       (fear)     → Roxo
    3: (0,   255, 255),   # Felicidade (happy)    → Amarelo
    4: (255, 255, 255),   # Neutral    (neutral)  → Branco
    5: (255,  0,   0),    # Tristeza   (sad)      → Azul
    6: (0,   165, 255),   # Surpresa   (surprise) → Laranja
}

DEFAULT_EMOTION_NAMES = [
    "Raiva", "Nojo", "Medo", "Felicidade", "Tristeza", "Surpresa", "Neutral"
]


# ─── Utilidades ───────────────────────────────────────────────────────────────

def load_label_names() -> list[str]:
    """Carrega nomes das emoções do label_mapping.json."""
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH, encoding="utf-8") as f:
            mapping = json.load(f)
        names = []
        for i in range(7):
            entry = mapping.get(str(i), str(i))
            if isinstance(entry, dict):
                names.append(entry.get("pt", entry.get("en", str(i))))
            else:
                names.append(str(entry))
        return names
    return DEFAULT_EMOTION_NAMES


def preprocess_face(face_roi: np.ndarray) -> np.ndarray:
    """Pré-processa o ROI do rosto para entrada no modelo."""
    face_rgb   = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
    face_res   = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    face_norm  = face_res.astype(np.float32) / 255.0
    return np.expand_dims(face_norm, axis=0)   # (1, 128, 128, 3)


def draw_fps(frame: np.ndarray, fps: float):
    """Desenha FPS no canto superior esquerdo."""
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def draw_face_box(
    frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    emotion_name: str,
    confidence: float,
    color: tuple,
):
    """Desenha retângulo e label da emoção no frame."""
    # Retângulo ao redor do rosto
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Label com emoção e confiança
    label = f"{emotion_name}  {confidence*100:.0f}%"
    (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    label_y = max(y - 10, lh + 10)

    # Fundo semitransparente para o texto
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (x, label_y - lh - baseline - 4),
                  (x + lw + 4, label_y + baseline - 4),
                  color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # Texto
    text_color = (0, 0, 0) if sum(color) > 600 else (255, 255, 255)
    cv2.putText(frame, label, (x + 2, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_color, 2, cv2.LINE_AA)


def draw_instructions(frame: np.ndarray):
    """Desenha instruções de teclas na parte inferior do frame."""
    h = frame.shape[0]
    instructions = [
        ("'S' salvar screenshot", (10, h - 40)),
        ("'Q' sair",              (10, h - 12)),
    ]
    for text, pos in instructions:
        cv2.putText(frame, text, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)


def save_screenshot(frame: np.ndarray) -> Path:
    """Salva screenshot na pasta results/."""
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = RESULTS_DIR / f"emotion_{timestamp}.jpg"
    cv2.imwrite(str(out_path), frame)
    return out_path


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Detecção de Expressões Faciais em Tempo Real")
    print("=" * 60)

    # 1. Verificar modelo
    if not MODEL_PATH.exists():
        print(f"❌ Modelo não encontrado: {MODEL_PATH}")
        print("   Execute primeiro: python train/train_model.py")
        return

    # 2. Carregar modelo
    print("\n📦 Carregando modelo…")
    model = load_model(MODEL_PATH)
    print(f"  ✓ Modelo carregado ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

    # 3. Carregar nomes das emoções
    emotion_names = load_label_names()
    print(f"  ✓ Emoções: {emotion_names}")

    # 4. Haar Cascade para detecção de rostos
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("❌ Haar Cascade não encontrado. Verifique a instalação do OpenCV.")
        return

    # 5. Inicializar câmera
    print(f"\n📷 Inicializando câmera (índice {CAMERA_INDEX})…")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ Não foi possível acessar a câmera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("  ✓ Câmera iniciada. Pressione 'S' para screenshot, 'Q' para sair.")
    print()

    # ─── Loop principal ───────────────────────────────────────────────────────
    fps_counter  = 0
    fps_display  = 0.0
    fps_start    = time.time()
    last_predict_time = 0.0
    predict_interval  = 0.1   # predição a cada 100ms (~10 predições/s)

    # Cache da última emoção detectada por rosto
    last_emotions: list[tuple[int, float]] = []  # [(class_idx, confidence), ...]

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠ Frame inválido, encerrando…")
            break

        # Flip horizontal (espelho)
        frame = cv2.flip(frame, 1)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detecção de rostos
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=FACE_SCALE,
            minNeighbors=FACE_NEIGHBORS,
            minSize=FACE_MIN_SIZE,
        )

        now = time.time()
        run_predict = (now - last_predict_time) >= predict_interval

        if run_predict and len(faces) > 0:
            last_emotions = []
            for (x, y, w, h) in faces:
                roi   = frame[y:y+h, x:x+w]
                inp   = preprocess_face(roi)
                probs = model.predict(inp, verbose=0)[0]
                idx   = int(np.argmax(probs))
                conf  = float(probs[idx])
                last_emotions.append((idx, conf))
            last_predict_time = now

        # Desenhar resultados
        for i, (x, y, w, h) in enumerate(faces):
            if i < len(last_emotions):
                idx, conf = last_emotions[i]
            else:
                idx, conf = 6, 1.0   # Neutral como fallback

            color = EMOTION_COLORS.get(idx, (255, 255, 255))
            name  = emotion_names[idx] if conf >= MIN_CONFIDENCE else "?"

            draw_face_box(frame, x, y, w, h, name, conf, color)

        # Nenhum rosto detectado
        if len(faces) == 0:
            cv2.putText(frame, "Nenhum rosto detectado", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2, cv2.LINE_AA)

        # FPS
        fps_counter += 1
        elapsed = now - fps_start
        if elapsed >= 1.0:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_start   = now

        draw_fps(frame, fps_display)
        draw_instructions(frame)

        cv2.imshow("Detecção de Expressões Faciais", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:   # 'q' ou ESC
            print("\n⏹ Encerrando…")
            break
        elif key == ord("s"):
            path = save_screenshot(frame)
            print(f"📸 Screenshot salvo: {path}")
            # Flash visual de confirmação
            flash = frame.copy()
            cv2.rectangle(flash, (0, 0), (frame.shape[1], frame.shape[0]),
                          (0, 255, 0), 5)
            cv2.imshow("Detecção de Expressões Faciais", flash)
            cv2.waitKey(200)

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Encerrado.")


if __name__ == "__main__":
    main()
