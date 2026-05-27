# 😄 Detecção de Expressões Faciais em Tempo Real

Sistema de detecção de emoções faciais usando **MobileNetV2** + **OpenCV**, treinado no dataset **FER2013**.

## 📁 Estrutura do Projeto

```
computer-vision-seminar/
├── train/
│   ├── download_dataset.py    # Fase 1: Download e preparação do FER2013
│   ├── train_model.py         # Fase 2: Treinamento MobileNetV2
│   ├── evaluate_model.py      # Fase 3: Métricas e visualizações
│   ├── model.h5               # ← gerado pelo treino
│   └── label_mapping.json     # ← gerado pelo download
├── results/                   # Screenshots salvos em tempo real
├── main.py                    # Fase 4: Detecção em tempo real
├── requirements.txt
└── README.md
```

## 🚀 Como Executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar Kaggle API

Crie `~/.kaggle/kaggle.json` com suas credenciais:

```json
{
  "username": "SEU_USUARIO",
  "key": "SUA_API_KEY"
}
```

Obtenha em: [kaggle.com → Account → API → Create New Token](https://www.kaggle.com/settings/account)

```bash
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Baixar e preparar o dataset (~5–10 min)

```bash
python train/download_dataset.py
```

Gera os arquivos `.npy` na pasta `train/`.

### 4. Treinar o modelo (~2–4 horas em CPU)

```bash
python train/train_model.py
```

Salva `train/model.h5` e `train/training_curves.png`.

### 5. Avaliar o modelo (~5–10 min)

```bash
python train/evaluate_model.py
```

Gera métricas, matriz de confusão e relatório em `train/`.

### 6. Rodar detecção em tempo real

```bash
python main.py
```

| Tecla | Ação |
|-------|------|
| `S`   | Salvar screenshot em `results/` |
| `Q` / `ESC` | Encerrar |

---

## 🎭 Emoções Detectadas

| Idx | Emoção       | Cor no Display |
|-----|--------------|----------------|
| 0   | Raiva        | 🔴 Vermelho    |
| 1   | Nojo         | 🟢 Verde       |
| 2   | Medo         | 🟣 Roxo        |
| 3   | Felicidade   | 🟡 Amarelo     |
| 4   | Tristeza     | 🔵 Azul        |
| 5   | Surpresa     | 🟠 Laranja     |
| 6   | Neutral      | ⚪ Branco      |

---

## 🧠 Arquitetura

```
Input (128×128×3)
    ↓
[Data Augmentation]  ← apenas no treino
    ↓
MobileNetV2 (ImageNet, 100 camadas congeladas)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU)
    ↓
Dropout(0.5)
    ↓
Dense(7, Softmax) → probabilidade por emoção
```

**Por que MobileNetV2?**
- Apenas 3.5M parâmetros (vs ResNet50: 25M)
- Treinável em CPU em 2–4h
- Modelo final ~45 MB
- 15–25 FPS em tempo real

---

## 📊 Resultados Esperados

| Métrica              | Valor esperado |
|----------------------|----------------|
| Acurácia no teste    | 60–70%         |
| Tamanho do modelo    | ~45 MB         |
| FPS em tempo real    | 15–25          |
| Tempo de treino (CPU)| 2–4 horas      |
| Pico de memória RAM  | ~6 GB          |

> FER2013 é um dataset desafiador — acurácia humana é ~65%.

---

## ⚙️ Otimizações para CPU / 8 GB RAM

- **Batch size 32** (em vez de 128)
- **Resolução 128×128** (em vez de 224×224)
- **EarlyStopping** (patience=3)
- **Data augmentation on-the-fly** (sem pré-gerar)
- **Apenas 70% do dataset** para treino mais rápido
- **Congelar 100 camadas** da base MobileNetV2

---

## 📚 Referências

- [FER2013 Dataset (Kaggle)](https://www.kaggle.com/datasets/jonathanoheix/face-expression-recognition-dataset)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)
- [OpenCV Haar Cascade](https://docs.opencv.org/master/db/d28/tutorial_cascade_classifier.html)
- [TensorFlow CPU Guide](https://www.tensorflow.org/guide/optimize/optimize_cpu)
