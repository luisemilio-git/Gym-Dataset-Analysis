# Predição de Calorias Queimadas em Treinos (Regressão Linear vs. MLP)

Este projeto tem como objetivo comparar modelos lineares regularizados (**Ridge** e **Lasso**) e uma rede neural **Multilayer Perceptron (MLP)** implementada em **PyTorch**, utilizando validação cruzada e ajuste de hiperparâmetros.

---

## Estrutura do Repositório

```text
├── base-de-dados/       # Conjunto de dados utilizado (gym.csv)
├── codigos/             # Scripts de pré-processamento, treinamento e avaliação
├── .gitignore           # Arquivos e diretórios ignorados pelo Git
├── README.md            # Documentação do projeto
└── requirements.txt     # Dependências do ambiente Python
```

---

## Base de Dados e Pré-processamento

O modelo utiliza as seguintes variáveis de entrada (*features*) da base `gym.csv`:

* **Numéricas (12):** `Age`, `Weight (kg)`, `Height (m)`, `Max_BPM`, `Avg_BPM`, `Resting_BPM`, `Session_Duration (hours)`, `Fat_Percentage`, `Water_Intake (liters)`, `Workout_Frequency (days/week)`, `Experience_Level` e `BMI`.
* **Categóricas (2):** `Gender` e `Workout_Type` (transformadas via *One-Hot Encoding* com tratamento para valores ausentes).
* **Variável Alvo (*Target*):** `Calories_Burned`.

### Pipeline de Tratamento
1. **Divisão dos dados:** Separação estratificada em **80% para treino/validação cruzada** e **20% para teste final** (`random_state=42`).
2. **Imputação e Escalonamento:** Uso de `SimpleImputer(strategy='median')` seguido de `StandardScaler()` ajustados exclusivamente nos conjuntos de treino de cada divisão para evitar vazamento de dados (*data leakage*).
3. **Padronização do Alvo (MLP):** Na rede neural, a variável `Calories_Burned` também é padronizada ($\mu = 0$, $\sigma = 1$) durante o treinamento e reconvertida para a escala original na inferência.

---

## Modelos e Metodologia

### 1. Ridge Regression (`RidgeCV`)
* Regressão linear com regularização $L_2$ e seleção automática do melhor parâmetro $\alpha$ via validação cruzada de 5 *folds*.

### 2. Lasso Regression (`LassoCV`)
* Regressão linear com regularização $L_1$ e seleção automática de $\alpha$ via validação cruzada de 5 *folds*, permitindo também observar a seleção e importância relativa das variáveis.

### 3. Multilayer Perceptron (`MLP` - PyTorch)
* **Arquitetura:** Duas camadas ocultas totalmente conectadas com ativação `ReLU` e camada de saída linear.
* **Treinamento:** Otimizador `Adam`, função de perda `MSELoss`, *batch size* de 32 e **Early Stopping** (paciência de 15 épocas sobre a perda de validação, com limite de 200 épocas).
* **Ajuste de Hiperparâmetros:** *Grid Search* avaliado via **5-Fold Cross-Validation** (`KFold`) testando 24 combinações:
  * Camadas ocultas (`hidden`): `(32, 16)`, `(64, 32)`, `(128, 64)`
  * Taxa de aprendizado (`lr`): `0.001`, `0.003`, `0.01`, `0.03`
  * Decaimento de peso (`weight_decay`): `0.0`, `$10^{-4}$`

---

## Avaliação e Visualizações Geradas

Ao final da execução, os modelos são avaliados no conjunto de teste por meio das métricas **RMSE** (*Root Mean Squared Error*), **MAE** (*Mean Absolute Error*) e **$R^2$** (*Coeficiente de Determinação*), gerando três gráficos comparativos:

* `previsto_real.png`: Dispersão entre valores reais e previstos lado a lado para **MLP**, **Ridge** e **Lasso**.
* `curva_loss.png`: Evolução do erro quadrático médio (MSE) de treino e validação ao longo das épocas da melhor MLP.
* `coeficientes.png`: Gráfico de barras horizontais comparando a magnitude dos coeficientes padronizados entre **Ridge** e **Lasso**.

---

## Como Executar

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/luisemilio-git/seu-repositorio.git
   cd seu-repositorio
   ```

2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Execute o script principal:**
   *(Certifique-se de que o caminho para `gym.csv` no script aponte corretamente para `base-de-dados/gym.csv` caso execute a partir da raiz).*
   ```bash
   python codigos/seu_script.py
   ```

---

## Tecnologias Utilizadas

* **Python 3**
* **Pandas** & **NumPy** (manipulação e análise de dados)
* **Scikit-learn** (pré-processamento, validação cruzada, métricas, Ridge e Lasso)
* **PyTorch** (construção e treinamento da MLP)
* **Matplotlib** (visualização de resultados e curvas de aprendizado)
