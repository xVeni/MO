import pickle
import matplotlib.pyplot as plt
import pandas as pd
import seaborn

# Все 13 признаков в том же порядке, как при обучении модели LinReg
FEATURES: list[str] = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "view",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
]
TARGET: str = "price_ln"  # целевая переменная
TOP_FEATURES: list[str] = ["grade", "sqft_living", "lat"]  # несколько важных признаков для графиков
R2: float = 0.7445  # значение R2 модели из ноутбука

# Загружаем сохранённую модель один раз при старте приложения
with open("models/LinReg.pkl", "rb") as f:
    model = pickle.load(f)  # обученная модель LinearRegression

# Загружаем обучающую выборку для отображения точек на графиках
data: pd.DataFrame = pd.read_csv(
    "https://raw.githubusercontent.com/ivtipm/ML/refs/heads/main/datasets/house_prices/subsample_18.csv"
)

# Уравнение регрессии в LaTeX (коэффициенты округлены до 2 знаков)
EQUATION_LATEX: str = (
    r"$$\text{price\_ln} = "
    + f"{model.coef_[0]:.2f}x_1 + {model.coef_[1]:.2f}x_2 + {model.coef_[2]:.2f}x_3 + "
    + f"{model.coef_[3]:.2f}x_4 + {model.coef_[4]:.2f}x_5 + {model.coef_[5]:.2f}x_6 + "
    + f"{model.coef_[6]:.2f}x_7 + {model.coef_[7]:.2f}x_8 + {model.coef_[8]:.2f}x_9 + "
    + f"{model.coef_[9]:.2f}x_{{{10}}} + {model.coef_[10]:.2f}x_{{{11}}} + "
    + f"{model.coef_[11]:.2f}x_{{{12}}} + {model.coef_[12]:.2f}x_{{{13}}} + {model.intercept_:.2f}$$"
)


def predict_price(values: list[float]) -> float:
    """Считает предсказанное значение целевой переменной по списку признаков.

    Аргументы:
    - values (list[float]): список из 13 числовых значений признаков по порядку FEATURES.

    Возвращает:
    - float: предсказанное значение price_ln.
    """
    df_input: pd.DataFrame = pd.DataFrame([values], columns=FEATURES)  # таблица из 1 строки
    pred: float = float(model.predict(df_input)[0])  # предсказание модели
    return pred


def make_scatter(values: list[float], pred_y: float):
    """Строит несколько диаграмм рассеяния для важных признаков с выделенной точкой пользователя.

    Аргументы:
    - values (list[float]): введённые пользователем значения всех 13 признаков.
    - pred_y (float): предсказанное значение целевой переменной (ось Y).

    Возвращает:
    - Figure: объект графика matplotlib для вывода в gr.Plot.
    """
    # fig: matplotlib.figure.Figure — весь холст; axes: массив matplotlib.axes.Axes для подграфиков
    fig, axes = plt.subplots(1, len(TOP_FEATURES), figsize=(15, 4))

    for ax, feat_name in zip(axes, TOP_FEATURES):
        feat_idx: int = FEATURES.index(feat_name)  # индекс признака в списке FEATURES
        user_x: float = float(values[feat_idx])  # значение признака, введённое пользователем

        # точки обучающей выборки: ось X — признак, ось Y — целевая переменная
        seaborn.scatterplot(x=data[feat_name], y=data[TARGET], ax=ax, alpha=0.25, label="Выборка")

        # точка пользователя, выделенная красным цветом
        seaborn.scatterplot(
            x=[user_x],
            y=[pred_y],
            ax=ax,
            s=90,
            color="red",
            marker="o",
            label="Ваша точка",
            zorder=5,
        )

        ax.set_xlabel(feat_name)
        ax.set_ylabel(TARGET)
        ax.legend()

    plt.tight_layout()
    return fig