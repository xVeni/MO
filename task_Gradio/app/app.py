import gradio as gr
from app.model_utils import (
    EQUATION_LATEX,
    FEATURES,
    R2,
    TARGET,
    TOP_FEATURES,
    make_scatter,
    predict_price,
)

# Три реальных примера из CSV: (список 13 признаков, реальное значение price_ln)
CASE_BUDGET: tuple[list[float], float] = (
    [2.0, 1.0, 600.0, 4000.0, 1.0, 0.0, 5.0, 600.0, 0.0, 1933.0, 0.0, 47.5065, -122.339],
    11.9576,
)
CASE_MEDIUM: tuple[list[float], float] = (
    [3.0, 1.75, 1310.0, 8600.0, 1.0, 0.0, 7.0, 1310.0, 0.0, 1987.0, 0.0, 47.6860, -122.185],
    13.0605,
)
CASE_EXPENSIVE: tuple[list[float], float] = (
    [4.0, 3.25, 5050.0, 20100.0, 1.5, 2.0, 11.0, 4750.0, 300.0, 1982.0, 2008.0, 47.6312, -122.223],
    14.8802,
)

KNOWN_CASES: list[tuple[list[float], float]] = [CASE_BUDGET, CASE_MEDIUM, CASE_EXPENSIVE]


def find_actual_price(values: list[float]) -> str:
    """Проверяет, совпадает ли ввод с одним из 3 примеров из CSV, и возвращает реальный price_ln.

    Аргументы:
    - values (list[float]): список из 13 значений признаков, введённых в форме.

    Возвращает:
    - str: реальное значение price_ln (строкой) или пояснение для ручного ввода.
    """
    for case_vals, actual_y in KNOWN_CASES:
        if values == case_vals:
            return f"{actual_y:.4f}"
    return "неизвестно (ручной ввод)"


def on_submit(
    bedrooms: float,
    bathrooms: float,
    sqft_living: float,
    sqft_lot: float,
    floors: float,
    view: float,
    grade: float,
    sqft_above: float,
    sqft_basement: float,
    yr_built: float,
    yr_renovated: float,
    lat: float,
    long: float,
) -> tuple[float, str, object, str]:
    """Обработчик кнопки предсказания: считает прогноз, подставляет реальное значение и строит графики.

    Аргументы:
    - bedrooms..long (float): значения всех 13 признаков, введённые в форме.

    Возвращает:
    - tuple[float, str, object, str]: предсказание модели, реальное значение, графики (Figure) и формула.
    """
    values: list[float] = [
        float(bedrooms),
        float(bathrooms),
        float(sqft_living),
        float(sqft_lot),
        float(floors),
        float(view),
        float(grade),
        float(sqft_above),
        float(sqft_basement),
        float(yr_built),
        float(yr_renovated),
        float(lat),
        float(long),
    ]

    # проверяем, что все поля заполнены
    if any(v is None for v in values):
        raise gr.Error("Заполните все поля признаков!", duration=10)

    pred: float = predict_price(values)  # сколько дала модель
    actual_text: str = find_actual_price(values)  # сколько реально (если выбран пример из CSV)
    fig = make_scatter(values, pred)  # графики по важным признакам

    return round(pred, 4), actual_text, fig, EQUATION_LATEX


def apply_case(case_data: tuple[list[float], float]) -> list[float]:
    """Подставляет 13 значений выбранного примера в поля ввода.

    Аргументы:
    - case_data (tuple[list[float], float]): кортеж (признаки, реальное значение price_ln).

    Возвращает:
    - list[float]: 13 чисел для заполнения полей ввода.
    """
    return case_data[0]


with gr.Blocks(title="Прогноз стоимости жилья") as demo:
    gr.Markdown("# Прогноз стоимости жилья (Линейная регрессия)")
    gr.Markdown(
        f"**R² модели:** `{R2:.4f}` | **Признаки на графиках:** `{', '.join(TOP_FEATURES)}`, **ось Y:** `{TARGET}`"
    )

    gr.Markdown("### Быстрые примеры из датасета")
    with gr.Row():
        btn_budget = gr.Button(f"1. Бюджетный дом (реально: {CASE_BUDGET[1]:.4f})")
        btn_medium = gr.Button(f"2. Средний дом (реально: {CASE_MEDIUM[1]:.4f})")
        btn_expensive = gr.Button(f"3. Дорогой дом (реально: {CASE_EXPENSIVE[1]:.4f})")

    # поля ввода для всех 13 признаков с подписями
    default_vals: list[float] = CASE_MEDIUM[0]
    with gr.Row():
        in_bedrooms = gr.Number(label="bedrooms (спальни)", value=default_vals[0])
        in_bathrooms = gr.Number(label="bathrooms (ванные)", value=default_vals[1])
        in_sqft_living = gr.Number(label="sqft_living (жилая площадь)", value=default_vals[2])
        in_sqft_lot = gr.Number(label="sqft_lot (площадь участка)", value=default_vals[3])
        in_floors = gr.Number(label="floors (этажи)", value=default_vals[4])
        in_view = gr.Number(label="view (вид)", value=default_vals[5])
        in_grade = gr.Number(label="grade (качество)", value=default_vals[6])

    with gr.Row():
        in_sqft_above = gr.Number(label="sqft_above (выше земли)", value=default_vals[7])
        in_sqft_basement = gr.Number(label="sqft_basement (подвал)", value=default_vals[8])
        in_yr_built = gr.Number(label="yr_built (год постройки)", value=default_vals[9])
        in_yr_renovated = gr.Number(label="yr_renovated (год ремонта)", value=default_vals[10])
        in_lat = gr.Number(label="lat (широта)", value=default_vals[11])
        in_long = gr.Number(label="long (долгота)", value=default_vals[12])

    input_fields: list[gr.Number] = [
        in_bedrooms,
        in_bathrooms,
        in_sqft_living,
        in_sqft_lot,
        in_floors,
        in_view,
        in_grade,
        in_sqft_above,
        in_sqft_basement,
        in_yr_built,
        in_yr_renovated,
        in_lat,
        in_long,
    ]

    submit_btn = gr.Button("Предсказать", variant="primary")

    with gr.Row():
        out_pred = gr.Number(label=f"Предсказание модели ({TARGET})")
        out_actual = gr.Textbox(
            label=f"Реальное значение из CSV ({TARGET})",
            value=f"{CASE_MEDIUM[1]:.4f}",
        )

    out_plot = gr.Plot(label="Диаграммы рассеяния по важным признакам")
    out_eq = gr.Markdown(value=EQUATION_LATEX, label="Уравнение регрессии")

    # привязываем 3 кнопки к подстановке значений в поля ввода
    btn_budget.click(fn=lambda: apply_case(CASE_BUDGET), outputs=input_fields)
    btn_medium.click(fn=lambda: apply_case(CASE_MEDIUM), outputs=input_fields)
    btn_expensive.click(fn=lambda: apply_case(CASE_EXPENSIVE), outputs=input_fields)

    # запуск расчёта при нажатии на "Предсказать"
    submit_btn.click(
        fn=on_submit,
        inputs=input_fields,
        outputs=[out_pred, out_actual, out_plot, out_eq],
    )

demo.launch()