import gradio as gr
from model import predict_price
from plot import create_scatter_plot
import matplotlib.pyplot as plt

def calculate(bedrooms: int, view: int, grade: int, sqft_above: float) -> tuple[str, plt.Figure]:
    """
    Выполнение предсказания стоимости дома и построение графика.

    :param bedrooms: количество спален 
    :param view: оценка вида из дома
    :param grade: оценка качества постройки
    :param sqft_above: площадь дома над уровнем земли
    :return: текст с результатом предсказания и график
    """
    prediction = predict_price(bedrooms, view, grade, sqft_above)

    result_text = f"Предсказанный price_ln: {prediction:.4f}"

    plot = create_scatter_plot(bedrooms, view, grade, sqft_above, prediction)

    return result_text, plot


with gr.Blocks() as demo:
    gr.Markdown("# Предсказание стоимости дома (R2: 0.5335)")

    gr.Markdown(
        r"$y = 10.92 + 0.04x_1 + 0.14x_2 + 0.24x_3 + 0.000075x_4$"
    )

    bedrooms = gr.Number(label="Количество спален", value=2)
    view = gr.Number(label="Оценка вида", value=0)
    grade = gr.Number(label="Качество постройки", value=7)
    sqft_above = gr.Number(label="Площадь дома (кв. футов)", value=1200)

    calculate_btn = gr.Button("Рассчитать")

    result = gr.Textbox(label="Результат")

    plot_output = gr.Plot(label="Диаграмма рассеяния")

    calculate_btn.click(
        fn=calculate,
        inputs=[bedrooms, view, grade, sqft_above],
        outputs=[result, plot_output]
    )


if __name__ == "__main__":
    demo.launch()
