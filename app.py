from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from plotly.graph_objects import Figure

type Prices = pd.Series[float]
type Samples = dict[str, Prices]

BASELINE = "Базовая"
CURRENT = "Новая"
COLORS = {BASELINE: "#5264C9", CURRENT: "#008C7A"}
METRICS = {
    "count": "Объявлений",
    "50%": "Медиана",
    "mean": "Средняя цена",
    "90%": "90-й перцентиль",
}


def read_predictions(file: BytesIO) -> Prices:
    """Прочитать прогнозы из CSV и проверить числовые значения."""
    try:
        values = pd.read_csv(file, usecols=["prediction"], dtype="string")["prediction"]
    except ValueError as error:
        raise ValueError(
            "Нужен CSV в UTF-8 со столбцом prediction и разделителем-запятой."
        ) from error

    prices = pd.to_numeric(values, errors="coerce").astype(float)
    if prices.empty or not np.isfinite(prices).all():
        raise ValueError("В столбце prediction должны быть числа без пропусков.")
    return prices


def demo_samples() -> Samples:
    """Создать воспроизводимый пример для сравнения цен."""
    rng = np.random.default_rng(42)
    return {
        BASELINE: pd.Series(rng.lognormal(np.log(120), 0.45, 1000).round(2)),
        CURRENT: pd.Series(rng.lognormal(np.log(145), 0.5, 800).round(2)),
    }


def load_samples() -> Samples:
    """Прочитать выбранные файлы или показать пример."""
    st.sidebar.header("Выборки")
    st.sidebar.caption("Загрузите CSV со столбцом `prediction`. Для сравнения выберите два файла.")
    files = {
        BASELINE: st.sidebar.file_uploader("Базовая выборка", type="csv"),
        CURRENT: st.sidebar.file_uploader("Новая выборка", type="csv"),
    }
    samples: Samples = {}
    for name, file in files.items():
        if file is not None:
            try:
                samples[name] = read_predictions(file)
            except ValueError as error:
                st.error(f"{name} выборка. {error}")
                st.stop()

    if samples:
        return samples

    st.badge("Демонстрационные данные", icon=":material/science:", color="violet")
    return demo_samples()


def show_metrics(samples: Samples) -> None:
    """Показать статистику цен и разницу с базовой выборкой."""
    selected = CURRENT if CURRENT in samples else BASELINE
    compare = BASELINE in samples and CURRENT in samples
    if compare:
        st.caption("Цена за ночь в новой выборке. Изменения рассчитаны относительно базовой.")
    else:
        st.caption(f"{selected} выборка · Прогнозы за ночь")

    stats = {name: prices.describe(percentiles=[0.5, 0.9]) for name, prices in samples.items()}
    columns = st.columns(len(METRICS))
    for column, (key, label) in zip(columns, METRICS.items(), strict=True):
        value = stats[selected][key]
        digits, unit = (0, "") if key == "count" else (2, " £")
        delta = description = None
        if compare:
            previous = stats[BASELINE][key]
            delta = f"{value - previous:+.{digits}f}{unit}"
            description = f"было {previous:.{digits}f}{unit}"

        column.metric(
            label,
            f"{value:.{digits}f}{unit}",
            delta=delta,
            delta_color="off",
            delta_description=description,
            border=True,
        )


def render_chart(title: str, chart: Figure) -> None:
    """Оформить график с ценами в фунтах и долями в процентах."""
    chart.update_layout(
        height=340,
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        legend={"orientation": "h", "title_text": ""},
        xaxis={"title": "Цена за ночь", "tickprefix": "£"},
        yaxis={"title": None, "ticksuffix": "%"},
    )
    with st.container(border=True):
        st.subheader(title)
        st.plotly_chart(chart, config={"displayModeBar": False})


def show_charts(samples: Samples) -> None:
    """Сравнить доли объявлений на общей шкале цен."""
    data = pd.concat(samples, names=["Выборка"]).reset_index(level=0, name="Цена")
    options = {"x": "Цена", "color": "Выборка", "color_discrete_map": COLORS}
    left, right = st.columns(2)

    with left:
        histogram = px.histogram(data, **options, histnorm="percent", barmode="group", nbins=25)
        histogram.update_traces(hovertemplate="%{x} · %{y:.1f}% объявлений")
        render_chart("Распределение цен", histogram)

    with right:
        markers = len(data) < 20 or any(len(prices) == 1 for prices in samples.values())
        budget = px.ecdf(data, **options, ecdfnorm="percent", markers=markers)
        budget.update_traces(hovertemplate="До £%{x:.2f} · %{y:.1f}%")
        render_chart("Доля в пределах бюджета", budget)


def main() -> None:
    """Запустить анализ прогнозов аренды в Лондоне."""
    st.set_page_config(
        page_title="Аренда в Лондоне", page_icon=":material/apartment:", layout="wide"
    )
    st.title("Стоимость аренды в Лондоне")
    samples = load_samples()
    show_metrics(samples)
    show_charts(samples)


if __name__ == "__main__":
    main()
