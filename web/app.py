from pathlib import Path
import io
import time
import logging
import numpy as np
import onnxruntime as ort
from PIL import Image
import streamlit as st


# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("gan-studio")
logger.setLevel(logging.INFO)


# Настройка страницы
st.set_page_config(
    page_title="GAN Studio",
    page_icon="🎨",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]


# Загрузка ONNX-модели
@st.cache_resource
def load_model():
    model_path = ROOT / "models" / "dcgan.onnx"

    try:
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )

        logger.info(
            "Model loaded successfully | model=DCGAN | runtime=ONNX"
        )

        return session

    except Exception:
        logger.exception("Model loading failed")
        raise


# Создание латентного вектора
def noise(seed, n, scale):
    return (
        np.random.default_rng(seed)
        .standard_normal((n, 100)) * scale
    ).astype(np.float32)


# Генерация изображений
def generate(z):
    try:
        session = load_model()

        t = time.perf_counter()

        y = session.run(
            None,
            {session.get_inputs()[0].name: z}
        )[0]

        ms = (time.perf_counter() - t) * 1000

        if y.shape != (len(z), 3, 32, 32):
            raise ValueError("Invalid output shape")

        if not np.isfinite(y).all():
            raise ValueError("Invalid output values")

        images = np.clip(
            (y.transpose(0, 2, 3, 1) + 1) * 127.5,
            0,
            255
        ).astype(np.uint8)

        logger.info(
            "Generation successful | batch=%d | latency_ms=%.2f",
            len(z),
            ms
        )

        return images, ms

    except Exception:
        logger.exception("Generation failed")
        raise


# Отображение сетки изображений
def display(z, columns):
    images, ms = generate(z)

    size = 128
    rows = (len(images) + columns - 1) // columns

    grid = Image.new(
        "RGB",
        (columns * size, rows * size),
        (24, 24, 24)
    )

    for i, arr in enumerate(images):
        image = Image.fromarray(arr).resize(
            (size, size),
            Image.Resampling.NEAREST
        )

        grid.paste(
            image,
            (
                (i % columns) * size,
                (i // columns) * size
            )
        )

    st.image(grid)

    st.caption(
        f"Инференс: {ms:.2f} мс • "
        f"{len(images)} изображений • "
        f"исходное разрешение 32 × 32"
    )

    buf = io.BytesIO()
    grid.save(buf, format="PNG")

    st.download_button(
        "Скачать сетку PNG",
        buf.getvalue(),
        "gan_studio.png",
        "image/png"
    )


# Основной интерфейс
st.title("GAN Studio")

st.caption(
    "Генерация изображений CIFAR-10 • "
    "DCGAN • ONNX Runtime"
)

st.sidebar.header("Параметры генерации")


# Выбор режима работы
mode = st.sidebar.radio(
    "Режим",
    [
        "Генерация по seed",
        "Интерполяция"
    ]
)


# Начальный seed
seed = int(
    st.sidebar.number_input(
        "Seed",
        min_value=0,
        max_value=2147483647,
        value=42,
        step=1
    )
)


# Масштаб латентного шума
scale = st.sidebar.slider(
    "Масштаб латентного шума",
    min_value=0.1,
    max_value=2.0,
    value=1.0,
    step=0.1
)

st.sidebar.caption(
    "Одинаковые параметры воспроизводят "
    "одинаковый латентный вектор."
)


# Режим генерации по seed
if mode == "Генерация по seed":

    n = st.sidebar.select_slider(
        "Количество изображений",
        options=[1, 4, 8, 16, 32, 64],
        value=16
    )

    columns = st.sidebar.select_slider(
        "Столбцов в сетке",
        options=[1, 2, 4, 8],
        value=4
    )

    z = noise(seed, n, scale)

    logger.info(
        "Generation request | mode=seed | seed=%d | "
        "scale=%.2f | batch=%d | columns=%d",
        seed,
        scale,
        n,
        columns
    )


# Режим интерполяции
else:

    end = int(
        st.sidebar.number_input(
            "Конечный seed",
            min_value=0,
            max_value=2147483647,
            value=123,
            step=1
        )
    )

    n = st.sidebar.slider(
        "Количество шагов",
        min_value=2,
        max_value=32,
        value=8
    )

    a = noise(seed, 1, scale)
    b = noise(end, 1, scale)

    alpha = np.linspace(
        0,
        1,
        n,
        dtype=np.float32
    )[:, None]

    z = (1 - alpha) * a + alpha * b

    columns = 4

    st.write(
        "Линейная интерполяция между двумя "
        "латентными векторами: от первого seed ко второму."
    )

    logger.info(
        "Generation request | mode=interpolation | "
        "start_seed=%d | end_seed=%d | "
        "scale=%.2f | steps=%d",
        seed,
        end,
        scale,
        n
    )


# Выполнение генерации
try:
    display(z, min(columns, n))

except Exception as exc:
    st.error(f"Ошибка генерации: {exc}")


# Информация о модели
with st.expander("О модели и ограничениях"):

    st.write(
        """
        **Архитектура:** DCGAN

        **Набор данных:** CIFAR-10

        **Лучшая эпоха:** 46

        **Test FID:** 39.7546

        **Inception Score:** 6.5213

        **Среда выполнения:** ONNX Runtime, CPU

        **Разрешение изображений:** 32 × 32 пикселя

        **Размерность латентного пространства:** 100

        Модель генерирует синтетические изображения.
        Результаты могут содержать визуальные артефакты,
        размытые объекты и искажения формы.

        Модель предназначена для исследовательских
        и образовательных целей. Сгенерированные
        изображения не следует выдавать за реальные
        фотографии.
        """
    )