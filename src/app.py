import os
import time
import requests
import streamlit as st

from dotenv import load_dotenv

load_dotenv()
ENDPOINT_URL = os.getenv("API_ENDPOINT")

st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("Анализ тональности текста")
st.write("Интерфейс взаимодействует с моделью ruRoBERTa через эндпоинт ClearML Serving.")

user_input = st.text_area(
    "Введите текст для анализа:",
    placeholder="Например: ClearML Serving развернулся очень быстро, я доволен результатами!",
    height=150
)

if st.button("Анализировать", type="primary"):
    if not user_input.strip():
        st.warning("Пожалуйста, введите хоть какой-нибудь текст.")
    else:
        with st.spinner("Отправка запроса на сервер инференса..."):
            start_time = time.time()

            try:
                response = requests.post(ENDPOINT_URL, json={"text": user_input}, timeout=5)

                latency = time.time() - start_time

                if response.status_code == 200:
                    result = response.json()

                    label = result.get("sentiment", "Unknown")
                    confidence = result.get("confidence", 0.0)
                    probabilities = result.get("probabilities", {})

                    st.success("Анализ успешно завершен.")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(label="Предсказанный класс (Label)", value=label)
                    with col2:
                        st.metric(label="Время ответа (Latency)", value=f"{latency:.3f} сек")

                    st.subheader("Вероятности классов:")
                    for cls, prob in probabilities.items():
                        st.progress(prob, text=f"{cls}: {prob * 100:.1f}%")

                else:
                    st.error(f"Ошибка сервера: {response.status_code}. Пожалуйста, попробуйте позже.")

            except requests.exceptions.ConnectionError:
                st.error("Сервер в данный момент недоступен. Пожалуйста, попробуйте позже.")
            except requests.exceptions.Timeout:
                st.error("Время ожидания сервера вышло. Пожалуйста, попробуйте позже.")
            except Exception as e:
                st.error(f"Произошла непредвиденная ошибка: {e}. Пожалуйста, попробуйте позже.")