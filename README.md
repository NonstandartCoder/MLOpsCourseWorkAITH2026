# MLOps Pipeline: Text Sentiment Classification (ruRoBERTa + ClearML)

Данный репозиторий содержит реализацию полного жизненного цикла ML-модели для задачи классификации тональности текста (Sentiment Analysis) на базе платформы **ClearML**.

Проект демонстрирует автоматизацию процессов подготовки данных, удаленного обучения модели `ruRoBERTa-large` на GPU-агенте, версионирования датасетов, регистрации моделей в Model Registry и развертывания отказоустойчивого инференс-эндпоинта с веб-интерфейсом на Streamlit.

## Структура проекта

```
├── data/
│   ├── train.csv                # Тренировочная выборка
│   └── test.csv                 # Тестовая выборка
├── screenshots/                 # Папка со скриншотами работы проекта для README
├── src/
│   ├── app.py                   # Пользовательский интерфейс (Streamlit UI)
│   ├── endpoing_tests.py        # Скрипт валидации HTTP-эндпоинта инференса
│   ├── get_data.py              # Загрузка данных и создание ClearML Dataset
│   ├── preprocess.py            # Класс препроцессинга/инференса для ClearML Serving
│   └── train.py                 # Скрипт fine-tuning модели (Hugging Face Trainer)
├── .env                         # Конфигурация окружения инфраструктуры
├── example.env                  # Пример конфигурации окружения инфраструктуры
├── README.md                    # Описание проекта
├── requirements.txt             # Файл с зависимостями
└── docker-compose.yaml          # Инфраструктура ClearML (Server, Agent, DB, Redis)
```

## Реализация этапов жизненного цикла модели

### ЭТАП 0. Подготовка инфраструктуры
*Все компоненты (ClearML, Агент, Serving, UI) работают на одной машине.* \

Инфраструктура ClearML полностью оркеструется через `docker-compose.yaml`. Сервис `agent-services` выступает в роли долгоживущего воркера. Задачи разворачиваются и исполняются изолированно внутри Docker-контейнеров на агенте благодаря вызову 
`task.execute_remotely(queue_name="TextClassification")` в коде `train.py`.

1. **Запуск инфраструктуры.**
   Создайте `.env` и убедитесь, что в `.env` указан правильный IP-адрес вашей машины (например, `192.168.0.100`), установите пакеты из requirements.txt 
   и запустите контейнеры:

   ```
   pip install -r requirements.txt
   docker-compose up -d
   ```

2. Чтобы компоненты системы могли корректно находить друг друга, вам необходимо настроить файл конфигурации ClearML SDK. Выполните команду в терминале и следуйте инструкциям:
   ```bash
   clearml-init
   ```

   Вам потребуется ввести внешние (доступные из сети) IP-адреса ваших сервисов, а не локальные хосты. Используйте IP-адрес хоста в вашей локальной сети (например, 192.168.0.100):
   
       Web Server: http://192.168.0.100:8080 (Интерфейс ClearML)
   
       API Server: http://192.168.0.100:8008 (Сервер API)
   
       Files Server: http://192.168.0.100:8081 (Хранилище артефактов)

### ЭТАП 1. Версионирование данных (Dataset)
1. **Подготовка данных.**

   Для получения данных создайте папку data в корне проекта и запустите скрипт:
   ```
   python src/get_data.py
   ```
   **ВАЖНО**: Если вы будете запускать скрипт, то необходимо в ~/clearml.conf (конфигурационный файл clearml на вашей машине) добавить следующее:
   ```
   agent {
    env: [
        "HF_TOKEN=<YOUR_HF_TOKEN>"
    ]
   }
   ```
   Это необходимо для того, чтобы не было проблем со скачиванием датасета с HF.

Скрипт `src/get_data.py` агрегирует данные из датасета `MonoHime/ru_sentiment_dataset`, сохраняет локальные CSV-сплиты и регистрирует их в системе как `RuSentiment` версии `1.0`. Скрипт обучения `train.py` не завязан на локальные файлы, а динамически запрашивает архив данных по его `clearml_dataset_id`.

### ЭТАП 2. Удаленное обучение и логирование

Скрипт `src/train.py` производит fine-tuning предобученной модели `ai-forever/ruRoberta-large` на 3 класса (Negative, Neutral, Positive).

* **Метрики:** Логируются `accuracy` и `f1_score` (macro) на каждой эпохе валидации.

* **Графики:**
  * Во вкладку **PLOTS** отправляется как изображение матрица ошибок (Confusion Matrix) средствами `matplotlib`.

* **Артефакты:** Финальные веса логируются как `model_directory` в формате артефакта ClearML Task.

Для запуска обучения выполните следующее:

   Запустите агент локально в терминале, указав ему слушать созданную очередь `TextClassification`:

   ```bash
   clearml-agent daemon --queue TextClassification
   ```

   После этого в другом терминале запустите `src/train.py` — задача зарегистрируется на сервере и автоматически уйдет на выполнение агенту:

   ```bash
   python src/train.py
   ```
### ЭТАП 3. Model Registry

По итогам сравнения экспериментов лучшая модель регистрируется в глобальном реестре как `OutputModel` с тегами `['transformers', 'torch']` и явным указанием версии `1.0.0`. В метаданные модели записываются финальные метрики качества. Модель переводится в статус **Published**, фиксируя состояние весов для деплоя, вручную через ClearML UI.

### ЭТАП 4. Развертывание инференса (ClearML Serving)

Для поднятия endpoint необходимо сделать следующее:
- Установите clearml-serving:
  ```
  pip install clearml-serving
  ```
- Создайте clearml-serving задачу с помощью:
   ```
   clearml-serving create --name "Sentiment Inference Service"
   ```
- Инференс развертывается с помощью запуска Docker-контейнера ClearML Serving:
   ```
   docker run -d --name clearml-inference -p 8093:8080 --gpus all \
   -e CLEARML_WEB_HOST="http://<ВАШ_IP>:8080" \
   -e CLEARML_API_HOST="http://<ВАШ_IP>:8008" \
   -e CLEARML_FILES_HOST="http://<ВАШ_IP>:8081" \
   -e CLEARML_API_ACCESS_KEY="ВАШ_КЛЮЧ" \
   -e CLEARML_API_SECRET_KEY="ВАШ_СЕКРЕТ" \
   -e CLEARML_SERVING_TASK_ID="ID_TASK_СЕРВИНГА" \
   -e CLEARML_EXTRA_PYTHON_PACKAGES="torch --extra-index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121) transformers" \
   allegroai/clearml-serving-inference:latest
   ```
- Зарегистрируйте опубликованную модель:
   ```
   clearml-serving --id ID_TASK_СЕРВИНГА model add --engine custom --endpoint "sentiment" --preprocess src/preprocess.py --model-id ID_МОДЕЛИ
   ```
- Для проверки корректности работы можете использовать скрипт `src/endpoint_tests.py`.

Кастомная логика в `src/preprocess.py` автоматически распаковывает zip-архив ClearML, инициализирует токенизатор и модель на GPU, валидирует входящий JSON-body, возвращая предсказанный класс и вероятности распределения.

### ЭТАП 5. UI (Streamlit)

**Описание UI**.

Интерфейс `src/app.py` предоставляет пользователю текстовое поле для ввода и кнопку отправки. Он полностью изолирован от модели и общается с ней по HTTP протоколу. В интерфейс встроена подсистемная валидация сетевых ошибок: обрабатываются `requests.exceptions.ConnectionError` и `Timeout`, защищая приложение от падения при сбоях на стороне сервера инференса. Дополнительно замеряется и выводится Latency каждого запроса.

**Запуск UI.**
   - В `.env` добавьте `ENDPOINT_URL = "http://localhost:8093/serve/sentiment"` (или другой адрес, на котором вы развернули ENDPOINT).
   - Выполните в корне проекта:
       ```bash
       streamlit run src/app.py --server.port 8501
       ```
Теперь по адресу `http://localhost:8501` будет содержаться UI. 

## Визуализация работы системы

| Элемент                      | Скриншот                                    |
|:-----------------------------|:--------------------------------------------|
| **Проекты**                  | ![Projects](screenshots/Projects.png)       |
| **Датасеты**                 | ![Datasets](screenshots/Datasets_view.png)  |
| **Оформленный датасет**      | ![Dataset](screenshots/Dataset.png)         |
| **Задачи**                   | ![Tasks](screenshots/Tasks.png)             |
| **Логирование метрик**       | ![Metrics](screenshots/Metrics.png)         |
| **Гиперпараметры**           | ![Hyperparams](screenshots/Hyperparams.png) |
| **Артефакты**                | ![Artifacts](screenshots/Artifacts.png)     |
| **Реестр моделей**           | ![Models](screenshots/Models.png)           |
| **Описание модели**          | ![Model](screenshots/Models_close.png)      |
| **Инференс-эндпоинт**        | ![Endpoint](screenshots/Endpoint.png)       |
| **UI-позитивное сообщение**  | ![UI_pos](screenshots/UI_positive.png)      |
| **UI-нейтральное сообщение** | ![UI_neutral](screenshots/UI_neutral.png)   |
| **UI-негативное сообщение**  | ![UI_negative](screenshots/UI_negative.png) |
| **UI-нет текста**            | ![UI_no_text](screenshots/UI_no_text.png)   |
---