import requests

url = "http://localhost:8093/serve/sentiment"

test_cases = [
    {"text": "Я был безмерно рад, что попал к этому человеку."},
    {"text": "Утюг и гладильная доска на каждом этаже."},
    {"text": "Вот твари, ненавижу."}
]

for i, payload in enumerate(test_cases, 1):
    print(f"--- Тест №{i} ---")
    print(f"Текст: {payload['text']}")

    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            result = response.json()
            print(f"Вердикт: {result['sentiment']} (Уверенность: {result['confidence']:.4f})")
            print(f"Распределение: {result['probabilities']}\n")
        else:
            print(f"Ошибка сервера: {response.status_code}, {response.text}\n")
    except Exception as e:
        print(f"Не удалось достучаться до эндпоинта: {e}\n")