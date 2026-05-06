# News Topic Classifier

NLP-проект для классификации новостей AG News на 4 класса:

- World
- Sports
- Business
- Sci/Tech

Модель построена на PyTorch: `Embedding -> Bidirectional GRU -> Linear`.
API реализован на FastAPI.

## Структура проекта

```text
news-topic-classifier/
├── data/
│   ├── train.csv
│   └── test.csv
├── model.pt
├── train.py
├── api.py
├── utils.py
├── requirements.txt
└── README.md
```

## Установка

```bash
pip install -r requirements.txt
```

## Данные


```text
data/train.csv
data/test.csv
```

## Обучение

```bash
python train.py
```

После обучения появится файл:

```text
model.pt
```

Он содержит:

- веса модели
- словарь `vocab`
- параметры модели
- названия классов
- `max_len`

## Запуск API



```bash
uvicorn api:appl --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Endpoints

### Health check

```http
GET /health
```

### Classes

```http
GET /classes
```

### Predict one text

```http
POST /predict
```

Request:

```json
{
  "text": "Apple releases new iPhone with advanced artificial intelligence features"
}
```

Response:

```json
{
  "text": "Apple releases new iPhone with advanced artificial intelligence features",
  "predicted_class": "Sci/Tech",
  "probabilities": {
    "World": 0.0879,
    "Sports": 0.0007,
    "Business": 0.0026,
    "Sci/Tech": 0.9087
  }
}
```

### Predict batch

```http
POST /predict_batch
```

Request:

```json
{
  "texts": [
    "Apple releases new iPhone with AI features",
    "The football team won the championship",
    "Stock markets rise after strong earnings reports"
  ]
}
```

## Метрики текущей версии


```text
Accuracy: 0.91
Macro F1: 0.91
Weighted F1: 0.91
```


