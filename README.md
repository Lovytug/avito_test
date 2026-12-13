# Запуск

## Установка зависисмостей

```bash
pip install -r requirements.txt
```

## Обучение
Запуск начинается с корня проекта

Если необходим ообучение с нуля для датасета:

```bash
python main/train.py --train_path dataset/train.parquet
```

### Ключи

`--train_path` - путь к train датасету (разрешены следующие разрешения csv, csv.gz, parquet)

`--model_dir` - куда сохранить модель

`--full_data` - обучать ли на всем датасете. При таком режиме обучение проходит без оценок val and test

`--use_text` - использовать ли tfidf

`--use_embedding` - использовать ли эмбеддинги

`--use_cross_encoder` - использовать ли cross-encoder

## Предсказание 
Запуск начинается с корня проекта

```bash
python main/predict.py --test_path dataset/test.csv.gz
```

### Ключи

`--test_path` - путь к test датасету (разрешены следующие разрешения csv, csv.gz, parquet)

`--model_path` - Путь к joblib (по умолчанию main/model/<ваша модель>.joblib)

`--output_dir` - Куда сохранять submission (по умолчанию main/output/)

## Упоковка для ответов

```bash
python packer/pack_submission.py main/output/submission_latest.csv \
    --candidates dataset/test.csv.gz \
    --output main/output/submission_top10.txt
```

# Результаты
При Использовании catboost модели были получены метрики NDCG на 
- val  = 0.296766
- test = 0.297144
