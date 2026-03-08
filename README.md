# 📊 Entity Sentiment Analysis Service

Веб-сервис для анализа тональности по отношению к сущностям в новостных текстах.

## 🚀 Возможности

- **Анализ тональности**: негативная, нейтральная, позитивная
- **5 типов сущностей**: PERSON, ORGANIZATION, PROFESSION, COUNTRY, NATIONALITY
- **Интерактивный интерфейс**: Streamlit + Plotly графики
- **Docker поддержка**: готов к деплою
- **API-ready**: легко интегрируется в другие системы

## 📁 Структура проекта

entity-sentiment-service/
├── app.py # Веб-интерфейс
├── model.py # Модель и предиктор
├── train.py # Обучение модели
├── requirements.txt # Зависимости
├── Dockerfile # Контейнеризация
└── models/ # Сохранённые модели

## 🔧 Установка

### Локальный запуск

```bash
# Клонирование репозитория
git clone <your-repo-url>
cd entity-sentiment-service

# Создание виртуального окружения
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows

# Установка зависимостей
pip install -r requirements.txt

# Запуск приложения
streamlit run app.py

Docker запуск

# Сборка образа
docker build -t entity-sentiment-service .

# Запуск контейнера
docker run -p 8501:8501 entity-sentiment-service

📚 Обучение модели

python train.py \
    --train data/train_data.csv \
    --val data/validation_data_labeled.csv \
    --output models/best_model \
    --epochs 4 \
    --batch_size 8 \
    --lr 15e-6

🎯 Использование
Откройте http://localhost:8501
Введите текст новости
Укажите сущность для анализа
Выберите тип сущности
Нажмите "Анализировать"
