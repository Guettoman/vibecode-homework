"""
app.py - Streamlit веб-интерфейс для анализа тональности сущностей
"""

import streamlit as st
from model import Predictor
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import json

st.set_page_config(
    page_title="Entity Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_predictor():
    """Кэшированная загрузка модели"""
    predictor = Predictor()
    predictor.load_model()
    return predictor

def create_sentiment_gauge(confidence: float, sentiment: str):
    """Создание индикатора тональности"""
    sentiment_colors = {
        "negative": "#FF4B4B",
        "neutral": "#FFA500",
        "positive": "#00CC00"
    }
    
    sentiment_values = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = sentiment_values.get(sentiment, 1),
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Тональность", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [None, 2], 'tickmode': 'array', 'tickvals': [0, 1, 2], 'ticktext': ['Негатив', 'Нейтрально', 'Позитив']},
            'bar': {'color': sentiment_colors.get(sentiment, "#FFA500")},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 0.5], 'color': "#FFE5E5"},
                {'range': [0.5, 1.5], 'color': "#FFF5E5"},
                {'range': [1.5, 2], 'color': "#E5FFE5"}
            ],
        }
    ))
    
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def create_probability_chart(probabilities: dict):
    """Создание графика вероятностей"""
    fig = go.Figure(data=[
        go.Bar(
            name='Вероятность',
            x=['Негативная', 'Нейтральная', 'Позитивная'],
            y=[
                probabilities.get('negative', 0),
                probabilities.get('neutral', 0),
                probabilities.get('positive', 0)
            ],
            marker_color=['#FF4B4B', '#FFA500', '#00CC00'],
            text=[f'{p:.1%}' for p in [
                probabilities.get('negative', 0),
                probabilities.get('neutral', 0),
                probabilities.get('positive', 0)
            ]],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title="Распределение вероятностей по классам",
        yaxis=dict(range=[0, 1], tickformat='.0%'),
        height=350,
        showlegend=False
    )
    
    return fig

def main():
    st.title("📊 Entity Sentiment Analysis")
    st.markdown("""
    ### Анализ тональности по отношению к сущностям в новостных текстах
    
    Эта модель определяет, является ли тональность текста **негативной**, **нейтральной** или **позитивной** 
    по отношению к указанной сущности (персона, организация, страна и т.д.)
    """)
    
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        entity_tags = ["PERSON", "ORGANIZATION", "PROFESSION", "COUNTRY", "NATIONALITY"]
        entity_tag_names = {
            "PERSON": "👤 Персона",
            "ORGANIZATION": "🏢 Организация",
            "PROFESSION": "💼 Профессия",
            "COUNTRY": "🌍 Страна",
            "NATIONALITY": "🏳️ Национальность"
        }
        
        selected_tag = st.selectbox(
            "Тип сущности",
            options=entity_tags,
            format_func=lambda x: entity_tag_names.get(x, x)
        )
        
        st.markdown("---")
        st.markdown("### ℹ️ О модели")
        st.info("""
        - **Архитектура**: ruRoberta-large
        - **Метрика**: F1-macro ~0.67
        - **Классы**: 3 (негатив, нейтраль, позитив)
        """)
        
        if st.button("🔄 Перезагрузить модель"):
            st.cache_resource.clear()
            st.success("Модель перезапущена!")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Ввод данных")
        
        sentence = st.text_area(
            "Текст новости/предложения",
            height=150,
            placeholder="Введите текст, содержащий сущность для анализа...",
            help="Текст должен содержать сущность, к которой будет применён анализ тональности"
        )
        
        entity = st.text_input(
            "Сущность для анализа",
            placeholder="Например: Путин, Газпром, Россия...",
            help="Укажите конкретную сущность из текста"
        )
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            analyze_button = st.button("🔍 Анализировать", type="primary", use_container_width=True)
        
        with col_btn2:
            clear_button = st.button("🗑️ Очистить", use_container_width=True)
        
        if clear_button:
            st.session_state.result = None
            st.rerun()
    
    with col2:
        st.subheader("📈 Результат")
        
        if analyze_button:
            if not sentence or not entity:
                st.error("⚠️ Пожалуйста, заполните оба поля!")
            else:
                with st.spinner("🤖 Анализ текста..."):
                    try:
                        predictor = load_predictor()
                        result = predictor.predict(
                            sentence=sentence,
                            entity=entity,
                            entity_tag=selected_tag
                        )
                        st.session_state.result = result
                    except Exception as e:
                        st.error(f"❌ Ошибка: {str(e)}")
                        st.session_state.result = None
        
        if st.session_state.get('result'):
            result = st.session_state.result
            
            if 'error' not in result:
                sentiment = result['sentiment']
                sentiment_ru = result['sentiment_ru']
                confidence = result['confidence']
                probabilities = result['probabilities']
                
                st.metric("Тональность", sentiment_ru.upper())
                st.metric("Уверенность", f"{confidence:.1%}")
                
                gauge_fig = create_sentiment_gauge(confidence, sentiment)
                st.plotly_chart(gauge_fig, use_container_width=True)
                
                prob_fig = create_probability_chart(probabilities)
                st.plotly_chart(prob_fig, use_container_width=True)
                
                with st.expander("📋 Детали предсказания"):
                    st.json({
                        "Тональность": sentiment_ru,
                        "Уверенность": f"{confidence:.2%}",
                        "Вероятности": probabilities,
                        "Сущность": result['input']['entity'],
                        "Тип сущности": result['input']['entity_tag']
                    })
                
                st.download_button(
                    "📥 Скачать результат (JSON)",
                    data=json.dumps(result, ensure_ascii=False, indent=2),
                    file_name=f"sentiment_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            else:
                st.error(f"❌ {result.get('error', 'Неизвестная ошибка')}")
    
    st.markdown("---")
    
    with st.expander("📚 Примеры использования"):
        st.markdown("""
        #### Пример 1: Персона
        - **Текст**: "Президент России выступил с важным заявлением о реформах."
        - **Сущность**: "Президент России"
        - **Тип**: PERSON
        
        #### Пример 2: Организация
        - **Текст**: "Компания Газпром объявила о рекордной прибыли за квартал."
        - **Сущность**: "Газпром"
        - **Тип**: ORGANIZATION
        
        #### Пример 3: Страна
        - **Текст**: "Россия показала отличные результаты на олимпиаде."
        - **Сущность**: "Россия"
        - **Тип**: COUNTRY
        """)
    
    st.markdown("""
    <div style='text-align: center; margin-top: 50px;'>
        <p style='color: gray;'>Entity Sentiment Analysis Service | Powered by ruRoberta-large</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()