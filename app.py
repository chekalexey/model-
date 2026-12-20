# app.py
# -*- coding: utf-8 -*-
"""UI для предсказания удельной цены. Гео-метрики вводятся вручную."""

import os
import numpy as np
import pandas as pd
import joblib
import requests
import streamlit as st

st.set_page_config(page_title='Оценка удельной цены', page_icon='📍',
                   layout='centered')

# ---------- стили ----------
st.markdown("""
<style>
    .block-container { max-width: 640px; padding-top: 2.5rem; }
    h1 { font-weight: 600; font-size: 1.8rem; margin-bottom: 0.2rem; }
    .subtitle { color: #6b7280; font-size: 0.95rem; margin-bottom: 1.5rem; }
    .result-card {
        background: #f8fafc; border: 1px solid #e2e8f0;
        border-radius: 14px; padding: 22px 26px; margin-top: 1.2rem;
    }
    .result-value { font-size: 2.1rem; font-weight: 700; color: #0f172a; }
    .result-note { color: #64748b; font-size: 0.9rem; }
    .metric-row { display: flex; justify-content: space-between;
                  padding: 4px 0; font-size: 0.9rem; color: #334155; }
    .metric-key { color: #64748b; }
</style>
""", unsafe_allow_html=True)

# ---------- загрузка модели ----------
MODEL_URL = "https://github.com/chekalexey/model-/releases/tag/v1.0.0/et_model.joblib"
MODEL_PATH = "et_model.joblib"

@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Загрузка модели..."):
            r = requests.get(MODEL_URL, stream=True)
            r.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        # Проверка размера файла
        size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
        if size_mb < 1000:  # Ваш файл модели около 1400 MB
            st.error(f"Файл модели неполный: {size_mb:.2f} MB")
            os.remove(MODEL_PATH)
            st.stop()
    return joblib.load(MODEL_PATH)

bundle = load_bundle()
model = bundle['model']
centers = bundle['centers']

# ---------- заголовок ----------
st.markdown("<h1>Оценка удельной цены</h1>", unsafe_allow_html=True)
st.markdown('<div class="subtitle">Коммерческая недвижимость · города-миллионники РФ</div>',
            unsafe_allow_html=True)

# ---------- форма ----------
with st.form('input'):
    city = st.selectbox('Город', sorted(centers.keys()))
    c1, c2 = st.columns(2)
    lon = c1.number_input('Долгота', value=60.597636, format='%.6f', step=0.000001)
    lat = c2.number_input('Широта', value=56.837435, format='%.6f', step=0.000001)

    area = st.number_input(
        'Общая площадь, кв.м',
        min_value=1.0, max_value=100_000.0,
        value=100.0, step=10.0, format='%.1f',
        help='Площадь объекта. Влияет на удельную цену: крупные лоты обычно '
             'торгуются с дисконтом за метр.'
    )

    st.markdown('**Гео-метрики**')
    g1, g2, g3 = st.columns(3)
    population = g1.number_input('Население', min_value=0.0, value=0.0,
                                 step=1000.0, format='%.0f')
    pedestrian = g2.number_input('Пешеходный трафик', min_value=0.0, value=0.0,
                                 step=100.0, format='%.0f')
    auto = g3.number_input('Автомобильный трафик', min_value=0.0, value=0.0,
                           step=100.0, format='%.0f')

    st.markdown('**Доход, %**')
    d1, d2 = st.columns(2)
    income_low = d1.number_input('Доход низкий, %', min_value=0.0, max_value=100.0,
                                 value=6.16, step=0.01, format='%.2f')
    income_below = d2.number_input('Доход ниже среднего, %', min_value=0.0,
                                   max_value=100.0, value=26.0, step=0.01,
                                   format='%.2f')
    d3, d4, d5 = st.columns(3)
    income_above = d3.number_input('Доход выше среднего, %', min_value=0.0,
                                   max_value=100.0, value=54.91, step=0.01,
                                   format='%.2f')
    income_high = d4.number_input('Доход высокий, %', min_value=0.0,
                                  max_value=100.0, value=12.1, step=0.01,
                                  format='%.2f')
    income_premium = d5.number_input('Доход премиум, %', min_value=0.0,
                                     max_value=100.0, value=0.83, step=0.01,
                                     format='%.2f')

    submitted = st.form_submit_button('Рассчитать', use_container_width=True)

# ---------- обработка ----------
if submitted:
    if city not in centers:
        st.error('Город не найден в справочнике центров.')
        st.stop()

    status = st.status('Готовлю расчёт…', expanded=True)
    try:
        # 1) расстояние
        status.write('**Шаг 1/2.** Расстояние до центра города…')
        lat_c, lon_c = centers[city]
        R = 6371000.0
        p1, p2 = np.radians(lat), np.radians(lat_c)
        dp = np.radians(lat_c - lat)
        dl = np.radians(lon_c - lon)
        a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        dist_m = 2 * R * np.arcsin(np.sqrt(a))
        status.write('Расстояние: **{:,.0f} м**'.format(dist_m))

        # 2) предсказание
        status.write('**Шаг 2/2.** Предсказание модели…')
        row = {
            'Общая площадь, кв.м': area,
            'Расстояние до центра, м.': dist_m,
            'Население': population,
            'Пешеходный трафик': pedestrian,
            'Автомобильный трафик': auto,
            'Доход низкий, %': income_low,
            'Доход ниже среднего, %': income_below,
            'Доход выше среднего, %': income_above,
            'Доход высокий, %': income_high,
            'Доход премиум, %': income_premium,
            'Город': city,
        }
        X = pd.DataFrame([row])[bundle['num_cols'] + bundle['cat_cols']]
        y_log = model.predict(X)[0]
        price = float(np.expm1(y_log))
        total = price * area

        status.update(label='Готово', state='complete', expanded=False)

        # результат
        st.markdown(f"""
        <div class="result-card">
            <div class="result-note">Оценка удельной цены</div>
            <div class="result-value">{price:,.0f} ₽/м²</div>
            <div class="result-note">≈ {price/1000:,.1f} тыс. ₽ за м² ·
                оценочная стоимость объекта ≈ {total/1e6:,.2f} млн ₽</div>
            <hr style="border:none;border-top:1px solid #e2e8f0;margin:14px 0;">
            <div class="metric-row"><span class="metric-key">Город</span><span>{city}</span></div>
            <div class="metric-row"><span class="metric-key">Площадь</span><span>{area:,.1f} м²</span></div>
            <div class="metric-row"><span class="metric-key">Расстояние до центра</span><span>{dist_m:,.0f} м</span></div>
            <div class="metric-row"><span class="metric-key">Население</span><span>{population:,.0f}</span></div>
            <div class="metric-row"><span class="metric-key">Пешеходный трафик</span><span>{pedestrian:,.0f}</span></div>
            <div class="metric-row"><span class="metric-key">Автомобильный трафик</span><span>{auto:,.0f}</span></div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander('Все введённые метрики'):
            st.json({
                'Население': population,
                'Пешеходный трафик': pedestrian,
                'Автомобильный трафик': auto,
                'Доход низкий, %': income_low,
                'Доход ниже среднего, %': income_below,
                'Доход выше среднего, %': income_above,
                'Доход высокий, %': income_high,
                'Доход премиум, %': income_premium,
            })

    except Exception as e:
        status.update(label='Ошибка', state='error')
        st.exception(e)