# model.py
# -*- coding: utf-8 -*-
"""Обучение ExtraTrees и сохранение в et_model.joblib."""

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor

DATA_PATH = 'C:/Users/alexc/OneDrive/Рабочий стол/data_analysis/data301.xlsx'
MODEL_PATH = 'et_model.joblib'
TARGET = 'Удельная цена'

NUM_COLS = [
    'Общая площадь, кв.м',
    'Расстояние до центра, м.',
    'Население', 'Пешеходный трафик', 'Автомобильный трафик',
    'Доход низкий, %', 'Доход ниже среднего, %', 'Доход выше среднего, %',
    'Доход высокий, %', 'Доход премиум, %',
]
CAT_COLS = ['Город']

# Центры городов (широта, долгота)
CITY_CENTERS = {
    'Москва':          (55.755819, 37.617644),
    'Краснодар':       (45.035470, 38.975313),
    'Омск':            (54.989347, 73.368221),
    'Санкт-Петербург': (59.938676, 30.314494),
    'Казань':          (55.796127, 49.106414),
    'Екатеринбург':    (56.837435, 60.597636),
    'Новосибирск':     (55.030204, 82.920430),
    'Нижний Новгород': (56.326797, 44.006516),
    'Волгоград':       (48.707067, 44.516975),
    'Самара':          (53.195878, 50.100202),
    'Ростов-на-дону':  (47.222109, 39.718813),
    'Пермь':           (58.010455, 56.229443),
    'Красноярск':      (56.010543, 92.852581),
    'Уфа':             (54.735152, 55.958736),
    'Воронеж':         (51.660781, 39.200296),
    'Челябинск':       (55.159902, 61.402554),
}


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def train():
    df = pd.read_excel(DATA_PATH)
    df = df.dropna(subset=NUM_COLS + CAT_COLS + [TARGET]).copy()
    df = df[(df[TARGET] > 10_000) & (df[TARGET] < 1_500_000)]
    df = df[df['Расстояние до центра, м.'] > 0]

    X = df[NUM_COLS + CAT_COLS].copy()
    y = np.log1p(df[TARGET].values)

    pre = ColumnTransformer([
        ('num', Pipeline([
            ('imp', SimpleImputer(strategy='median')),
            ('sc', StandardScaler()),
        ]), NUM_COLS),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), CAT_COLS),
    ])

    model = Pipeline([
        ('pre', pre),
        ('m', ExtraTreesRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    model.fit(X, y)

    joblib.dump({'model': model, 'num_cols': NUM_COLS,
                 'cat_cols': CAT_COLS, 'centers': CITY_CENTERS},
                MODEL_PATH)
    print('Модель сохранена:', MODEL_PATH)


if __name__ == '__main__':
    train()