import os
import json
import re
import warnings

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, pointbiserialr

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_recall_curve, average_precision_score

from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

import keras_tuner as kt

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, 'fig')

TEST_SIZE = 0.2
N_FOLDS = 5
N_STABILITY_RUNS = 5

# Кольори графіків: жовтий, зелений, червоний
YELLOW = '#F2C14E'
GREEN = '#5BA85A'
RED = '#C0392B'
PALETTE = [YELLOW, GREEN, RED]

plt.rcParams.update({'font.size': 11, 'figure.dpi': 150,
                     'axes.grid': True, 'grid.alpha': 0.3})

# Конфігурація трьох наборів даних. Для кожного явно вказано цільову
# змінну, її позитивне значення та стовпці-ідентифікатори, які треба
# вилучити. Без вилучення ідентифікаторів унітарне кодування створює
# тисячі непотрібних ознак.
DATASETS = {
    'telco': {
        'title': 'Telco Customer Churn',
        'files': ['telco.csv', 'WA_Fn-UseC_-Telco-Customer-Churn.csv',
                  'WA_FnUseC_TelcoCustomerChurn.csv'],
        'target': ['Churn', 'churn'],
        'positive': 'Yes',
        'id_columns': ['customerID'],
        'is_main': True,
    },
    'bank': {
        'title': 'Bank Customer Churn',
        'files': ['bank_churn.csv', 'Churn_Modelling.csv'],
        'target': ['churn', 'Churn', 'Exited'],
        'positive': 1,
        'id_columns': ['customer_id', 'CustomerId', 'Surname',
                       'RowNumber'],
        'is_main': False,
    },
    'hr': {
        'title': 'IBM HR Attrition',
        'files': ['hr_attrition.csv', 'WA_Fn-UseC_-HR-Employee-Attrition.csv'],
        'target': ['Attrition', 'attrition'],
        'positive': 'Yes',
        'id_columns': ['EmployeeCount', 'EmployeeNumber', 'Over18',
                       'StandardHours'],
        'is_main': False,
    },
}

SEARCH_DIRS = ['', 'data2', 'Датасет', 'data', 'dataset']


def find_target(df, candidates):
    """Пошук стовпця цільової змінної серед можливих назв"""
    if isinstance(candidates, str):
        candidates = [candidates]
    lowered = {c.strip().lower(): c for c in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.strip().lower() in lowered:
            return lowered[name.strip().lower()]
    return None




def find_file(names):
    """Пошук файлу набору даних у теці скрипта та підтеках"""
    for folder in SEARCH_DIRS:
        for name in names:
            path = os.path.join(SCRIPT_DIR, folder, name)
            if os.path.exists(path):
                return path
    return None


def load_dataset(key):
    """Завантаження набору даних за конфігурацією

    Повертає таблицю ознак, цільову змінну та довідку про набір.
    Позитивний клас перевіряється явно: якщо його частка перевищує
    половину, це майже напевно означає, що класи переплутано.
    """
    cfg = DATASETS[key]
    path = find_file(cfg['files'])
    if path is None:
        print(f"  Набір «{cfg['title']}» не знайдено, пропускаємо")
        return None, None, None

    df = pd.read_csv(path, encoding='utf-8-sig')
    n_raw_columns = df.shape[1]

    # Telco: TotalCharges зберігається як текст через приховані пропуски
    if key == 'telco':
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        n_missing = int(df['TotalCharges'].isna().sum())
        df['TotalCharges'] = df['TotalCharges'].fillna(0)
    else:
        n_missing = int(df.isna().sum().sum())
        df = df.fillna(0)

    target = find_target(df, cfg['target'])
    if target is None:
        print(f"  У наборі «{cfg['title']}» не знайдено стовпця цільової "
              f"змінної, набір пропущено")
        return None, None, None

    if pd.api.types.is_numeric_dtype(df[target]):
        y = (df[target] == cfg['positive']).astype(int)
    else:
        y = (df[target] == cfg['positive']).astype(int)

    share = y.mean()
    if share > 0.5:
        print(f"  Увага: частка позитивного класу {share:.1%} перевищує "
              f"половину, класи інвертовано")
        y = 1 - y
        share = y.mean()

    features = df.drop(columns=[target])
    features = features.drop(columns=[c for c in cfg['id_columns']
                                      if c in features.columns])
    n_features_raw = features.shape[1]

    info = {'title': cfg['title'], 'path': os.path.basename(path),
            'n_rows': int(len(df)), 'n_columns_raw': n_raw_columns,
            'n_features_raw': int(n_features_raw),
            'n_missing': n_missing,
            'positive_share': round(float(share) * 100, 1)}

    print(f"\n  {cfg['title']} ({info['path']})")
    print(f"    записів: {info['n_rows']}, стовпців у файлі: {n_raw_columns}")
    print(f"    ознак після вилучення ідентифікаторів: {n_features_raw}")
    print(f"    заповнено пропусків: {n_missing}")
    print(f"    частка позитивного класу: {info['positive_share']} %")
    return features, y, info


def describe_numeric(features, title):
    """Описова статистика числових ознак"""
    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.nunique() > 5]
    if numeric.empty:
        return pd.DataFrame()
    table = numeric.describe().T[['mean', 'std', 'min', '50%', 'max']].round(2)
    print(f"\n    Описова статистика ({title}):")
    print(table.head(8).to_string())
    return table


def chi_square_analysis(features, y):
    """Критерій хі-квадрат та V Крамера для категоріальних ознак"""
    categorical = features.select_dtypes(include=['object', 'string']).columns
    rows = []
    for column in categorical:
        table = pd.crosstab(features[column], y)
        if table.shape[0] < 2:
            continue
        chi2, p_value, dof, expected = chi2_contingency(table)
        n = table.values.sum()
        cramer_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rows.append({'feature': column, 'chi2': round(chi2, 1),
                     'p_value': p_value, 'cramer_v': round(cramer_v, 3),
                     'significant': bool(p_value < 0.05)})
    rows = sorted(rows, key=lambda r: -r['chi2'])
    if rows:
        print(f"\n    Критерій хі-квадрат (топ-5 з {len(rows)}):")
        for r in rows[:5]:
            mark = 'значущий' if r['significant'] else 'НЕ значущий'
            print(f"      {r['feature']:22s} chi2={r['chi2']:8.1f} "
                  f"p={r['p_value']:.4f} V={r['cramer_v']:.3f} {mark}")
    return rows


def ttest_analysis(features, y):
    """t-критерій Стьюдента та коефіцієнти величини ефекту

    Окрім p-значення обчислюємо два показники сили ефекту: точковий
    бісеріальний коефіцієнт кореляції та d Коена, які не залежать від
    обсягу вибірки, на відміну від самого p-значення.
    """
    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.nunique() > 5]
    rows = []
    for column in numeric.columns:
        group_pos = numeric.loc[y == 1, column]
        group_neg = numeric.loc[y == 0, column]
        t_stat, p_value = ttest_ind(group_pos, group_neg, equal_var=False)
        r_pb, _ = pointbiserialr(y, numeric[column])

        # d Коена: різниця середніх у частках об'єднаного відхилення
        n1, n2 = len(group_pos), len(group_neg)
        pooled = np.sqrt(((n1 - 1) * group_pos.var() +
                          (n2 - 1) * group_neg.var()) / (n1 + n2 - 2))
        cohen_d = (group_pos.mean() - group_neg.mean()) / pooled if pooled else 0

        rows.append({'feature': column,
                     'mean_pos': round(float(group_pos.mean()), 2),
                     'mean_neg': round(float(group_neg.mean()), 2),
                     't_stat': round(float(t_stat), 1),
                     'p_value': float(p_value),
                     'r_pb': round(float(r_pb), 3),
                     'cohen_d': round(float(cohen_d), 3)})
    if rows:
        print(f"\n    t-критерій та величина ефекту:")
        for r in rows[:6]:
            print(f"      {r['feature']:18s} M1={r['mean_pos']:9.2f} "
                  f"M0={r['mean_neg']:9.2f} t={r['t_stat']:7.1f} "
                  f"r={r['r_pb']:+.3f} d={r['cohen_d']:+.3f}")
    return rows


def correlation_analysis(features):
    """Кореляційна матриця Пірсона для числових ознак"""
    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.nunique() > 5]
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr().round(3)


def consolidate_categories(features, key):
    """Консолідація службових значень категорій

    Для набору Telco значення «No internet service» та «No phone service»
    дублюють інформацію інших ознак, тому їх зводимо до «No». Виконується
    для обох просторів ознак, щоб порівняння було коректним.
    """
    features = features.copy()
    if key == 'telco':
        services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
        for column in services:
            features[column] = features[column].replace('No internet service',
                                                        'No')
        features['MultipleLines'] = features['MultipleLines'].replace(
            'No phone service', 'No')
    return features


def find_column(features, candidates):
    """Пошук стовпця серед можливих назв незалежно від регістру"""
    def simplify(name):
        return re.sub(r'[^a-z0-9]', '', str(name).strip().lower())

    simplified = {simplify(c): c for c in features.columns}
    for name in candidates:
        if name in features.columns:
            return name
        found = simplified.get(simplify(name))
        if found is not None:
            return found
    return None


def add_engineered_features(features, key):
    """Конструювання додаткових ознак для кожного набору окремо"""
    features = features.copy()

    if key == 'telco':
        services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
        features['NumServices'] = 0
        for column in services:
            features['NumServices'] += (features[column] == 'Yes').astype(int)

        tenure_safe = features['tenure'].replace(0, 1)
        average = np.where(features['tenure'] > 0,
                           features['TotalCharges'] / tenure_safe,
                           features['MonthlyCharges'])
        features['AvgCharge'] = average
        features['ChargeDiff'] = features['MonthlyCharges'] - average
        features['TenureGroup'] = pd.cut(features['tenure'],
                                         bins=[-1, 12, 24, 48, 200],
                                         labels=[0, 1, 2, 3]).astype(int)
        features['RiskCombo'] = (
            (features['Contract'] == 'Month-to-month') &
            (features['InternetService'] == 'Fiber optic') &
            (features['PaymentMethod'] == 'Electronic check')).astype(int)

    elif key == 'bank':
        balance = find_column(features, ['Balance', 'balance'])
        products = find_column(features, ['NumOfProducts',
                                          'products_number'])
        age = find_column(features, ['Age', 'age'])
        if balance is not None:
            features['ZeroBalance'] = (features[balance] == 0).astype(int)
            if products is not None:
                count = features[products].replace(0, 1)
                features['BalancePerProduct'] = features[balance] / count
        if age is not None:
            features['AgeGroup'] = pd.cut(features[age],
                                          bins=[0, 30, 40, 50, 100],
                                          labels=[0, 1, 2, 3]).astype(int)

    elif key == 'hr':
        worked = find_column(features, ['NumCompaniesWorked'])
        total = find_column(features, ['TotalWorkingYears'])
        income = find_column(features, ['MonthlyIncome'])
        age = find_column(features, ['Age'])
        if worked is not None and total is not None:
            companies = features[worked].replace(0, 1)
            features['YearsPerCompany'] = features[total] / companies
        if income is not None and total is not None:
            features['IncomePerYear'] = (features[income] /
                                         features[total].replace(0, 1))
        if age is not None:
            features['AgeGroup'] = pd.cut(features[age],
                                          bins=[0, 30, 40, 50, 100],
                                          labels=[0, 1, 2, 3]).astype(int)

    return features


def encode_features(features):
    """Кодування категоріальних ознак у числовий вигляд

    Бінарні ознаки з відомими значеннями кодуємо як 0 і 1, решту
    текстових ознак перетворюємо унітарним кодуванням.
    """
    features = features.copy()
    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0,
                  'Y': 1, 'N': 0, 'True': 1, 'False': 0}

    text_columns = features.select_dtypes(include=['object', 'string']).columns
    for column in text_columns:
        values = set(features[column].dropna().unique())
        if len(values) == 2 and values.issubset(binary_map.keys()):
            features[column] = features[column].map(binary_map)

    remaining = features.select_dtypes(include=['object', 'string']).columns
    features = pd.get_dummies(features, columns=list(remaining))
    return features.astype(float)


def prepare_dataset(key):
    """Повна підготовка набору: завантаження, ознаки, кодування"""
    features, y, info = load_dataset(key)
    if features is None:
        return None

    consolidated = consolidate_categories(features, key)
    base = encode_features(consolidated)
    extended = encode_features(add_engineered_features(consolidated, key))

    info['n_features_base'] = int(base.shape[1])
    info['n_features_extended'] = int(extended.shape[1])
    print(f"    ознак після кодування: базових {base.shape[1]}, "
          f"розширених {extended.shape[1]}")

    return {'key': key, 'raw': features, 'base': base, 'extended': extended,
            'y': y, 'info': info}


def split_and_scale(X, y, seed=SEED):
    """Стратифікований поділ вибірки та стандартизація числових ознак"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)

    numeric = [c for c in X.columns if X[c].nunique() > 5]
    scaler = StandardScaler()
    X_train, X_test = X_train.copy(), X_test.copy()
    if numeric:
        X_train[numeric] = scaler.fit_transform(X_train[numeric])
        X_test[numeric] = scaler.transform(X_test[numeric])
    return X_train.values, X_test.values, y_train.values, y_test.values


def class_weights(y_train):
    """Ваги класів, обернено пропорційні до їхніх частот"""
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    total = len(y_train)
    return {0: total / (2 * n_neg), 1: total / (2 * n_pos)}


def get_metrics(y_true, proba, threshold=0.5):
    """Метрики якості класифікації за заданим порогом"""
    y_pred = (proba >= threshold).astype(int)
    return {'accuracy': round(accuracy_score(y_true, y_pred), 3),
            'precision': round(precision_score(y_true, y_pred, zero_division=0), 3),
            'recall': round(recall_score(y_true, y_pred), 3),
            'f1': round(f1_score(y_true, y_pred), 3),
            'auc': round(roc_auc_score(y_true, proba), 3)}


def print_metrics_row(name, metrics):
    """Друк усіх метрик одним рядком, включно з влучністю та повнотою"""
    print(f"      {name:28s} Acc={metrics['accuracy']:.3f} "
          f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
          f"F1={metrics['f1']:.3f} AUC={metrics['auc']:.3f}")


def build_network(n_features, layers_config=(64, 32), activation='relu',
                  dropout=0.3, learning_rate=0.001):
    """Побудова багатошарового перцептрона заданої конфігурації"""
    model = Sequential()
    model.add(Input(shape=(n_features,)))
    for index, units in enumerate(layers_config):
        model.add(Dense(units, activation=activation))
        if index == 0 and dropout > 0:
            model.add(Dropout(dropout))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy')
    return model


def train_network(X_train, y_train, mode='weights', layers_config=(64, 32),
                  activation='relu', seed=SEED):
    """Навчання мережі в одному з варіантів урахування дисбалансу"""
    tf.random.set_seed(seed)
    stopper = EarlyStopping(monitor='val_loss', patience=10,
                            restore_best_weights=True)
    params = {'validation_split': 0.2, 'epochs': 120, 'batch_size': 32,
              'callbacks': [stopper], 'verbose': 0}

    if mode == 'smote':
        X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X_train, y_train)
        model = build_network(X_train.shape[1], layers_config, activation)
        history = model.fit(X_bal, y_bal, **params)
    elif mode == 'weights':
        model = build_network(X_train.shape[1], layers_config, activation)
        history = model.fit(X_train, y_train,
                            class_weight=class_weights(y_train), **params)
    else:
        model = build_network(X_train.shape[1], layers_config, activation)
        history = model.fit(X_train, y_train, **params)
    return model, history


def make_classical_model(name, mode, best_params=None):
    """Створення класичної моделі або моделі бустингу для заданого варіанта"""
    weight = 'balanced' if mode == 'weights' else None
    params = best_params or {}

    if name == 'Логістична регресія':
        return LogisticRegression(max_iter=3000, C=params.get('C', 10),
                                  class_weight=weight, random_state=SEED)
    if name == 'Випадковий ліс':
        return RandomForestClassifier(
            n_estimators=300, max_depth=params.get('max_depth', 8),
            min_samples_leaf=params.get('min_samples_leaf', 5),
            class_weight=weight, random_state=SEED, n_jobs=-1)
    if name == 'XGBoost':
        ratio = params.get('ratio', 1) if mode == 'weights' else 1
        return xgb.XGBClassifier(n_estimators=300, max_depth=4,
                                 learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=ratio,
                                 random_state=SEED, eval_metric='logloss',
                                 verbosity=0)
    if name == 'LightGBM':
        return lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                                  learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, class_weight=weight,
                                  random_state=SEED, verbose=-1)
    if name == 'CatBoost':
        weights_mode = 'Balanced' if mode == 'weights' else None
        return CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05,
                                  auto_class_weights=weights_mode,
                                  random_seed=SEED, verbose=0)
    raise ValueError(f'Невідома модель: {name}')


def train_classical(name, X_train, y_train, mode, best_params=None):
    """Навчання класичної моделі з урахуванням варіанта дисбалансу"""
    if mode == 'smote':
        X_bal, y_bal = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
        model = make_classical_model(name, 'plain', best_params)
        model.fit(X_bal, y_bal)
    else:
        params = dict(best_params or {})
        if name == 'XGBoost' and mode == 'weights':
            params['ratio'] = np.sum(y_train == 0) / np.sum(y_train == 1)
        model = make_classical_model(name, mode, params)
        model.fit(X_train, y_train)
    return model


def tune_hyperparameters(X_train, y_train):
    """Підбір гіперпараметрів класичних моделей перехресною перевіркою"""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    search = GridSearchCV(
        LogisticRegression(max_iter=3000, class_weight='balanced',
                           random_state=SEED),
        {'C': [0.01, 0.1, 1, 10]}, cv=folds, scoring='roc_auc')
    search.fit(X_train, y_train)
    best_c = search.best_params_['C']
    print(f"    Логістична регресія: C={best_c}, "
          f"ROC-AUC={search.best_score_:.3f}")

    search = GridSearchCV(
        RandomForestClassifier(n_estimators=300, class_weight='balanced',
                               random_state=SEED, n_jobs=-1),
        {'max_depth': [8, 10, 12], 'min_samples_leaf': [1, 3, 5]},
        cv=folds, scoring='roc_auc')
    search.fit(X_train, y_train)
    best_forest = search.best_params_
    print(f"    Випадковий ліс: {best_forest}, "
          f"ROC-AUC={search.best_score_:.3f}")

    return {'C': best_c}, best_forest


MODEL_NAMES = ['Логістична регресія', 'Випадковий ліс', 'XGBoost',
               'LightGBM', 'CatBoost', 'Багатошаровий перцептрон']
MODES = [('plain', 'без урахування'), ('weights', 'ваги класів'),
         ('smote', 'SMOTE')]


def run_all_models(X_train, X_test, y_train, y_test, lr_params, forest_params):
    """Навчання шести моделей у трьох варіантах урахування дисбалансу"""
    results = []
    probabilities = {}
    history_weights = None

    for mode, label in MODES:
        print(f"\n    Варіант: {label}")
        for name in MODEL_NAMES:
            if name == 'Багатошаровий перцептрон':
                model, history = train_network(X_train, y_train, mode)
                proba = model.predict(X_test, verbose=0).ravel()
                if mode == 'weights':
                    history_weights = history.history
            else:
                params = lr_params if name == 'Логістична регресія' else (
                    forest_params if name == 'Випадковий ліс' else None)
                model = train_classical(name, X_train, y_train, mode, params)
                proba = model.predict_proba(X_test)[:, 1]

            metrics = get_metrics(y_test, proba)
            row = {'model': name, 'variant': label}
            row.update(metrics)
            results.append(row)
            probabilities[(name, mode)] = proba
            print_metrics_row(name, metrics)

    return results, probabilities, history_weights


def find_best_threshold(y_test, proba):
    """Пошук порогу класифікації, що максимізує F1-міру"""
    precision, recall, thresholds = precision_recall_curve(y_test, proba)
    f1_values = 2 * precision * recall / (precision + recall + 1e-12)
    best_index = int(np.nanargmax(f1_values[:-1]))
    best_threshold = float(thresholds[best_index])

    f1_default = f1_score(y_test, (proba >= 0.5).astype(int))
    print(f"\n    Поріг 0,500: F1={f1_default:.3f}")
    print(f"    Поріг {best_threshold:.3f}: F1={f1_values[best_index]:.3f} "
          f"(після оптимізації порога)")
    return best_threshold, float(f1_values[best_index])


def show_classification_report(y_test, proba, threshold, title):
    """Друк стандартного звіту класифікації бібліотеки Scikit-learn"""
    y_pred = (proba >= threshold).astype(int)
    report = classification_report(y_test, y_pred,
                                   target_names=['Без відтоку', 'Відтік'],
                                   digits=3, zero_division=0)
    print(f"\n    Звіт класифікації ({title}, поріг {threshold:.3f}):")
    for line in report.split('\n'):
        if line.strip():
            print('      ' + line)
    return classification_report(y_test, y_pred, output_dict=True,
                                 zero_division=0)


def mcnemar_test(y_test, proba_a, proba_b):
    """Критерій Мак-Немара для порівняння двох класифікаторів"""
    correct_a = (proba_a >= 0.5).astype(int) == y_test
    correct_b = (proba_b >= 0.5).astype(int) == y_test
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    if only_a + only_b == 0:
        return 0.0, 1.0
    chi2 = (abs(only_a - only_b) - 1) ** 2 / (only_a + only_b)
    return round(float(chi2), 2), float(1 - stats.chi2.cdf(chi2, 1))


def confidence_intervals(X, y, lr_params, forest_params):
    """Довірчі інтервали ROC-AUC за перехресною перевіркою"""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    values = X.values if hasattr(X, 'values') else X
    labels = y.values if hasattr(y, 'values') else y
    results = {}

    makers = {
        'Логістична регресія': lambda: make_classical_model(
            'Логістична регресія', 'weights', lr_params),
        'Випадковий ліс': lambda: make_classical_model(
            'Випадковий ліс', 'weights', forest_params),
        'CatBoost': lambda: make_classical_model('CatBoost', 'weights'),
    }

    for name, maker in makers.items():
        scores = []
        for train_index, test_index in folds.split(values, labels):
            model = maker().fit(values[train_index], labels[train_index])
            proba = model.predict_proba(values[test_index])[:, 1]
            scores.append(roc_auc_score(labels[test_index], proba))
        mean = float(np.mean(scores))
        deviation = float(np.std(scores, ddof=1))
        half = 2.776 * deviation / np.sqrt(N_FOLDS)
        results[name] = {'mean': round(mean, 3), 'sd': round(deviation, 3),
                         'lo': round(mean - half, 3),
                         'hi': round(mean + half, 3)}
        print(f"      {name:22s} {mean:.3f} "
              f"[{mean - half:.3f}; {mean + half:.3f}]")
    return results


def check_stability(X, y, lr_params, forest_params):
    """Перевірка стійкості моделей за п'яти значень генератора"""
    seeds = list(range(SEED, SEED + N_STABILITY_RUNS))
    collected = {'Логістична регресія': [], 'Випадковий ліс': [],
                 'Багатошаровий перцептрон': []}

    for seed in seeds:
        X_train, X_test, y_train, y_test = split_and_scale(X, y, seed=seed)
        for name in collected:
            if name == 'Багатошаровий перцептрон':
                model, _ = train_network(X_train, y_train, 'weights', seed=seed)
                proba = model.predict(X_test, verbose=0).ravel()
            else:
                params = lr_params if 'регресія' in name else forest_params
                model = train_classical(name, X_train, y_train, 'weights',
                                        params)
                proba = model.predict_proba(X_test)[:, 1]
            collected[name].append(get_metrics(y_test, proba))

    summary = {}
    for name, runs in collected.items():
        auc = [r['auc'] for r in runs]
        f1 = [r['f1'] for r in runs]
        summary[name] = {'auc_mean': round(float(np.mean(auc)), 3),
                         'auc_std': round(float(np.std(auc)), 3),
                         'f1_mean': round(float(np.mean(f1)), 3),
                         'f1_std': round(float(np.std(f1)), 3),
                         'runs': N_STABILITY_RUNS}
        print(f"      {name:26s} ROC-AUC={summary[name]['auc_mean']:.3f} "
              f"± {summary[name]['auc_std']:.3f}  "
              f"F1={summary[name]['f1_mean']:.3f} "
              f"± {summary[name]['f1_std']:.3f}")
    return summary


def study_architectures(X_train, X_test, y_train, y_test):
    """Вплив архітектури мережі: від дуже малої до великої"""
    variants = [((16,), '1 шар (16)'),
                ((32,), '1 шар (32)'),
                ((64,), '1 шар (64)'),
                ((64, 32), '2 шари (64-32)'),
                ((128, 64), '2 шари (128-64)'),
                ((256, 128), '2 шари (256-128)'),
                ((128, 64, 32), '3 шари (128-64-32)')]
    results = {}
    for config, label in variants:
        model, _ = train_network(X_train, y_train, 'weights', config)
        proba = model.predict(X_test, verbose=0).ravel()
        results[label] = get_metrics(y_test, proba)
        print_metrics_row(label, results[label])
    return results


def study_activations(X_train, X_test, y_train, y_test):
    """Порівняння функцій активації прихованих шарів"""
    results = {}
    for activation, label in [('relu', 'ReLU'),
                              ('tanh', 'Гіперболічний тангенс'),
                              ('elu', 'ELU')]:
        model, _ = train_network(X_train, y_train, 'weights',
                                 activation=activation)
        proba = model.predict(X_test, verbose=0).ravel()
        results[label] = get_metrics(y_test, proba)
        print_metrics_row(label, results[label])
    return results


def tune_architecture(X_train, X_test, y_train, y_test, max_trials=5):
    """Автоматичний підбір архітектури мережі та гіперпараметрів"""
    n_features = X_train.shape[1]
    weights = class_weights(y_train)

    def build_search_space(hp):
        model = Sequential()
        model.add(Input(shape=(n_features,)))
        n_layers = hp.Int('n_layers', 1, 3)
        activation = hp.Choice('activation', ['relu', 'tanh', 'elu'])
        for index in range(n_layers):
            model.add(Dense(hp.Int(f'units_{index}', 16, 128, step=16),
                            activation=activation))
            if index == 0:
                model.add(Dropout(hp.Float('dropout', 0.0, 0.5, step=0.1)))
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer=Adam(hp.Choice('lr', [1e-2, 1e-3, 1e-4])),
                      loss='binary_crossentropy',
                      metrics=[tf.keras.metrics.AUC(name='auc')])
        return model

    results = {}
    for label, searcher in [('Випадковий пошук', kt.RandomSearch),
                            ('Баєсова оптимізація', kt.BayesianOptimization)]:
        tf.random.set_seed(SEED)
        tuner = searcher(build_search_space,
                         objective=kt.Objective('val_auc', 'max'),
                         max_trials=max_trials, seed=SEED, overwrite=True,
                         directory=os.path.join(SCRIPT_DIR, 'tuner'),
                         project_name=label.replace(' ', '_'))
        stopper = EarlyStopping(monitor='val_loss', patience=6,
                                restore_best_weights=True)
        tuner.search(X_train, y_train, validation_split=0.2, epochs=25,
                     batch_size=32, callbacks=[stopper], verbose=0,
                     class_weight=weights)

        hp = tuner.get_best_hyperparameters(1)[0]
        n_layers = hp.get('n_layers')
        model = tuner.get_best_models(1)[0]
        proba = model.predict(X_test, verbose=0).ravel()
        config = {'n_layers': n_layers,
                  'units': [hp.get(f'units_{i}') for i in range(n_layers)],
                  'activation': hp.get('activation'),
                  'dropout': round(float(hp.get('dropout')), 2),
                  'lr': hp.get('lr')}
        results[label] = {'config': config,
                          'metrics': get_metrics(y_test, proba)}
        print(f"      {label}: шарів={config['n_layers']}, "
              f"нейрони={config['units']}, активація={config['activation']}")
        print_metrics_row('  ' + label, results[label]['metrics'])

    best = max(results, key=lambda k: results[k]['metrics']['f1'])
    print(f"\n    У цьому експерименті кращий результат показав "
          f"{best.lower()}.")
    return results


def economic_effect(y_test, proba, threshold=0.5, cost=200, value=1500,
                    accept=0.35):
    """Оцінка економічного ефекту кампанії утримання"""
    matrix = confusion_matrix(y_test, (proba >= threshold).astype(int))
    tn, fp, fn, tp = matrix.ravel()

    contacted = tp + fp
    campaign_cost = contacted * cost
    saved = tp * accept
    revenue = saved * value
    profit = revenue - campaign_cost
    blanket_cost = len(y_test) * cost
    blanket_profit = (tp + fn) * accept * value - blanket_cost

    result = {'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
              'contacted': int(contacted),
              'campaign_cost': int(campaign_cost),
              'saved_clients': round(float(saved), 1),
              'revenue': int(revenue), 'profit': int(profit),
              'roi': round(profit / campaign_cost * 100, 1),
              'blanket_profit': int(blanket_profit)}
    print(f"      контактів: {contacted}, витрати: {campaign_cost} у.о.")
    print(f"      прибуток: {profit} у.о., рентабельність: {result['roi']} %")
    print(f"      без моделі: {blanket_profit} у.о.")
    return result


def plot_target_distribution(y, title, path):
    """Стовпчикова діаграма розподілу цільової змінної"""
    counts = pd.Series(y).value_counts().sort_index()
    counts.index = ['Без відтоку', 'Відтік']

    axis = counts.plot(kind='bar', color=[GREEN, RED], figsize=(5.6, 3.6),
                       width=0.55, rot=0)
    for index, value in enumerate(counts):
        axis.text(index, value + len(y) * 0.01,
                  f'{value}\n({value / len(y) * 100:.1f}%)',
                  ha='center', fontsize=10)
    axis.set_ylabel('Кількість спостережень')
    axis.set_ylim(0, counts.max() * 1.2)
    axis.set_title(f'Розподіл цільової змінної\n{title}')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_numeric_distributions(features, y, title, path):
    """Гістограми числових ознак за класами"""
    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.nunique() > 5].iloc[:, :3]
    if numeric.empty:
        return

    figure, axes = plt.subplots(1, numeric.shape[1],
                                figsize=(3.7 * numeric.shape[1], 3.2))
    if numeric.shape[1] == 1:
        axes = [axes]
    for axis, column in zip(axes, numeric.columns):
        numeric.loc[y == 0, column].plot(kind='hist', bins=25, alpha=0.7,
                                         ax=axis, color=GREEN,
                                         label='Без відтоку')
        numeric.loc[y == 1, column].plot(kind='hist', bins=25, alpha=0.7,
                                         ax=axis, color=RED, label='Відтік')
        axis.set_xlabel(column)
        axis.set_ylabel('Кількість')
    axes[0].legend(fontsize=8)
    figure.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_boxplots(features, y, title, path):
    """Діаграми розмаху числових ознак за класами"""
    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.nunique() > 5].iloc[:, :3]
    if numeric.empty:
        return

    figure, axes = plt.subplots(1, numeric.shape[1],
                                figsize=(3.4 * numeric.shape[1], 3.3))
    if numeric.shape[1] == 1:
        axes = [axes]
    for axis, column in zip(axes, numeric.columns):
        frame = pd.DataFrame({'Без відтоку': numeric.loc[y == 0, column]
                              .reset_index(drop=True),
                              'Відтік': numeric.loc[y == 1, column]
                              .reset_index(drop=True)})
        box = frame.plot(kind='box', ax=axis, patch_artist=True,
                         showfliers=False, return_type='dict')
        for patch, color in zip(box['boxes'], [GREEN, RED]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median in box['medians']:
            median.set_color('black')
        axis.set_ylabel(column)
    figure.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_correlation(correlation, title, path):
    """Теплова карта кореляційної матриці"""
    if correlation.empty:
        return
    correlation = correlation.iloc[:8, :8]
    figure, axis = plt.subplots(figsize=(5.6, 4.6))
    image = axis.imshow(correlation.values, cmap='RdYlGn', vmin=-1, vmax=1)
    names = list(correlation.columns)
    axis.set_xticks(range(len(names)))
    axis.set_yticks(range(len(names)))
    axis.set_xticklabels(names, rotation=35, ha='right', fontsize=8)
    axis.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            value = correlation.values[i, j]
            axis.text(j, i, f'{value:.2f}', ha='center', va='center',
                      fontsize=7,
                      color='white' if abs(value) > 0.6 else 'black')
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(f'Кореляція числових ознак\n{title}')
    axis.grid(False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_model_comparison(results, title, path):
    """Порівняння моделей за F1-мірою у трьох варіантах дисбалансу"""
    frame = pd.DataFrame(results)
    pivot = frame.pivot(index='model', columns='variant', values='f1')
    pivot = pivot.reindex(MODEL_NAMES)

    axis = pivot.plot(kind='barh', figsize=(8.6, 5.0), color=PALETTE,
                      width=0.75)
    axis.set_xlabel('F1-міра')
    axis.set_ylabel('')
    axis.set_xlim(0, max(0.8, pivot.max().max() * 1.15))
    axis.legend(title='Варіант', fontsize=8)
    axis.set_title(f'Порівняння моделей за F1-мірою\n{title}')
    for container in axis.containers:
        axis.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_roc_curves(y_test, probabilities, title, path):
    """ROC-криві основних моделей"""
    figure, axis = plt.subplots(figsize=(5.8, 4.6))
    selected = [('Випадковий ліс', GREEN), ('CatBoost', YELLOW),
                ('Багатошаровий перцептрон', RED)]
    for name, color in selected:
        key = (name, 'weights')
        if key not in probabilities:
            continue
        fpr, tpr, _ = roc_curve(y_test, probabilities[key])
        auc = roc_auc_score(y_test, probabilities[key])
        axis.plot(fpr, tpr, color=color, linewidth=1.9,
                  label=f'{name} (AUC={auc:.3f})')
    axis.plot([0, 1], [0, 1], 'k--', linewidth=1)
    axis.set_xlabel('Частка хибних тривог')
    axis.set_ylabel('Повнота')
    axis.legend(fontsize=8, loc='lower right')
    axis.set_title(f'ROC-криві моделей\n{title}')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_precision_recall(y_test, proba, title, path):
    """Крива залежності влучності від повноти"""
    precision, recall, _ = precision_recall_curve(y_test, proba)
    average = average_precision_score(y_test, proba)
    baseline = float(np.mean(y_test))

    figure, axis = plt.subplots(figsize=(5.6, 4.4))
    axis.plot(recall, precision, color=GREEN, linewidth=1.9,
              label=f'Найкраща модель (AP={average:.3f})')
    axis.axhline(baseline, linestyle='--', color=RED, linewidth=1.2,
                 label=f'Випадковий класифікатор ({baseline:.3f})')
    axis.set_xlabel('Повнота')
    axis.set_ylabel('Влучність')
    axis.set_ylim(0, 1.02)
    axis.legend(fontsize=8, loc='upper right')
    axis.set_title(f'Крива влучність – повнота\n{title}')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_confusion(y_test, proba, threshold, title, path):
    """Матриця помилок найкращої моделі"""
    matrix = confusion_matrix(y_test, (proba >= threshold).astype(int))
    figure, axis = plt.subplots(figsize=(4.6, 3.9))
    axis.imshow(matrix, cmap='RdYlGn')
    for i in range(2):
        for j in range(2):
            axis.text(j, i, str(matrix[i, j]), ha='center', va='center',
                      fontsize=14, color='black')
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(['Без відтоку', 'Відтік'])
    axis.set_yticklabels(['Без відтоку', 'Відтік'])
    axis.set_xlabel('Прогнозований клас')
    axis.set_ylabel('Фактичний клас')
    axis.set_title(f'Матриця помилок\n{title}')
    axis.grid(False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_feature_importance(importance, title, path):
    """Горизонтальна діаграма важливості ознак"""
    top = importance.head(12)[::-1]
    axis = top.plot(kind='barh', figsize=(7.4, 4.6), color=GREEN)
    axis.set_xlabel('Приріст ROC-AUC при перестановці ознаки')
    axis.set_ylabel('')
    axis.set_xlim(0, top.max() * 1.2)
    axis.bar_label(axis.containers[0], fmt='%.4f', fontsize=7, padding=2)
    axis.set_title(f'Важливість ознак\n{title}')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_learning_curves(history, title, path):
    """Криві навчання нейронної мережі"""
    frame = pd.DataFrame({'Навчальна вибірка': history['loss'],
                          'Валідаційна підвибірка': history['val_loss']})
    axis = frame.plot(figsize=(6.4, 3.6), color=[GREEN, RED], linewidth=1.8)
    axis.set_xlabel('Епоха')
    axis.set_ylabel('Функція втрат')
    axis.set_title(f'Криві навчання мережі\n{title}')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_cross_dataset(summary, path):
    """Порівняння якості моделей на трьох наборах даних"""
    frame = pd.DataFrame(summary).T
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for axis, column, label in [(axes[0], 'f1', 'F1-міра'),
                                (axes[1], 'auc', 'ROC-AUC')]:
        data = frame[[c for c in frame.columns if c.endswith(column)]]
        data.columns = [c.replace(f'_{column}', '') for c in data.columns]
        data.plot(kind='bar', ax=axis, color=PALETTE, width=0.75, rot=0)
        axis.set_ylabel(label)
        axis.set_ylim(0, 1.0)
        axis.set_title(label)
        axis.legend(fontsize=8)
        for container in axis.containers:
            axis.bar_label(container, fmt='%.3f', fontsize=6.5, padding=2)
    figure.suptitle('Порівняння методики на трьох наборах даних', fontsize=12)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def analyse_dataset(key, report):
    """Повний цикл аналізу одного набору даних"""
    cfg = DATASETS[key]
    print(f"\n--- Набір даних: {cfg['title']} ---")

    data = prepare_dataset(key)
    if data is None:
        return None

    folder = os.path.join(FIG_DIR, key)
    os.makedirs(folder, exist_ok=True)

    raw, y, info = data['raw'], data['y'], data['info']
    title = cfg['title']

    # Статистичний аналіз
    description = describe_numeric(raw, title)
    chi_rows = chi_square_analysis(raw, y)
    ttest_rows = ttest_analysis(raw, y)
    correlation = correlation_analysis(raw)

    # Графіки розвідувального аналізу
    plot_target_distribution(y, title, os.path.join(folder, 'target.png'))
    plot_numeric_distributions(raw, y, title,
                               os.path.join(folder, 'histograms.png'))
    plot_boxplots(raw, y, title, os.path.join(folder, 'boxplots.png'))
    plot_correlation(correlation, title,
                     os.path.join(folder, 'correlation.png'))

    # Моделювання
    X = data['extended']
    X_train, X_test, y_train, y_test = split_and_scale(X, y)
    print(f"\n    Навчальна вибірка: {len(y_train)}, "
          f"тестова: {len(y_test)}")

    print('\n    Підбір гіперпараметрів:')
    lr_params, forest_params = tune_hyperparameters(X_train, y_train)

    results, probabilities, history = run_all_models(
        X_train, X_test, y_train, y_test, lr_params, forest_params)

    best_row = max(results, key=lambda r: (r['f1'], r['recall']))
    best_key = (best_row['model'],
                dict((label, mode) for mode, label in MODES)[best_row['variant']])
    best_proba = probabilities[best_key]
    print(f"\n    Найкраща модель: {best_row['model']} "
          f"({best_row['variant']}), F1={best_row['f1']:.3f}")

    threshold, f1_tuned = find_best_threshold(y_test, best_proba)
    report_dict = show_classification_report(y_test, best_proba, threshold,
                                             best_row['model'])

    # Графіки результатів
    plot_model_comparison(results, title,
                          os.path.join(folder, 'models.png'))
    plot_roc_curves(y_test, probabilities, title,
                    os.path.join(folder, 'roc.png'))
    plot_precision_recall(y_test, best_proba, title,
                          os.path.join(folder, 'pr_curve.png'))
    plot_confusion(y_test, best_proba, threshold, title,
                   os.path.join(folder, 'confusion.png'))
    if history:
        plot_learning_curves(history, title,
                             os.path.join(folder, 'learning.png'))

    # Важливість ознак
    forest = train_classical('Випадковий ліс', X_train, y_train, 'weights',
                             forest_params)
    permutation = permutation_importance(forest, X_test, y_test, n_repeats=10,
                                         scoring='roc_auc', random_state=SEED,
                                         n_jobs=-1)
    importance = pd.Series(permutation.importances_mean, index=X.columns)
    importance = importance.sort_values(ascending=False)
    print('\n    Найважливіші ознаки:')
    for name, value in importance.head(6).items():
        print(f'      {name:32s} {value:.4f}')
    plot_feature_importance(importance, title,
                            os.path.join(folder, 'importance.png'))

    report[key] = {
        'info': info,
        'descriptive': description.to_dict() if not description.empty else {},
        'chi_square': chi_rows,
        'ttest': ttest_rows,
        'correlation': correlation.to_dict() if not correlation.empty else {},
        'results': results,
        'best_model': best_row,
        'best_threshold': round(threshold, 3),
        'f1_after_tuning': round(f1_tuned, 3),
        'classification_report': report_dict,
        'importance': {k: round(float(v), 4)
                       for k, v in importance.head(12).items()},
    }

    return {'X': X, 'y': y, 'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'probabilities': probabilities, 'best_proba': best_proba,
            'threshold': threshold, 'lr_params': lr_params,
            'forest_params': forest_params, 'results': results}


def main():
    """Основний хід дослідження за трьома наборами даних"""
    os.makedirs(FIG_DIR, exist_ok=True)
    report = {}
    prepared = {}

    print('--- Аналіз статистичних даних з використанням нейронних мереж ---')

    for key in DATASETS:
        outcome = analyse_dataset(key, report)
        if outcome is not None:
            prepared[key] = outcome

    if not prepared:
        raise SystemExit('Жодного набору даних не знайдено')

    # Порівняння наборів між собою
    summary = {}
    for key, outcome in prepared.items():
        row = {}
        for name in ['Логістична регресія', 'Випадковий ліс',
                     'Багатошаровий перцептрон']:
            found = [r for r in outcome['results']
                     if r['model'] == name and r['variant'] == 'ваги класів']
            if found:
                row[f'{name}_f1'] = found[0]['f1']
                row[f'{name}_auc'] = found[0]['auc']
        summary[DATASETS[key]['title']] = row
    if len(summary) > 1:
        plot_cross_dataset(summary, os.path.join(FIG_DIR, 'cross_dataset.png'))
        print('\n--- Порівняння наборів даних ---')
        print(pd.DataFrame(summary).T.to_string())
    report['cross_dataset'] = summary

    # Поглиблені експерименти на основному наборі
    main_key = next(k for k, v in DATASETS.items() if v['is_main'])
    if main_key in prepared:
        outcome = prepared[main_key]
        print(f"\n--- Поглиблені експерименти: {DATASETS[main_key]['title']} ---")

        print('\n  Вплив архітектури мережі:')
        architectures = study_architectures(
            outcome['X_train'], outcome['X_test'],
            outcome['y_train'], outcome['y_test'])

        print('\n  Вплив функції активації:')
        activations = study_activations(
            outcome['X_train'], outcome['X_test'],
            outcome['y_train'], outcome['y_test'])

        print('\n  Автоматичний підбір архітектури:')
        tuning = tune_architecture(outcome['X_train'], outcome['X_test'],
                                   outcome['y_train'], outcome['y_test'])

        print('\n  Критерій Мак-Немара:')
        pairs = [('Випадковий ліс', 'Багатошаровий перцептрон'),
                 ('Випадковий ліс', 'CatBoost'),
                 ('Випадковий ліс', 'XGBoost'),
                 ('CatBoost', 'Багатошаровий перцептрон')]
        mcnemar = []
        for first, second in pairs:
            key_a, key_b = (first, 'weights'), (second, 'weights')
            if key_a not in outcome['probabilities']:
                continue
            chi2, p_value = mcnemar_test(outcome['y_test'],
                                         outcome['probabilities'][key_a],
                                         outcome['probabilities'][key_b])
            verdict = 'значуща' if p_value < 0.05 else 'НЕ значуща'
            print(f'      {first} проти {second}: chi2={chi2}, '
                  f'p={p_value:.4f} -> різниця {verdict}')
            mcnemar.append({'a': first, 'b': second, 'chi2': chi2,
                            'p': p_value})

        print('\n  Довірчі інтервали ROC-AUC:')
        intervals = confidence_intervals(outcome['X'], outcome['y'],
                                         outcome['lr_params'],
                                         outcome['forest_params'])

        print(f'\n  Стійкість моделей ({N_STABILITY_RUNS} запусків):')
        stability = check_stability(outcome['X'], outcome['y'],
                                    outcome['lr_params'],
                                    outcome['forest_params'])

        print('\n  Економічний ефект кампанії утримання:')
        economics = economic_effect(outcome['y_test'], outcome['best_proba'],
                                    outcome['threshold'])

        report['architectures'] = architectures
        report['activations'] = activations
        report['auto_tuning'] = tuning
        report['mcnemar'] = mcnemar
        report['confidence_intervals'] = intervals
        report['stability'] = stability
        report['economics'] = economics

    path = os.path.join(SCRIPT_DIR, 'results.json')
    with open(path, 'w', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2, default=str)
    print(f'\nГрафіки збережено у теку {FIG_DIR}')
    print(f'Результати збережено у {path}')


if __name__ == '__main__':
    main()