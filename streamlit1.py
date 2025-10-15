#%% Import des librairies
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas_profiling import ProfileReport
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

#%% Charger les données
df = pd.read_csv("Expresso_churn_dataset.csv")

df = df[:10000]
#%%shape
print(df.shape)

print("Avant nettoyage :", df['CHURN'].value_counts())
#%% Affichage initial
print(df.shape)
print(df.head())
print(df.info())
print(df.describe())
print("Valeurs manquantes par colonne:\n", df.isnull().sum())
print("Valeurs dupliquées:\n", df.duplicated().sum())

#%% Profilage exploratoire
#profile = ProfileReport(df, title="Expresso Churn Dataset Report", explorative=True)
#profile.to_file("expresso_churn_report.html")

#%% Nettoyage des données
# Supprimer les lignes avec NaN sur des colonnes importantes
df = df.dropna(subset=['TENURE', 'MONTANT', 'REVENUE', 'REGULARITY', 'CHURN'])

# Remplacer les NaN numériques par la médiane
num_cols = df.select_dtypes(include=np.number).columns.drop('CHURN')
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Remplacer les NaN catégoriques par "Unknown"
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    df[col].fillna('Unknown', inplace=True)

# Supprimer les doublons
df = df.drop_duplicates()

#%% Suppression des outliers par IQR
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]

#%% Encodage des variables catégoriques
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
#%% Séparation des features et de la target
X = df.drop(['user_id', 'CHURN'], axis=1)
y = df['CHURN']

#%%
print(df.shape)
print(df.duplicated())
#%% Split des données et entraînement du modèle
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(
    n_estimators=50,        # moitié moins d’arbres
    max_depth=10,           # limite la profondeur
    min_samples_split=10,   # évite les petits noeuds
    random_state=42
)
model.fit(X_train, y_train)

#%% Évaluation du modèle
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


#%% Sauvegarde du modèle
joblib.dump(model, "churn_model.pkl")

print(df['CHURN'].nunique())
print(df.head(5))
print("Après nettoyage :", df['CHURN'].value_counts())

#%%
import os
print(os.path.getsize("churn_model.pkl") / 1024**2, "MB")