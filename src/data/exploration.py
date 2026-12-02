import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def check_missing_values(df):
    nombre_manq = df.isnull().sum()
    pourcentage = (nombre_manq / len(df)) * 100
    result = pd.DataFrame({
        "Nombre de valeurs manquantes": nombre_manq,
        "Pourcentage (%)": pourcentage
    })
    print("Valeurs manquantes:")
    print(result)


def check_duplicates(df):
    nombre_duplicate = df.duplicated().sum()
    print(f"Nombre de lignes dupliquees: {nombre_duplicate}")


def plot_class_distribution(df):
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="label")
    plt.title("Distribution des classes AG News")
    plt.xlabel("Classes")
    plt.ylabel("Nombre d'articles")
    plt.show()