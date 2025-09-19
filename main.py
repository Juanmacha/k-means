#crear fastapi de un modelo no supervisado con pkl ya creados

import pandas as pd
from fastapi import FastAPI
import joblib
import numpy as np
import uvicorn
from pydantic import BaseModel
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

#dame los pip install de todas estas librerias
#pip install pandas fastapi joblib numpy uvicorn pydantic matplotlib seaborn scikit-learn

app = FastAPI()
# Cargar el modelo y el scaler
kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')
print("Modelos cargados correctamente.")

#ClienteID,Edad,Ingresos_Anuales,Puntuacion_Gasto
class Cliente(BaseModel):
    Edad: int
    Ingresos_Anuales: float
    Puntuacion_Gasto: int
    #añadir mas variables si es necesario

@app.get("/")
def read_root():
    return {"message": "API de Segmentación de Clientes con K-Means"}

@app.post("/predecir/")
def predecir_cluster(cliente: Cliente):
    # Convertir los datos del cliente a un DataFrame
    data = pd.DataFrame([cliente.dict()])
    
    # Seleccionar y escalar las características relevantes
    X = data[["Ingresos_Anuales", "Puntuacion_Gasto"]]
    X_scaled = scaler.transform(X)
    
    # Predecir el cluster
    cluster = kmeans.predict(X_scaled)

    # que me diga de que cluster es y que trata ese cluster
    cluster_info = {
        0: "Cluster 0: Clientes con ingresos bajos y puntuación de gasto baja.",
        1: "Cluster 1: Clientes con ingresos medios y puntuación de gasto media.",
        2: "Cluster 2: Clientes con ingresos altos y puntuación de gasto alta."
    }
    return {
        "cluster": int(cluster[0]),
        "descripcion": cluster_info.get(int(cluster[0]), "Cluster desconocido")
    }
if __name__ == "__main__":
    uvicorn.run(app, host="", port=8000)
# --- IGNORE ---

# ejemplo de datos para probar en postman
# {
#     "Edad": 30,
#     "Ingresos_Anuales": 60000,
#     "Puntuacion_Gasto": 50
# }


# pandas
# fastapi
# joblib
# numpy
# uvicorn
# pydantic
# matplotlib
# seaborn
# scikit-learn
