# algoritmo de no supervisado
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 3. Comprensión y carga de los datos
df = pd.read_csv("clientes.csv")
print("Primeras filas del dataset:")
print(df.head())

print("\nInformación del dataset:")
print(df.info())

# 4. Preparación de datos
# Seleccionamos las variables relevantes
X = df[["Ingresos_Anuales", "Puntuacion_Gasto"]]

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Modelado (K-Means + Método del Codo)
wcss = []
for i in range(2, 11):  # desde 2 hasta 10 clusters
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(2, 11), wcss, marker='o')
plt.title("Método del Codo")
plt.xlabel("Número de clusters")
plt.ylabel("WCSS")
plt.show()

# 6. Aplicar K-Means con el número óptimo de clusters
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)


print("\nClientes con su cluster asignado:")
print(df)

# 7. Evaluación de la calidad del clustering
silhouette = silhouette_score(X_scaled, df["Cluster"])
print(f"\nSilhouette Score del modelo: {silhouette:.3f} (más cercano a 1 es mejor)")

# 8. Visualización de clusters
plt.figure(figsize=(8,6))
sns.scatterplot(
    x="Ingresos_Anuales", 
    y="Puntuacion_Gasto", 
    hue="Cluster", 
    data=df, 
    palette="deep", 
    s=100
)
plt.title("Segmentación de Clientes (K-Means)")
plt.show()


#crear modelos y feactures pkl
import joblib
joblib.dump(kmeans, 'kmeans_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Modelos guardados como 'kmeans_model.pkl' y 'scaler.pkl'")