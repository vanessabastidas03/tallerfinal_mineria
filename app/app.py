"""
Taller Final – Minería de Datos
Segmentación de Clientes con K-Means
Parte 7: Despliegue con Streamlit

Ejecutar con:
    streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Configuración de la página
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Segmentación de Clientes – K-Means",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Segmentación de Clientes con K-Means")
st.markdown(
    "**Taller Final – Minería de Datos** | Dataset: Mall Customers (Kaggle)"
)
st.divider()

# ─────────────────────────────────────────────
# Cargar y cachear datos
# ─────────────────────────────────────────────
@st.cache_data
def cargar_datos():
    # Ajusta la ruta si ejecutas desde otra ubicación
    try:
        df = pd.read_csv("data/Mall_Customers.csv")
    except FileNotFoundError:
        df = pd.read_csv("../data/Mall_Customers.csv")
    return df

@st.cache_resource
def entrenar_modelo(k: int):
    df = cargar_datos()
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    return kmeans, scaler, X_scaled, labels

# Perfiles de negocio (ajusta según tus centroides reales)
PERFILES = {
    0: ("Clientes Promedio",      "#3498DB"),
    1: ("Clientes de Alto Valor", "#2ECC71"),
    2: ("Clientes con Potencial", "#F39C12"),
    3: ("Clientes Ahorradores",   "#9B59B6"),
    4: ("Clientes de Bajo Valor", "#E74C3C"),
}

ESTRATEGIAS = {
    "Clientes de Alto Valor":  "💎 Programa VIP, acceso exclusivo, fidelización premium.",
    "Clientes Promedio":       "📧 Ofertas estacionales, email marketing, cross-selling.",
    "Clientes con Potencial":  "💳 Planes de financiamiento, descuentos por volumen.",
    "Clientes Ahorradores":    "🎁 Muestras gratis, campañas de valor y calidad.",
    "Clientes de Bajo Valor":  "🏷️ Cupones, promociones 2x1, productos de entrada.",
}

# ─────────────────────────────────────────────
# Sidebar – control de K
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuración del Modelo")
    k_seleccionado = st.slider(
        "Número de clusters (K)",
        min_value=2,
        max_value=10,
        value=5,
        help="Valor recomendado: K=5 según el método del codo y el coeficiente de silueta."
    )
    st.info(
        f"**K seleccionado: {k_seleccionado}**\n\n"
        "Usa el método del codo y la silueta (pestañas 1 y 2) "
        "para confirmar el valor óptimo."
    )
    st.divider()
    st.markdown("**Dataset:** Mall Customers  \n**Algoritmo:** K-Means++  \n**Variables:** Ingreso Anual, Puntaje de Gasto")

# ─────────────────────────────────────────────
# Entrenar modelo con K seleccionado
# ─────────────────────────────────────────────
df = cargar_datos()
kmeans_model, scaler_model, X_scaled, cluster_labels = entrenar_modelo(k_seleccionado)
df["Cluster"] = cluster_labels

# ─────────────────────────────────────────────
# Tabs principales
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Método del Codo",
    "🔷 Clusters Generados",
    "👤 Clasificar Nuevo Cliente",
    "📊 Resumen del Dataset"
])

# ══════════════════════════════════════════════
# TAB 1 – Método del Codo
# ══════════════════════════════════════════════
with tab1:
    st.subheader("📈 Método del Codo (Elbow Method)")
    st.markdown(
        "Calcula la **inercia (WCSS)** para distintos valores de K. "
        "El punto óptimo es donde la curva forma un 'codo'."
    )

    # Calcular WCSS
    with st.spinner("Calculando inercia para K = 1..10..."):
        wcss = []
        sil_scores = []
        k_range = range(1, 11)
        X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
        scaler_temp = StandardScaler()
        Xs = scaler_temp.fit_transform(X)

        for k in k_range:
            km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
            km.fit(Xs)
            wcss.append(km.inertia_)
            if k >= 2:
                labels_tmp = km.predict(Xs)
                sil_scores.append(silhouette_score(Xs, labels_tmp))

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(list(k_range), wcss, "bo-", linewidth=2, markersize=7, color="steelblue")
        ax.axvline(x=k_seleccionado, color="red", linestyle="--", linewidth=1.5,
                   label=f"K={k_seleccionado} seleccionado")
        ax.set_title("Método del Codo", fontsize=13)
        ax.set_xlabel("Número de Clusters (K)")
        ax.set_ylabel("WCSS (Inercia)")
        ax.set_xticks(list(k_range))
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(list(range(2, 11)), sil_scores, "go-", linewidth=2, markersize=7, color="mediumseagreen")
        if k_seleccionado >= 2:
            ax2.axvline(x=k_seleccionado, color="red", linestyle="--", linewidth=1.5,
                        label=f"K={k_seleccionado} seleccionado")
        ax2.set_title("Coeficiente de Silueta", fontsize=13)
        ax2.set_xlabel("Número de Clusters (K)")
        ax2.set_ylabel("Score de Silueta")
        ax2.set_xticks(list(range(2, 11)))
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)
        plt.close()

    # Tabla de métricas
    st.subheader("Tabla de métricas")
    metricas_df = pd.DataFrame({
        "K": list(k_range),
        "WCSS (Inercia)": [round(w, 2) for w in wcss],
        "Coef. Silueta": ["N/A"] + [round(s, 4) for s in sil_scores]
    })
    st.dataframe(metricas_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 2 – Clusters Generados
# ══════════════════════════════════════════════
with tab2:
    st.subheader(f"🔷 Clusters Generados (K = {k_seleccionado})")

    colores_clusters = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
                        "#DDA0DD", "#98FB98", "#F0E68C", "#87CEEB", "#FFB6C1"]

    fig3, ax3 = plt.subplots(figsize=(9, 6))

    for i in range(k_seleccionado):
        mask = df["Cluster"] == i
        ax3.scatter(
            df.loc[mask, "Annual Income (k$)"],
            df.loc[mask, "Spending Score (1-100)"],
            s=80, c=colores_clusters[i], alpha=0.8,
            edgecolors="white", linewidth=0.5,
            label=PERFILES.get(i, (f"Cluster {i}", "#999"))[0] if k_seleccionado == 5
            else f"Cluster {i}"
        )

    # Centroides en escala original
    centroides_orig = scaler_model.inverse_transform(kmeans_model.cluster_centers_)
    ax3.scatter(centroides_orig[:, 0], centroides_orig[:, 1],
                s=200, c="black", marker="X", zorder=5, label="Centroides")

    ax3.set_title(f"Segmentación de Clientes – K={k_seleccionado}", fontsize=14)
    ax3.set_xlabel("Ingreso Anual (k$)", fontsize=12)
    ax3.set_ylabel("Puntaje de Gasto (1-100)", fontsize=12)
    ax3.legend(loc="upper left")
    ax3.grid(True, alpha=0.2)
    st.pyplot(fig3)
    plt.close()

    # Estadísticas por cluster
    st.subheader("Perfil promedio por cluster")
    resumen = df.groupby("Cluster")[
        ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    ].agg(["mean", "count"]).round(2)
    resumen.columns = [" – ".join(c) for c in resumen.columns]
    st.dataframe(resumen, use_container_width=True)

    # Distribución
    st.subheader("Distribución de clientes por cluster")
    dist = df["Cluster"].value_counts().sort_index().reset_index()
    dist.columns = ["Cluster", "Cantidad de Clientes"]
    if k_seleccionado == 5:
        dist["Perfil"] = dist["Cluster"].map({k: v[0] for k, v in PERFILES.items()})
    st.dataframe(dist, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 3 – Clasificar Nuevo Cliente
# ══════════════════════════════════════════════
with tab3:
    st.subheader("👤 Clasificar un Nuevo Cliente")
    st.markdown(
        "Ingresa los datos del cliente y el modelo lo asignará automáticamente "
        "al cluster más cercano."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        edad = st.number_input("Edad", min_value=18, max_value=80, value=35, step=1)
        ingreso = st.number_input(
            "Ingreso Anual (k$)", min_value=1, max_value=200, value=60, step=1
        )
    with col_b:
        gasto = st.number_input(
            "Puntaje de Gasto (1-100)", min_value=1, max_value=100, value=50, step=1
        )
        genero = st.selectbox("Género", ["Male", "Female"])

    if st.button("🔍 Clasificar Cliente", type="primary"):
        nuevo_cliente = np.array([[ingreso, gasto]])
        nuevo_scaled = scaler_model.transform(nuevo_cliente)
        cluster_predicho = kmeans_model.predict(nuevo_scaled)[0]

        # Perfil y color
        if k_seleccionado == 5 and cluster_predicho in PERFILES:
            perfil_nombre, perfil_color = PERFILES[cluster_predicho]
            estrategia = ESTRATEGIAS.get(perfil_nombre, "Consulta los perfiles del modelo.")
        else:
            perfil_nombre = f"Cluster {cluster_predicho}"
            perfil_color = colores_clusters[cluster_predicho % len(colores_clusters)]
            estrategia = "Ajusta K=5 en el sidebar para ver el perfil de negocio."

        # Resultado
        st.success(f"✅ El cliente fue asignado al **{perfil_nombre}** (Cluster {cluster_predicho})")

        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.markdown("### 📋 Datos del Cliente")
            st.markdown(f"""
| Campo | Valor |
|-------|-------|
| Edad | {edad} años |
| Ingreso Anual | {ingreso} k$ |
| Puntaje de Gasto | {gasto}/100 |
| Género | {genero} |
| **Cluster** | **{cluster_predicho}** |
| **Perfil** | **{perfil_nombre}** |
            """)

        with col_res2:
            st.markdown("### 🎯 Estrategia Recomendada")
            st.info(estrategia)

        # Mostrar posición del cliente en el gráfico
        st.subheader("📍 Posición del cliente en el mapa de clusters")
        fig4, ax4 = plt.subplots(figsize=(8, 5))

        for i in range(k_seleccionado):
            mask = df["Cluster"] == i
            ax4.scatter(
                df.loc[mask, "Annual Income (k$)"],
                df.loc[mask, "Spending Score (1-100)"],
                s=60, c=colores_clusters[i], alpha=0.5,
                edgecolors="white", linewidth=0.4
            )

        # Resaltar nuevo cliente
        ax4.scatter(ingreso, gasto, s=350, c="black", marker="*",
                    zorder=10, label="Nuevo Cliente")
        ax4.annotate(
            f" ← Tu cliente\n   ({perfil_nombre})",
            xy=(ingreso, gasto), fontsize=9,
            xytext=(ingreso + 3, gasto + 3)
        )

        ax4.set_title("Mapa de Clusters – Posición del Nuevo Cliente", fontsize=13)
        ax4.set_xlabel("Ingreso Anual (k$)")
        ax4.set_ylabel("Puntaje de Gasto (1-100)")
        ax4.legend()
        ax4.grid(True, alpha=0.2)
        st.pyplot(fig4)
        plt.close()

# ══════════════════════════════════════════════
# TAB 4 – Resumen del Dataset
# ══════════════════════════════════════════════
with tab4:
    st.subheader("📊 Resumen del Dataset")
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Total de Clientes", len(df))
    col_m2.metric("Clusters Generados", k_seleccionado)
    col_m3.metric("Variables Utilizadas", "Income & Spending Score")

    st.subheader("Primeras filas del dataset")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    st.subheader("Estadísticas Descriptivas")
    st.dataframe(
        df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].describe().round(2),
        use_container_width=True
    )

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "Taller Final – Minería de Datos | Segmentación de Clientes con K-Means | "
    "Dataset: Mall Customers (Kaggle) | Desarrollado con Streamlit"
)