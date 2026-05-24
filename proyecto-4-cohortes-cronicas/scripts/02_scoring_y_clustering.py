"""
Scoring de riesgo clinico y clustering K-Means para cohortes cronicas.
Segmenta pacientes con HTA y DM2 por nivel de riesgo de hospitalizacion
en UCI (Alta Complejidad) usando dos enfoques complementarios:
  1. Score clinico basado en reglas (interpretable para medicos)
  2. Clustering K-Means (descubrimiento de patrones no supervisado)
Basado en el Modelo Integral de Atencion en Salud (MIAS) - MinSalud Colombia.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "cohorte_cronicos.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

C_VERDE  = "#27ae60"
C_AMARI  = "#f39c12"
C_NARAN  = "#e67e22"
C_ROJO   = "#e74c3c"
C_AZUL   = "#1a5276"
C_AZUL2  = "#2e86c1"
C_FONDO  = "#f8f9fa"

COLORES_RIESGO = {
    "Bajo":     C_VERDE,
    "Moderado": C_AMARI,
    "Alto":     C_NARAN,
    "Critico":  C_ROJO,
}

VARIABLES_CLINICAS = [
    "hba1c", "presion_sistolica", "creatinina", "imc",
    "glucosa_ayunas", "colesterol_ldl", "dias_sin_cita",
    "dias_sin_laboratorio", "adherencia_pct",
]

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({"figure.dpi": 150, "figure.facecolor": C_FONDO,
                     "axes.facecolor": "white"})


# ── 1. Score clinico basado en reglas ─────────────────────────────────────────

REGLAS_SCORE = [
    # (variable, condicion_lambda, puntos, descripcion)
    ("hba1c",                lambda x: x > 9.0,   3, "HbA1c > 9% (DM descontrolada)"),
    ("hba1c",                lambda x: x > 7.5,   1, "HbA1c 7.5-9% (DM suboptima)"),
    ("presion_sistolica",    lambda x: x > 160,   3, "PAS > 160 mmHg (HTA grave)"),
    ("presion_sistolica",    lambda x: x > 140,   1, "PAS 140-160 mmHg (HTA moderada)"),
    ("creatinina",           lambda x: x > 2.0,   3, "Creatinina > 2.0 (ERC avanzada)"),
    ("creatinina",           lambda x: x > 1.3,   1, "Creatinina 1.3-2.0 (ERC inicial)"),
    ("imc",                  lambda x: x >= 35,   2, "IMC >= 35 (Obesidad grado II-III)"),
    ("dias_sin_cita",        lambda x: x > 180,   3, "Sin cita > 180 dias (perdido)"),
    ("dias_sin_cita",        lambda x: x > 90,    1, "Sin cita 90-180 dias (en riesgo)"),
    ("dias_sin_laboratorio", lambda x: x > 270,   2, "Sin laboratorios > 9 meses"),
    ("hospitalizaciones_1a", lambda x: x >= 2,    3, "2+ hospitalizaciones en el anio"),
    ("hospitalizaciones_1a", lambda x: x == 1,    1, "1 hospitalizacion en el anio"),
    ("adherencia_pct",       lambda x: x < 50,    3, "Adherencia < 50% (critica)"),
    ("adherencia_pct",       lambda x: x < 70,    1, "Adherencia 50-70% (baja)"),
    ("fuma",                 lambda x: x == 1,    2, "Fumador activo"),
    ("edad",                 lambda x: x >= 70,   1, "Edad >= 70 anos"),
    ("tiene_erc",            lambda x: x == 1,    1, "ERC diagnosticada"),
    ("n_medicamentos",       lambda x: x >= 5,    1, "Polifarmacia (5+ medicamentos)"),
]

def clasificar_por_score(score):
    if score >= 10: return "Critico"
    if score >= 6:  return "Alto"
    if score >= 3:  return "Moderado"
    return "Bajo"

def costo_hospitalizacion_uci():
    """Costo promedio estimado de una hospitalizacion en UCI (COP)."""
    return 12_500_000

def calcular_score(df):
    df = df.copy()
    df["score_riesgo"] = 0
    df["factores_detectados"] = ""

    for var, condicion, puntos, desc in REGLAS_SCORE:
        if var in df.columns:
            mask = df[var].apply(condicion)
            df.loc[mask, "score_riesgo"] += puntos
            df.loc[mask, "factores_detectados"] += desc + " | "

    df["nivel_riesgo_score"] = df["score_riesgo"].apply(clasificar_por_score)

    orden = ["Bajo", "Moderado", "Alto", "Critico"]
    df["nivel_riesgo_score"] = pd.Categorical(df["nivel_riesgo_score"], categories=orden, ordered=True)
    return df


# ── 2. Clustering K-Means ─────────────────────────────────────────────────────

def aplicar_kmeans(df, k=4):
    X = df[VARIABLES_CLINICAS].fillna(df[VARIABLES_CLINICAS].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=15)
    labels = kmeans.fit_predict(X_scaled)
    sil    = silhouette_score(X_scaled, labels)

    # Mapear clusters a niveles de riesgo por presion sistolica media
    medias = (pd.DataFrame(X_scaled, columns=VARIABLES_CLINICAS)
                .assign(cluster=labels)
                .groupby("cluster")["presion_sistolica"]
                .mean()
                .sort_values())
    mapa_cluster = {
        medias.index[0]: "Bajo",
        medias.index[1]: "Moderado",
        medias.index[2]: "Alto",
        medias.index[3]: "Critico",
    }
    df = df.copy()
    df["cluster_kmeans"]      = labels
    df["nivel_cluster_label"] = df["cluster_kmeans"].map(mapa_cluster)

    # PCA para visualizacion 2D
    pca   = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df["pca_1"] = X_pca[:, 0]
    df["pca_2"] = X_pca[:, 1]

    print(f"  Silhouette Score (K=4): {sil:.3f}  (1.0=perfecto, >0.3=aceptable)")
    return df, sil


# ── GRAFICOS ──────────────────────────────────────────────────────────────────

def grafico_distribucion_riesgo(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("Distribucion de Riesgo en la Cohorte de Cronicos",
                 fontsize=14, fontweight="bold", color=C_AZUL)

    orden = ["Bajo", "Moderado", "Alto", "Critico"]
    colores = [COLORES_RIESGO[n] for n in orden]

    # 1. Conteo por nivel (score)
    cnt = df["nivel_riesgo_score"].value_counts().reindex(orden)
    bars = axes[0].bar(orden, cnt.values, color=colores, edgecolor="white", width=0.6)
    axes[0].set_title("Pacientes por Nivel de Riesgo\n(Score Clinico)", fontweight="bold")
    axes[0].set_ylabel("Numero de pacientes")
    for bar, val in zip(bars, cnt.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                     f"{val:,}\n({val/len(df):.1%})", ha="center", fontsize=9, fontweight="bold")

    # 2. Distribucion de scores
    axes[1].hist(df["score_riesgo"], bins=range(0, 22), color=C_AZUL2,
                 edgecolor="white", alpha=0.85)
    axes[1].axvline(3,  color=C_VERDE,  linestyle="--", linewidth=2, label="Bajo / Moderado (3)")
    axes[1].axvline(6,  color=C_AMARI,  linestyle="--", linewidth=2, label="Moderado / Alto (6)")
    axes[1].axvline(10, color=C_ROJO,   linestyle="--", linewidth=2, label="Alto / Critico (10)")
    axes[1].set_xlabel("Score de riesgo clinico")
    axes[1].set_ylabel("Numero de pacientes")
    axes[1].set_title("Histograma del Score de Riesgo", fontweight="bold")
    axes[1].legend(fontsize=8)

    # 3. Distribucion por regimen
    cross = pd.crosstab(df["regimen"], df["nivel_riesgo_score"])
    cross = cross.reindex(columns=[c for c in orden if c in cross.columns])
    cross_pct = cross.div(cross.sum(axis=1), axis=0) * 100
    cross_pct.plot(kind="bar", ax=axes[2], color=colores[:cross_pct.shape[1]],
                   edgecolor="white", width=0.6)
    axes[2].set_title("Distribucion de Riesgo por Regimen", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("% de pacientes en el regimen")
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(title="Nivel de riesgo", fontsize=8)
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_distribucion_riesgo.png"), bbox_inches="tight")
    plt.close()
    print("  [OK] 01_distribucion_riesgo.png")


def grafico_perfil_clinico(df):
    vars_display = {
        "hba1c":             ("HbA1c (%)",           6, 13),
        "presion_sistolica": ("Presion Sistolica",    100, 200),
        "creatinina":        ("Creatinina (mg/dL)",   0.5, 3.5),
        "imc":               ("IMC (kg/m2)",          18, 48),
        "glucosa_ayunas":    ("Glucosa Ayunas",       70, 380),
        "adherencia_pct":    ("Adherencia (%)",       0, 100),
        "dias_sin_cita":     ("Dias sin cita",        0, 420),
    }

    orden = ["Bajo", "Moderado", "Alto", "Critico"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    fig.suptitle("Perfil Clinico por Nivel de Riesgo — Comparativa de Variables Clave",
                 fontsize=14, fontweight="bold", color=C_AZUL, y=1.01)
    axes_flat = axes.flatten()

    for i, (var, (label, vmin, vmax)) in enumerate(vars_display.items()):
        ax = axes_flat[i]
        data_plot = [df[df["nivel_riesgo_score"] == n][var].dropna() for n in orden]
        bp = ax.boxplot(data_plot, patch_artist=True, notch=False,
                        medianprops=dict(color="white", linewidth=2.5),
                        whiskerprops=dict(linewidth=1.2),
                        capprops=dict(linewidth=1.2),
                        flierprops=dict(marker="o", markersize=2, alpha=0.3))
        for patch, nivel in zip(bp["boxes"], orden):
            patch.set_facecolor(COLORES_RIESGO[nivel])
            patch.set_alpha(0.85)
        ax.set_xticklabels(orden, fontsize=8)
        ax.set_title(label, fontweight="bold", fontsize=10)
        ax.set_ylim(vmin, vmax)

    # Ultimo panel: comparativa de hospitalizaciones
    ax_hosp = axes_flat[7]
    hosp_media = df.groupby("nivel_riesgo_score")["hospitalizaciones_1a"].mean().reindex(orden)
    bars = ax_hosp.bar(orden, hosp_media.values,
                       color=[COLORES_RIESGO[n] for n in orden], edgecolor="white")
    ax_hosp.set_title("Hospitalizaciones Promedio\npor Nivel (ultimo ano)", fontweight="bold", fontsize=10)
    ax_hosp.set_ylabel("Promedio por paciente")
    for bar, val in zip(bars, hosp_media.values):
        ax_hosp.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{val:.2f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_perfil_clinico_por_riesgo.png"), bbox_inches="tight")
    plt.close()
    print("  [OK] 02_perfil_clinico_por_riesgo.png")


def grafico_clustering_pca(df):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle("Segmentacion K-Means (k=4) — Visualizacion en 2 Componentes Principales",
                 fontsize=13, fontweight="bold", color=C_AZUL)

    etiquetas = ["Bajo", "Moderado", "Alto", "Critico"]
    colores_lista = [C_VERDE, C_AMARI, C_NARAN, C_ROJO]

    for nivel, color in zip(etiquetas, colores_lista):
        subset = df[df["nivel_cluster_label"] == nivel]
        axes[0].scatter(subset["pca_1"], subset["pca_2"],
                        c=color, alpha=0.35, s=12, label=nivel)
    axes[0].set_xlabel("Componente Principal 1")
    axes[0].set_ylabel("Componente Principal 2")
    axes[0].set_title("Clusters en Espacio PCA\n(cada punto = 1 paciente)", fontweight="bold")
    axes[0].legend(title="Nivel de riesgo", fontsize=9)

    # Comparativa score clinico vs cluster
    cross = pd.crosstab(
        df["nivel_riesgo_score"],
        df["nivel_cluster_label"]
    ).reindex(index=etiquetas, columns=etiquetas, fill_value=0)
    sns.heatmap(cross, annot=True, fmt="d", cmap="Blues",
                ax=axes[1], cbar_kws={"label": "Num. pacientes"},
                linewidths=0.5)
    axes[1].set_xlabel("Cluster K-Means")
    axes[1].set_ylabel("Score Clinico")
    axes[1].set_title("Concordancia: Score Clinico vs K-Means\n(diagonal = coincidencia perfecta)",
                      fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_clustering_kmeans.png"), bbox_inches="tight")
    plt.close()
    print("  [OK] 03_clustering_kmeans.png")


def grafico_roi_intervencion(df):
    """Estimacion del ROI de intervenciones preventivas por nivel de riesgo."""
    costo_uci  = 12_500_000
    prob_hosp  = {"Bajo": 0.03, "Moderado": 0.10, "Alto": 0.25, "Critico": 0.55}
    costo_int  = {"Bajo": 45_000, "Moderado": 120_000, "Alto": 280_000, "Critico": 550_000}
    efect_int  = {"Bajo": 0.40, "Moderado": 0.50, "Alto": 0.55, "Critico": 0.45}

    orden  = ["Bajo", "Moderado", "Alto", "Critico"]
    colores = [COLORES_RIESGO[n] for n in orden]
    n_pacs = df["nivel_riesgo_score"].value_counts().reindex(orden)

    costo_sin  = [n_pacs[n] * prob_hosp[n] * costo_uci         for n in orden]
    costo_con  = [n_pacs[n] * prob_hosp[n] * (1 - efect_int[n]) * costo_uci
                  + n_pacs[n] * costo_int[n]                   for n in orden]
    ahorro     = [cs - cc for cs, cc in zip(costo_sin, costo_con)]
    roi        = [(a / (n_pacs[n] * costo_int[n])) * 100
                  for a, n in zip(ahorro, orden)]

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle("Analisis de Impacto Economico — Programa de Gestion del Riesgo",
                 fontsize=13, fontweight="bold", color=C_AZUL)

    x = np.arange(len(orden))
    ancho = 0.35
    b1 = axes[0].bar(x - ancho/2, [c/1e9 for c in costo_sin],
                     ancho, label="Sin intervencion", color=[c + "aa" for c in colores],
                     edgecolor="white")
    b2 = axes[0].bar(x + ancho/2, [c/1e9 for c in costo_con],
                     ancho, label="Con intervencion", color=colores, edgecolor="white")
    axes[0].set_xticks(x); axes[0].set_xticklabels(orden)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.1f}B"))
    axes[0].set_title("Costo Total Proyectado por Segmento\n(sin vs con programa preventivo)",
                      fontweight="bold")
    axes[0].set_ylabel("COP (miles de millones)")
    axes[0].legend(fontsize=9)
    for bar, a in zip(b2, ahorro):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.005,
                     f"Ahorro\n${a/1e6:.0f}M", ha="center", fontsize=8,
                     color=C_AZUL, fontweight="bold")

    # ROI por segmento
    bar_roi = axes[1].bar(orden, roi, color=colores, edgecolor="white", width=0.5)
    axes[1].axhline(100, color="gray", linestyle="--", linewidth=1.5,
                    label="ROI = 100% (punto de equilibrio)")
    axes[1].set_title("ROI de la Intervencion Preventiva\npor Segmento de Riesgo",
                      fontweight="bold")
    axes[1].set_ylabel("Retorno sobre la inversion (%)")
    axes[1].legend(fontsize=9)
    for bar, val in zip(bar_roi, roi):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 5,
                     f"{val:.0f}%", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_roi_intervencion.png"), bbox_inches="tight")
    plt.close()
    print("  [OK] 04_roi_intervencion.png")
    return dict(zip(orden, ahorro))


def grafico_factores_top(df):
    """Top factores de riesgo detectados en pacientes Critico y Alto."""
    criticos = df[df["nivel_riesgo_score"].isin(["Critico", "Alto"])]
    all_factores = []
    for _, row in criticos.iterrows():
        if pd.notna(row["factores_detectados"]) and row["factores_detectados"]:
            for f in str(row["factores_detectados"]).split(" | "):
                f = f.strip()
                if f:
                    all_factores.append(f)

    if not all_factores:
        return

    top = (pd.Series(all_factores)
             .value_counts()
             .head(10)
             .sort_values())

    fig, ax = plt.subplots(figsize=(12, 6))
    colores = [C_ROJO if i >= len(top)-3 else C_NARAN if i >= len(top)-6 else C_AMARI
               for i in range(len(top))]
    bars = ax.barh(top.index, top.values, color=colores, edgecolor="white", height=0.65)
    ax.set_xlabel("Pacientes con este factor (Alto + Critico)")
    ax.set_title("Top 10 Factores de Riesgo Detectados\nen Pacientes de Alto y Critico Riesgo",
                 fontweight="bold", fontsize=12)
    for bar, val in zip(bars, top.values):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2,
                f"{val:,}", va="center", fontsize=9)
    ax.set_xlim(0, top.max() * 1.12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_top_factores_riesgo.png"), bbox_inches="tight")
    plt.close()
    print("  [OK] 05_top_factores_riesgo.png")


def generar_reporte(df, sil, ahorros):
    orden = ["Bajo", "Moderado", "Alto", "Critico"]
    cnt   = df["nivel_riesgo_score"].value_counts().reindex(orden)
    total_ahorro = sum(ahorros.values())

    lineas = [
        "=" * 65,
        "  REPORTE EJECUTIVO — GESTION DEL RIESGO COHORTES CRONICAS",
        "  EPS Demo | HTA + DM2 | Periodo analizado: 2023-2024",
        "=" * 65,
        "",
        "1. DISTRIBUCION DE RIESGO EN LA COHORTE",
        "-" * 50,
    ]
    for nivel in orden:
        n = cnt[nivel]
        lineas.append(f"   {nivel:<12}: {n:>5,} pacientes ({n/len(df):.1%})")

    criticos = cnt["Critico"]
    lineas += [
        "",
        "2. ALERTAS CRITICAS",
        "-" * 50,
        f"   {criticos:,} pacientes en nivel CRITICO requieren",
        "   intervencion INMEDIATA del programa de gestion del riesgo.",
        f"   HbA1c promedio (Critico): {df[df['nivel_riesgo_score']=='Critico']['hba1c'].mean():.1f}%",
        f"   Dias sin cita (Critico):  {df[df['nivel_riesgo_score']=='Critico']['dias_sin_cita'].mean():.0f} dias",
        "",
        "3. VALIDACION DEL CLUSTERING K-MEANS",
        "-" * 50,
        f"   Silhouette Score: {sil:.3f}  (>0.30 = segmentacion aceptable)",
        "",
        "4. IMPACTO ECONOMICO PROYECTADO",
        "-" * 50,
        f"   Ahorro total estimado con programa preventivo:",
        f"   ${total_ahorro/1e9:.2f} miles de millones de COP",
        f"   Segmento de mayor ROI: Alto Riesgo",
        "",
        "5. INTERVENCIONES RECOMENDADAS POR NIVEL",
        "-" * 50,
        "   Bajo:     Consulta anual + educacion paciente",
        "   Moderado: Consulta semestral + revision medicamentos",
        "   Alto:     Llamada mensual de enfermeria + ajuste terapeutico",
        "   Critico:  Gestion activa de caso + alerta UCI + interconsulta",
        "",
        "=" * 65,
        "   Datos 100% sinteticos — portafolio educativo — Ley 1581/2012",
        "=" * 65,
    ]

    ruta = os.path.join(OUTPUT_DIR, "reporte_cohortes.txt")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))
    print(f"  [OK] reporte_cohortes.txt")
    print("\n" + "\n".join(lineas))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  GESTION DEL RIESGO — COHORTES CRONICAS (HTA + DM2)")
    print("=" * 55)

    print("\n[1] Cargando datos...")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    print(f"  {len(df):,} pacientes cargados")

    print("\n[2] Aplicando score clinico (MIAS)...")
    df = calcular_score(df)
    dist = df["nivel_riesgo_score"].value_counts()
    for nivel, n in dist.items():
        print(f"  {nivel}: {n:,} ({n/len(df):.1%})")

    print("\n[3] Aplicando clustering K-Means (k=4)...")
    df, sil = aplicar_kmeans(df)

    print("\n[4] Generando graficos:")
    grafico_distribucion_riesgo(df)
    grafico_perfil_clinico(df)
    grafico_clustering_pca(df)
    ahorros = grafico_roi_intervencion(df)
    grafico_factores_top(df)

    print("\n[5] Reporte ejecutivo:")
    generar_reporte(df, sil, ahorros)

    # Guardar dataset enriquecido
    ruta_out = os.path.join(OUTPUT_DIR, "cohorte_con_scores.csv")
    cols_export = ["id_paciente", "edad", "sexo", "regimen", "departamento",
                   "hba1c", "presion_sistolica", "creatinina", "imc",
                   "adherencia_pct", "dias_sin_cita", "hospitalizaciones_1a",
                   "score_riesgo", "nivel_riesgo_score", "nivel_cluster_label",
                   "factores_detectados"]
    df[cols_export].to_csv(ruta_out, index=False, encoding="utf-8-sig")
    print(f"\n  [OK] cohorte_con_scores.csv guardado")
    print(f"\nOutputs en: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
