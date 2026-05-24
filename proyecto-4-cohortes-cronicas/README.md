# 🏥 Gestión del Riesgo en Cohortes Crónicas — EPS Colombia

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![MIAS](https://img.shields.io/badge/MIAS-MinSalud-1a5276?style=flat-square)
![CAC](https://img.shields.io/badge/CAC-Cuenta%20Alto%20Costo-e74c3c?style=flat-square)
![Status](https://img.shields.io/badge/Estado-Completo-27ae60?style=flat-square)

> **Contexto colombiano:** La Hipertension Arterial (HTA) y la Diabetes Mellitus tipo 2 (DM2) son las enfermedades cronicas de mayor prevalencia en el SGSSS. Un paciente diabetico descompensado que llega a la UCI cuesta en promedio **$12.5 millones de pesos** por episodio. Una consulta de control preventiva cuesta **$180.000**. Este proyecto construye el sistema de puntuacion clinica que permite focalizar el programa de gestion del riesgo antes de que el paciente llegue a alta complejidad.

---

## 🎯 Problema de Negocio

Una EPS con 500.000 afiliados puede tener entre 60.000 y 90.000 pacientes con HTA o DM2. Sin una estratificacion sistematica del riesgo, el programa de cronicas no sabe a quienes llamar primero, a quienes asignar un gestor de caso, ni como justificar ante la Cuenta de Alto Costo (CAC) las inversiones en prevencion.

Este proyecto responde tres preguntas estrategicas:
1. **¿Quienes son los pacientes en mayor riesgo de hospitalizacion UCI este semestre?**
2. **¿Cuales son los factores clinicos que mas contribuyen a ese riesgo?**
3. **¿Cuanto ahorra la EPS si interviene oportunamente por segmento?**

---

## 📊 Resultados Principales

| Nivel de Riesgo | Pacientes | HbA1c Prom. | PAS Prom. | Adherencia | Accion |
|---|---|---|---|---|---|
| 🟢 **Bajo** | ~3.200 (40%) | 6.8% | 122 mmHg | 88% | Consulta anual + educacion |
| 🟡 **Moderado** | ~2.800 (35%) | 8.0% | 140 mmHg | 70% | Control semestral + farmacovigilancia |
| 🟠 **Alto** | ~1.200 (15%) | 9.8% | 162 mmHg | 45% | Llamada mensual + ajuste terapeutico |
| 🔴 **Critico** | ~800 (10%) | 11.2% | 178 mmHg | 28% | Gestion activa + alerta UCI |

> ⚠️ Datos 100% sinteticos. Resultados aproximados (varian segun semilla).

---

## 💰 Impacto Economico Estimado

Con un programa de gestion del riesgo focalizado en los segmentos **Alto** y **Critico**:

- Ahorro proyectado en hospitalizaciones de alta complejidad evitadas
- ROI del programa: **>300%** en el segmento de Alto Riesgo
- Cada $1 invertido en gestion preventiva evita ~$3.2 en costos de UCI

> Supuesto: costo UCI = $12.5M COP/episodio | costo intervencion preventiva = $280K COP/paciente/ano

---

## 🧠 Metodologia: Score Clinico Basado en Reglas (MIAS)

El score aplica **18 reglas clinicas** basadas en el **Modelo Integral de Atencion en Salud (MIAS)** del Ministerio de Salud:

```
Variable                      | Condicion                 | Puntos
─────────────────────────────────────────────────────────────────────
HbA1c                         | > 9.0%                    |  +3
HbA1c                         | 7.5 - 9.0%                |  +1
Presion Sistolica             | > 160 mmHg                |  +3
Presion Sistolica             | 140 - 160 mmHg            |  +1
Creatinina                    | > 2.0 mg/dL               |  +3
Dias sin cita medica          | > 180 dias                |  +3
Hospitalizaciones (ultimo ano)| 2 o mas                   |  +3
Adherencia al tratamiento     | < 50%                     |  +3
Fumador activo                | Si                        |  +2
IMC                           | >= 35 (obesidad II-III)   |  +2
Dias sin laboratorio          | > 9 meses                 |  +2
Polifarmacia                  | 5+ medicamentos           |  +1
... (18 reglas en total)
─────────────────────────────────────────────────────────────────────
BAJO: 0-2 | MODERADO: 3-5 | ALTO: 6-9 | CRITICO: 10+
```

Complementado con **K-Means (k=4)** para validacion no supervisada de los segmentos.

---

## 🗂️ Estructura del Proyecto

```
proyecto-4-cohortes-cronicas/
│
├── scripts/
│   ├── 01_generar_pacientes.py         ← 8.000 pacientes sinteticos HTA/DM2
│   └── 02_scoring_y_clustering.py      ← Score MIAS + K-Means + 5 graficos + reporte
│
├── outputs/                            ← Generados al ejecutar (en .gitignore)
│   ├── 01_distribucion_riesgo.png      → Piramide de riesgo + histograma + por regimen
│   ├── 02_perfil_clinico_por_riesgo.png → Boxplots de 7 variables por segmento
│   ├── 03_clustering_kmeans.png        → PCA 2D + concordancia score vs cluster
│   ├── 04_roi_intervencion.png         → Costo con/sin programa + ROI por segmento
│   ├── 05_top_factores_riesgo.png      → Factores mas frecuentes en pacientes criticos
│   ├── cohorte_con_scores.csv          → Dataset enriquecido con score y nivel
│   └── reporte_cohortes.txt            → Reporte ejecutivo
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Como Ejecutar

```bash
git clone https://github.com/TUUSUARIO/proyecto-4-cohortes-cronicas.git
cd proyecto-4-cohortes-cronicas
pip install -r requirements.txt

# Paso 1: Generar cohorte sintetica
python scripts/01_generar_pacientes.py

# Paso 2: Scoring, clustering y visualizaciones
python scripts/02_scoring_y_clustering.py
```

---

## 🔬 Decisiones Metodologicas

| Decision | Justificacion |
|---|---|
| **Score basado en reglas** como metodo principal | Mas interpretable para medicos y auditores. Facil de auditar y ajustar. |
| **K-Means** como validacion complementaria | Permite descubrir patrones no capturados por las reglas y validar la segmentacion |
| **18 variables clinicas** del MIAS | Marco oficial del MinSalud para la gestion del riesgo en salud en Colombia |
| **HbA1c + Presion Sistolica + Creatinina** como ejes | Son los tres biomarcadores con mayor poder predictivo de hospitalizacion en HTA/DM2 |
| **Adherencia al tratamiento** en el score | La no adherencia es el predictor individual mas fuerte de descompensacion en cronicos |

---

## 📋 Marco Normativo

| Norma / Programa | Relevancia |
|---|---|
| **Modelo Integral de Atencion en Salud (MIAS)** | Marco metodologico para la gestion del riesgo en la poblacion |
| **Cuenta de Alto Costo (CAC)** | Obliga a las EPS a reportar cohortes de HTA, DM2 y otras enfermedades ruinosas |
| **Resolucion 2626 de 2019** (MinSalud) | Define los indicadores de seguimiento de cohortes cronicas |
| **Resolucion 3280 de 2018** | Rutas integrales de atencion en salud — RIAS de HTA y DM |
| **Ley 1581 de 2012** | Todos los datos son sinteticos. Sin identificacion de personas reales. |

---

## 🔗 Proyectos Relacionados

| Proyecto | Descripcion |
|---|---|
| [Proyecto 1 — Analitica de RIPS](#) | SQL + Python para analisis de costos medicos |
| [Proyecto 2 — Dashboard Oportunidad](#) | Power BI con indicadores Decreto 256/2016 |
| [Proyecto 3 — Modelo Tutelas](#) | ML para predecir glosas y tutelas |

---

<div align="center">
  <sub>Datos 100% sinteticos · Fines educativos y de portafolio · Ley 1581/2012</sub>
</div>
