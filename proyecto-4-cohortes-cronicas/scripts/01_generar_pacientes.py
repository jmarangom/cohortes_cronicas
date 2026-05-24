"""
Generador de cohorte sintética de pacientes cronicos.
Simula el registro clinico de pacientes con Hipertension Arterial (HTA)
y/o Diabetes Mellitus tipo 2 (DM2) de una EPS colombiana.
Basado en las variables del Modelo Integral de Atencion en Salud (MIAS)
y los reportes de la Cuenta de Alto Costo (CAC).
Ley 1581/2012 — Datos 100% ficticios.
"""

import pandas as pd
import numpy as np
import os

SEED = 42
np.random.seed(SEED)

N = 8_000
OUTPUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "cohorte_cronicos.csv")
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

DEPARTAMENTOS = {
    "Antioquia": 0.22, "Bogota D.C.": 0.28, "Valle del Cauca": 0.15,
    "Atlantico": 0.10, "Santander": 0.09, "Caldas": 0.08, "Tolima": 0.08,
}
IPS_ATENCION_PRIMARIA = [f"IPS_APS_{str(i).zfill(2)}" for i in range(1, 16)]


def perfil_bajo_riesgo(n):
    """Paciente controlado, adherente, con seguimiento adecuado."""
    return {
        "hba1c":                np.random.normal(6.8, 0.6, n).clip(5.5, 8.0),
        "presion_sistolica":    np.random.normal(122, 10,  n).clip(100, 145),
        "presion_diastolica":   np.random.normal(76,  7,   n).clip(60,  95),
        "creatinina":           np.random.normal(0.9, 0.15, n).clip(0.5, 1.3),
        "colesterol_ldl":       np.random.normal(95,  15,  n).clip(60,  130),
        "glucosa_ayunas":       np.random.normal(105, 15,  n).clip(70,  145),
        "imc":                  np.random.normal(26,  3,   n).clip(19,  33),
        "dias_sin_cita":        np.random.normal(55,  20,  n).clip(1,   90),
        "dias_sin_laboratorio": np.random.normal(70,  25,  n).clip(1,   120),
        "hospitalizaciones_1a": np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "adherencia_pct":       np.random.normal(88,  8,   n).clip(65,  100),
        "n_medicamentos":       np.random.choice([1, 2, 3], n, p=[0.40, 0.40, 0.20]),
        "fuma":                 np.random.choice([0, 1], n, p=[0.92, 0.08]),
    }


def perfil_riesgo_moderado(n):
    """Paciente parcialmente controlado, algunos factores de riesgo."""
    return {
        "hba1c":                np.random.normal(8.0, 0.8, n).clip(6.5, 10.0),
        "presion_sistolica":    np.random.normal(140, 12,  n).clip(120, 165),
        "presion_diastolica":   np.random.normal(88,  8,   n).clip(75,  105),
        "creatinina":           np.random.normal(1.1, 0.2, n).clip(0.7, 1.6),
        "colesterol_ldl":       np.random.normal(120, 20,  n).clip(80,  170),
        "glucosa_ayunas":       np.random.normal(150, 25,  n).clip(100, 220),
        "imc":                  np.random.normal(30,  3.5, n).clip(24,  38),
        "dias_sin_cita":        np.random.normal(110, 35,  n).clip(60,  200),
        "dias_sin_laboratorio": np.random.normal(150, 40,  n).clip(90,  280),
        "hospitalizaciones_1a": np.random.choice([0, 1, 2], n, p=[0.78, 0.18, 0.04]),
        "adherencia_pct":       np.random.normal(70,  12,  n).clip(40,  90),
        "n_medicamentos":       np.random.choice([2, 3, 4], n, p=[0.35, 0.45, 0.20]),
        "fuma":                 np.random.choice([0, 1], n, p=[0.80, 0.20]),
    }


def perfil_alto_riesgo(n):
    """Paciente descompensado, con complicaciones, alto uso de servicios."""
    return {
        "hba1c":                np.random.normal(9.8, 1.0, n).clip(7.5, 13.0),
        "presion_sistolica":    np.random.normal(162, 15,  n).clip(140, 200),
        "presion_diastolica":   np.random.normal(98,  10,  n).clip(85,  120),
        "creatinina":           np.random.normal(1.6, 0.35, n).clip(1.1, 3.0),
        "colesterol_ldl":       np.random.normal(148, 25,  n).clip(100, 210),
        "glucosa_ayunas":       np.random.normal(220, 40,  n).clip(150, 380),
        "imc":                  np.random.normal(35,  4,   n).clip(28,  48),
        "dias_sin_cita":        np.random.normal(200, 60,  n).clip(90,  400),
        "dias_sin_laboratorio": np.random.normal(280, 70,  n).clip(150, 500),
        "hospitalizaciones_1a": np.random.choice([0, 1, 2, 3], n, p=[0.50, 0.28, 0.15, 0.07]),
        "adherencia_pct":       np.random.normal(45,  15,  n).clip(5,   70),
        "n_medicamentos":       np.random.choice([3, 4, 5, 6], n, p=[0.20, 0.35, 0.30, 0.15]),
        "fuma":                 np.random.choice([0, 1], n, p=[0.65, 0.35]),
    }


def main():
    print("Generando cohorte de pacientes cronicos (HTA + DM2)...")

    # Distribucion de niveles de riesgo
    n_bajo     = int(N * 0.40)
    n_moderado = int(N * 0.35)
    n_alto     = N - n_bajo - n_moderado

    perfiles = [
        (perfil_bajo_riesgo(n_bajo),     n_bajo,     "Bajo"),
        (perfil_riesgo_moderado(n_moderado), n_moderado, "Moderado"),
        (perfil_alto_riesgo(n_alto),     n_alto,     "Alto"),
    ]

    segmentos = []
    for datos_clinicos, n_seg, nivel in perfiles:
        seg = pd.DataFrame(datos_clinicos)
        seg["nivel_riesgo_real"] = nivel

        edad_media = {"Bajo": 55, "Moderado": 62, "Alto": 68}[nivel]
        seg["edad"] = np.random.normal(edad_media, 10, n_seg).clip(30, 90).astype(int)
        seg["sexo"] = np.random.choice(["F", "M"], n_seg, p=[0.54, 0.46])
        seg["regimen"] = np.random.choice(
            ["Contributivo", "Subsidiado"], n_seg,
            p=[0.58, 0.42] if nivel == "Bajo" else [0.45, 0.55]
        )
        seg["tiene_hta"] = np.random.choice(
            [0, 1], n_seg,
            p=[0.25, 0.75] if nivel == "Bajo" else [0.15, 0.85]
        )
        seg["tiene_dm2"] = np.random.choice(
            [0, 1], n_seg,
            p=[0.35, 0.65] if nivel == "Bajo" else [0.20, 0.80]
        )
        seg["tiene_erc"] = (seg["creatinina"] > 1.3).astype(int)
        seg["tiene_obesidad"] = (seg["imc"] >= 30).astype(int)
        seg["id_ips_aps"] = np.random.choice(IPS_ATENCION_PRIMARIA, n_seg)
        seg["departamento"] = np.random.choice(
            list(DEPARTAMENTOS.keys()),
            n_seg,
            p=list(DEPARTAMENTOS.values())
        )
        seg["zona_residencia"] = np.random.choice(["Urbana", "Rural"], n_seg, p=[0.77, 0.23])
        segmentos.append(seg)

    df = pd.concat(segmentos, ignore_index=True)
    df.insert(0, "id_paciente", range(200_001, 200_001 + len(df)))

    # Redondear valores clinicos
    for col in ["hba1c", "creatinina", "colesterol_ldl", "adherencia_pct"]:
        df[col] = df[col].round(1)
    for col in ["presion_sistolica", "presion_diastolica", "glucosa_ayunas",
                "imc", "dias_sin_cita", "dias_sin_laboratorio"]:
        df[col] = df[col].round(0).astype(int)

    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print(f"  [OK] cohorte_cronicos.csv — {len(df):,} pacientes")
    print(f"\nDistribucion por nivel de riesgo real:")
    for nivel, cnt in df["nivel_riesgo_real"].value_counts().items():
        print(f"  {nivel:<12}: {cnt:>5,} ({cnt/len(df):.1%})")
    print(f"\nEdad promedio: {df['edad'].mean():.1f} anos")
    print(f"HbA1c promedio: {df['hba1c'].mean():.1f}%")
    print(f"Presion sistolica media: {df['presion_sistolica'].mean():.0f} mmHg")
    print(f"\nGuardado en: {os.path.abspath(OUTPUT)}")


if __name__ == "__main__":
    main()
