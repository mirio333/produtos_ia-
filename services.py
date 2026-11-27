"""Lógica de negocio: Algoritmo Genético, Árbol de Decisión y K-Means."""
from __future__ import annotations

import string
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from sklearn.tree import DecisionTreeClassifier


# ==========================================================================
# 1. ALGORITMO GENÉTICO — reconstrucción de un mensaje oculto
# ==========================================================================
def ejecutar_genetico(
    mensaje: str,
    tam_poblacion: int,
    max_generaciones: int,
    prob_cruce: float,
    prob_mutacion: float,
    seed: int | None = None,
) -> dict:
    """Evoluciona una población de cadenas hasta igualar `mensaje`.

    Aptitud = número de caracteres en la posición correcta (máx = len(mensaje)).
    Selección por torneo, cruce de un punto, mutación por gen y elitismo.
    """
    rng = np.random.default_rng(seed)
    objetivo = np.array([ord(c) for c in mensaje], dtype=np.int32)
    n = len(objetivo)

    # Alfabeto: ASCII imprimible + cualquier carácter extra del mensaje (ñ, á...)
    alfabeto = np.array(
        sorted({ord(c) for c in string.printable if c not in "\t\n\r\x0b\x0c"}
               | set(objetivo.tolist())),
        dtype=np.int32,
    )

    def aptitud(pob: np.ndarray) -> np.ndarray:
        return (pob == objetivo).sum(axis=1)

    poblacion = rng.choice(alfabeto, size=(tam_poblacion, n))
    historial: List[int] = []
    generaciones = 0

    for generaciones in range(1, max_generaciones + 1):
        fit = aptitud(poblacion)
        mejor_idx = int(fit.argmax())
        historial.append(int(fit[mejor_idx]))
        if fit[mejor_idx] == n:
            break

        # Selección por torneo (tamaño 3), vectorizada
        aspirantes = rng.integers(0, tam_poblacion, size=(tam_poblacion, 3))
        ganadores = aspirantes[np.arange(tam_poblacion),
                               fit[aspirantes].argmax(axis=1)]
        padres = poblacion[ganadores]

        # Cruce de un punto entre parejas consecutivas
        hijos = padres.copy()
        if n > 1:
            for i in range(0, tam_poblacion - 1, 2):
                if rng.random() < prob_cruce:
                    punto = int(rng.integers(1, n))
                    hijos[i, punto:] = padres[i + 1, punto:]
                    hijos[i + 1, punto:] = padres[i, punto:]

        # Mutación por gen
        mascara = rng.random(hijos.shape) < prob_mutacion
        hijos[mascara] = rng.choice(alfabeto, size=int(mascara.sum()))

        # Elitismo: el mejor individuo sobrevive intacto
        hijos[0] = poblacion[mejor_idx]
        poblacion = hijos

    fit = aptitud(poblacion)
    mejor = poblacion[int(fit.argmax())]
    mejor_fit = int(fit.max())
    # Si salió del ciclo por max_generaciones, registra la aptitud final real
    if len(historial) < generaciones or historial[-1] != mejor_fit:
        historial[-1] = max(historial[-1], mejor_fit)

    return {
        "mensaje_oculto_objetivo": mensaje,
        "solucion_obtenida": "".join(chr(c) for c in mejor),
        "aptitud_alcanzada": mejor_fit,
        "generaciones_ejecutadas": generaciones,
        "convergencia": mejor_fit == n,
        "historial_fitness_max": historial,
    }


# ==========================================================================
# 2. ÁRBOL DE DECISIÓN — riesgo de afección cardiaca
# ==========================================================================
def _generar_dataset(n: int = 3000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Dataset clínico sintético (reproducible) para entrenar el árbol.

    Si el curso proporcionó un dataset real (p. ej. UCI Heart Disease),
    reemplace esta función por la carga de ese CSV con las mismas 5 columnas:
    edad, presion_sistolica, colesterol, frecuencia_max, angina_ejercicio.
    """
    rng = np.random.default_rng(seed)
    edad = rng.integers(18, 101, n)
    presion = np.clip(rng.normal(130, 22, n), 80, 220).astype(int)
    colesterol = np.clip(rng.normal(230, 55, n), 100, 500).astype(int)
    fc_max = np.clip(rng.normal(150 - 0.6 * (edad - 50), 20, n), 60, 220).astype(int)
    angina = rng.integers(0, 2, n)

    z = (
        -9.0
        + 0.045 * edad
        + 0.022 * (presion - 120)
        + 0.010 * (colesterol - 200)
        - 0.020 * (fc_max - 130)
        + 1.6 * angina
        + 5.5
    )
    prob = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < prob).astype(int)
    X = np.column_stack([edad, presion, colesterol, fc_max, angina])
    return X, y


@lru_cache(maxsize=1)
def _modelo_arbol() -> DecisionTreeClassifier:
    X, y = _generar_dataset()
    modelo = DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=20, random_state=42
    )
    modelo.fit(X, y)
    return modelo


def entrenar_arbol() -> None:
    """Fuerza el entrenamiento (se llama al arrancar la API)."""
    _modelo_arbol()


def predecir_riesgo(
    edad: int, presion_sistolica: int, colesterol: int,
    frecuencia_max: int, angina_ejercicio: int,
) -> dict:
    modelo = _modelo_arbol()
    x = np.array([[edad, presion_sistolica, colesterol,
                   frecuencia_max, angina_ejercicio]])
    proba = modelo.predict_proba(x)[0]
    clases = list(modelo.classes_)
    p_riesgo = float(proba[clases.index(1)]) if 1 in clases else 0.0
    clase = int(modelo.predict(x)[0])

    if p_riesgo < 0.34:
        nivel = "Bajo"
    elif p_riesgo < 0.67:
        nivel = "Medio"
    else:
        nivel = "Alto"

    return {
        "clase_predicha": clase,
        "diagnostico_texto": (
            "Riesgo de Afección Cardiaca Detectado" if clase == 1
            else "Sin Riesgo de Afección Cardiaca Detectado"
        ),
        "probabilidad_riesgo": round(p_riesgo, 2),
        "nivel_riesgo": nivel,
    }


# ==========================================================================
# 3. K-MEANS — implementación propia con NumPy
# ==========================================================================
def ejecutar_kmeans(
    datos: List[List[float]],
    k: int,
    max_iteraciones: int,
    seed: int = 42,
    tol: float = 1e-6,
) -> dict:
    X = np.asarray(datos, dtype=float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    # Inicialización k-means++
    centroides = np.empty((k, X.shape[1]))
    centroides[0] = X[rng.integers(n)]
    for i in range(1, k):
        d2 = ((X[:, None, :] - centroides[None, :i, :]) ** 2).sum(axis=2).min(axis=1)
        total = d2.sum()
        idx = rng.integers(n) if total == 0 else rng.choice(n, p=d2 / total)
        centroides[i] = X[idx]

    etiquetas = np.zeros(n, dtype=int)
    for _ in range(max_iteraciones):
        dist = ((X[:, None, :] - centroides[None, :, :]) ** 2).sum(axis=2)
        etiquetas = dist.argmin(axis=1)

        nuevos = centroides.copy()
        for j in range(k):
            miembros = X[etiquetas == j]
            if len(miembros):
                nuevos[j] = miembros.mean(axis=0)
            else:  # cluster vacío: reasignar al punto más lejano de su centroide
                lejano = dist[np.arange(n), etiquetas].argmax()
                nuevos[j] = X[lejano]

        desplazamiento = np.linalg.norm(nuevos - centroides)
        centroides = nuevos
        if desplazamiento < tol:
            break

    dist = ((X[:, None, :] - centroides[None, :, :]) ** 2).sum(axis=2)
    etiquetas = dist.argmin(axis=1)
    wcss = float(dist[np.arange(n), etiquetas].sum())

    return {
        "k_utilizado": k,
        "num_muestras": n,
        "centroides_finales": np.round(centroides, 4).tolist(),
        "etiquetas_asignadas": etiquetas.tolist(),
        "inercia_wcss": round(wcss, 4),
    }
