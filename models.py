"""Esquemas de validación Pydantic (Request / Response) de toda la API."""
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# --------------------------------------------------------------------------
# 1. Algoritmo Genético
# --------------------------------------------------------------------------
class GeneticoRequest(BaseModel):
    mensaje_oculto: str = Field(
        ..., min_length=1, max_length=200,
        description="Mensaje objetivo que el AG debe reconstruir.",
        examples=["IA EVOLUTIVA 2026"],
    )
    tam_poblacion: int = Field(..., gt=10, le=500, examples=[200])
    max_generaciones: int = Field(..., gt=1, le=1000, examples=[300])
    prob_cruce: float = Field(..., ge=0.0, le=1.0, examples=[0.9])
    prob_mutacion: float = Field(..., ge=0.0, le=0.5, examples=[0.02])


class GeneticoResponse(BaseModel):
    estado: Literal["exitoso"] = "exitoso"
    mensaje_oculto_objetivo: str
    solucion_obtenida: str
    aptitud_alcanzada: int
    generaciones_ejecutadas: int
    convergencia: bool
    historial_fitness_max: List[int]


# --------------------------------------------------------------------------
# 2. Árbol de decisión
# --------------------------------------------------------------------------
class ArbolDecisionRequest(BaseModel):
    edad: int = Field(..., ge=18, le=100, examples=[55])
    presion_sistolica: int = Field(..., ge=80, le=220, examples=[145])
    colesterol: int = Field(..., ge=100, le=500, examples=[240])
    frecuencia_max: int = Field(..., ge=60, le=220, examples=[130])
    angina_ejercicio: Literal[0, 1] = Field(
        ..., description="0 = sin angina inducida por ejercicio, 1 = con angina.",
        examples=[1],
    )


class ArbolDecisionResponse(BaseModel):
    estado: Literal["exitoso"] = "exitoso"
    paciente_evaluado: ArbolDecisionRequest
    clase_predicha: Literal[0, 1]
    diagnostico_texto: str
    probabilidad_riesgo: float = Field(..., ge=0.0, le=1.0)
    nivel_riesgo: Literal["Bajo", "Medio", "Alto"]


# --------------------------------------------------------------------------
# 3. Clustering K-Means
# --------------------------------------------------------------------------
class ClusterRequest(BaseModel):
    k_clusters: int = Field(..., ge=2, le=10, examples=[3])
    max_iteraciones: int = Field(..., gt=5, le=500, examples=[100])
    datos: List[List[float]] = Field(
        ..., min_length=2,
        description="Matriz de N puntos con D dimensiones (D >= 1, sin etiquetas).",
        examples=[[[25, 60], [80, 15], [55, 48], [24, 62], [82, 14]]],
    )

    @field_validator("datos")
    @classmethod
    def validar_matriz(cls, datos: List[List[float]]) -> List[List[float]]:
        dim = len(datos[0])
        if dim == 0:
            raise ValueError("Los puntos deben tener al menos una dimensión.")
        for i, fila in enumerate(datos):
            if len(fila) != dim:
                raise ValueError(
                    f"La fila {i} tiene {len(fila)} valores; se esperaban {dim} "
                    "(todas las filas deben tener la misma dimensión)."
                )
            if any(v != v or v in (float("inf"), float("-inf")) for v in fila):
                raise ValueError(f"La fila {i} contiene valores no finitos (NaN/inf).")
        return datos

    @model_validator(mode="after")
    def validar_k_vs_muestras(self) -> "ClusterRequest":
        if len(self.datos) < self.k_clusters:
            raise ValueError(
                f"Se necesitan al menos k_clusters={self.k_clusters} muestras; "
                f"se recibieron {len(self.datos)}."
            )
        return self


class ClusterResponse(BaseModel):
    estado: Literal["exitoso"] = "exitoso"
    k_utilizado: int
    num_muestras: int
    centroides_finales: List[List[float]]
    etiquetas_asignadas: List[int]
    inercia_wcss: float
