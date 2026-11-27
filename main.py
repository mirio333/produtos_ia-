"""PUNTO DE ACCESO ÚNICO: inicialización de FastAPI y declaración de endpoints."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

import services
from models import (
    ArbolDecisionRequest,
    ArbolDecisionResponse,
    ClusterRequest,
    ClusterResponse,
    GeneticoRequest,
    GeneticoResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    services.entrenar_arbol()  # el árbol queda entrenado antes de la 1.ª petición
    yield


app = FastAPI(
    title="API RESTful de IA",
    description="Algoritmo Genético, Árbol de Decisión y K-Means con FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def raiz():
    return {"estado": "exitoso", "docs": "/docs",
            "endpoints": ["/genetico", "/arbol_decision", "/cluster"]}


@app.post("/genetico", response_model=GeneticoResponse, tags=["Algoritmo Genético"])
def genetico(req: GeneticoRequest):
    try:
        resultado = services.ejecutar_genetico(
            mensaje=req.mensaje_oculto,
            tam_poblacion=req.tam_poblacion,
            max_generaciones=req.max_generaciones,
            prob_cruce=req.prob_cruce,
            prob_mutacion=req.prob_mutacion,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en el AG: {exc}")
    return GeneticoResponse(**resultado)


@app.post("/arbol_decision", response_model=ArbolDecisionResponse,
          tags=["ML Supervisado"])
def arbol_decision(req: ArbolDecisionRequest):
    try:
        resultado = services.predecir_riesgo(**req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error de inferencia: {exc}")
    return ArbolDecisionResponse(paciente_evaluado=req, **resultado)


@app.post("/cluster", response_model=ClusterResponse, tags=["ML No Supervisado"])
def cluster(req: ClusterRequest):
    try:
        resultado = services.ejecutar_kmeans(
            datos=req.datos, k=req.k_clusters, max_iteraciones=req.max_iteraciones
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en K-Means: {exc}")
    return ClusterResponse(**resultado)
