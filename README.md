# API RESTful de IA con FastAPI

Backend en Python que expone **tres endpoints POST** independientes con los algoritmos vistos en el curso de Fundamentos de Inteligencia Artificial:

| Endpoint | Técnica | Descripción |
|---|---|---|
| `POST /genetico` | Algoritmo Genético | Reconstruye un mensaje oculto mediante evolución de una población de cadenas |
| `POST /arbol_decision` | ML supervisado (Árbol de Decisión) | Predice riesgo de afección cardiaca a partir del perfil clínico |
| `POST /cluster` | ML no supervisado (K-Means) | Agrupa una matriz de puntos en K clusters y calcula la inercia WCSS |

Todas las respuestas son JSON. Los datos de entrada se validan con Pydantic; si son inválidos la API responde **HTTP 422** con el detalle del error.

## Arquitectura

```
proyecto_final_ia/
├── main.py            # Punto de acceso único: FastAPI + los 3 endpoints
├── models.py          # Esquemas Pydantic (Request / Response)
├── services.py        # Lógica de negocio: AG, Árbol de Decisión y K-Means
├── requirements.txt   # Dependencias
└── README.md
```

`main.py` solo declara rutas y delega el cálculo en `services.py`. No existen routers en submódulos.

## Instalación

Requiere Python 3.10 o superior.

```bash
git clone <URL-del-repositorio>
cd proyecto_final_ia

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Ejecución

```bash
uvicorn main:app --reload --port 8000
```

- Swagger UI: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>

## Ejemplos de uso

### 1. Algoritmo Genético — `POST /genetico`

| Campo | Tipo | Restricción |
|---|---|---|
| `mensaje_oculto` | str | 1–200 caracteres |
| `tam_poblacion` | int | 10 < x ≤ 500 |
| `max_generaciones` | int | 1 < x ≤ 1000 |
| `prob_cruce` | float | 0.0 – 1.0 |
| `prob_mutacion` | float | 0.0 – 0.5 |

```bash
curl -X POST http://localhost:8000/genetico \
  -H "Content-Type: application/json" \
  -d '{"mensaje_oculto":"IA EVOLUTIVA 2026","tam_poblacion":200,"max_generaciones":300,"prob_cruce":0.9,"prob_mutacion":0.02}'
```

Respuesta (los valores de `generaciones_ejecutadas` e `historial_fitness_max` varían entre ejecuciones por la naturaleza estocástica del AG):

```json
{
  "estado": "exitoso",
  "mensaje_oculto_objetivo": "IA EVOLUTIVA 2026",
  "solucion_obtenida": "IA EVOLUTIVA 2026",
  "aptitud_alcanzada": 17,
  "generaciones_ejecutadas": 152,
  "convergencia": true,
  "historial_fitness_max": [3, 4, 5, "...", 16, 17]
}
```

### 2. Árbol de Decisión — `POST /arbol_decision`

| Campo | Tipo | Restricción |
|---|---|---|
| `edad` | int | 18 – 100 |
| `presion_sistolica` | int | 80 – 220 |
| `colesterol` | int | 100 – 500 |
| `frecuencia_max` | int | 60 – 220 |
| `angina_ejercicio` | int | 0 o 1 |

```bash
curl -X POST http://localhost:8000/arbol_decision \
  -H "Content-Type: application/json" \
  -d '{"edad":55,"presion_sistolica":145,"colesterol":240,"frecuencia_max":130,"angina_ejercicio":1}'
```

```json
{
  "estado": "exitoso",
  "paciente_evaluado": {"edad": 55, "presion_sistolica": 145, "colesterol": 240, "frecuencia_max": 130, "angina_ejercicio": 1},
  "clase_predicha": 1,
  "diagnostico_texto": "Riesgo de Afección Cardiaca Detectado",
  "probabilidad_riesgo": 0.68,
  "nivel_riesgo": "Alto"
}
```

`nivel_riesgo`: **Bajo** (< 0.34), **Medio** (0.34 – 0.67), **Alto** (≥ 0.67).

> **Nota sobre el modelo:** el árbol (`DecisionTreeClassifier`, `max_depth=5`) se entrena al arrancar la API con un dataset clínico **sintético y reproducible** (`services._generar_dataset`, semilla 42). Para usar un dataset real (p. ej. UCI Heart Disease) basta con reemplazar esa función por la lectura del CSV con las mismas 5 columnas. Las predicciones no constituyen un diagnóstico médico.

### 3. K-Means — `POST /cluster`

| Campo | Tipo | Restricción |
|---|---|---|
| `k_clusters` | int | 2 – 10 (y ≤ número de muestras) |
| `max_iteraciones` | int | 5 < x ≤ 500 |
| `datos` | List[List[float]] | Matriz N×D, cualquier D ≥ 1, filas de igual longitud |

```bash
curl -X POST http://localhost:8000/cluster \
  -H "Content-Type: application/json" \
  -d '{"k_clusters":3,"max_iteraciones":100,"datos":[[25,60],[80,15],[55,48],[24,62],[82,14]]}'
```

```json
{
  "estado": "exitoso",
  "k_utilizado": 3,
  "num_muestras": 5,
  "centroides_finales": [[24.5, 61.0], [81.0, 14.5], [55.0, 48.0]],
  "etiquetas_asignadas": [0, 1, 2, 0, 1],
  "inercia_wcss": 5.0
}
```

K-Means está implementado con NumPy (inicialización k-means++, manejo de clusters vacíos, parada por convergencia o `max_iteraciones`) y acepta matrices de cualquier dimensionalidad.

### Ejemplo de error de validación (HTTP 422)

```bash
curl -X POST http://localhost:8000/arbol_decision \
  -H "Content-Type: application/json" \
  -d '{"edad":10,"presion_sistolica":145,"colesterol":240,"frecuencia_max":130,"angina_ejercicio":2}'
```

Devuelve `422 Unprocessable Entity` indicando los campos fuera de rango.

## Demostración en Swagger UI

1. Inicie el servidor y abra <http://localhost:8000/docs>.
2. Despliegue el endpoint, pulse **Try it out** (los campos vienen precargados con ejemplos) y luego **Execute**.

## Integrantes

| Nombre | Responsabilidad |
|---|---|
| _Integrante 1_ | _p. ej. Algoritmo Genético_ |
| _Integrante 2_ | _p. ej. Árbol de Decisión_ |
| _Integrante 3_ | _p. ej. K-Means y documentación_ |
"# produtos_ia-" 
