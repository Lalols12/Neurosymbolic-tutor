# NaPA: Augmented Neuro-Symbolic Pedagogical Agent for Calculus

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lalols12/NeuroSymbolic-Tutor/blob/main/notebooks/Modelo_Neurosimbolico.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/Neuro--Symbolic-LTNtorch%20%7C%20OWL%20%7C%20Qwen2.5--Math-purple.svg)]()
[![Conference](https://img.shields.io/badge/CORE-2026-success.svg)]()

> **A Neuro-Symbolic Tutor with LLM Support for Solving Calculus Problems**  
> **Autores:** Eduardo López Salinas, Ricardo Barrón Fernández y Josue Gutierrez Andrade  
> **Institución:** Escuela Superior de Cómputo (ESCOM) / Centro de Investigación en Computación (CIC) – IPN

---

## Resumen del Proyecto

Los Modelos de Lenguaje Extensos (LLMs) ofrecen una fluidez conversacional sobresaliente para sistemas de tutoría inteligente; sin embargo, su naturaleza puramente probabilística provoca alucinaciones algebraicas, desviaciones lógicas y tendencia a resolver los ejercicios directamente en lugar de guiar el razonamiento del estudiante.

**NaPA (*Augmented Neuro-Symbolic Pedagogical Agent*)** resuelve este problema acoplando el rigor axiomático de una **Ontología Formal (OWL)** y la **Lógica Real diferenciable (*Logic Tensor Networks* - LTN)** con un módulo de **Generación Aumentada por Recuperación (RAG + FAISS)** y una instancia cuantizada en 4-bit de **Qwen2.5-Math-7B**. Antes de que el LLM genere una sola palabra, el sistema audita el paso matemático del estudiante y determina si debe validar su avance o activar un escudo de contención socrática.

---

## Arquitectura y Flujo Operativo

El sistema opera bajo un ciclo cerrado de 4 fases principales:

```text
[Estudiante (Gradio UI)] ──► (1) Extracción Simbólica (Ontología OWL + Regex ILATE)
                                          │
                                          ▼
                             (2) Vectorización Semántica (Sentence-Transformers)
                                          │
                                          ▼
                             (3) Auditoría Difusa (Predicado LTN P_Θ(x, y, z) ∈ [0, 1])
                                          │
                          ┌───────────────┴───────────────┐
                    v >= τ (0.50)                   v < τ (0.50)
                  [Paso Válido]                  [Brecha Detectada]
                          │                               │
                          ▼                               ▼
               Andamiaje Positivo             (4) Módulo RAG (FAISS L2)
               (Continuar cálculo)          Inyección de Estrategia Socrática
                          │                               │
                          └───────────────┬───────────────┘
                                          ▼
                          [Qwen2.5-Math-7B (4-bit Quantized)]
```

### Componentes Principales

| Módulo | Tecnología | Función en el Pipeline |
| :--- | :--- | :--- |
| **Base de Conocimiento Axiomática** | `owlready2` (OWL) | Define clases, propiedades (`esResueltoPor`) y expresiones LaTeX formales del cálculo integral ($\mathcal{O} = (\mathcal{C}, \mathcal{R}, \mathcal{I}, \mathcal{A})$). |
| **Extractor Estructural ILATE** | Regex Determinista | Mapea las asignaciones del alumno ($u$ y $dv$) a un vector binario $z \in \{0,1\}^{10}$ según la jerarquía **I-L-A-T-E**, evitando efectos de sombreado semántico. |
| **Predicado Neurosimbólico** | `LTNtorch` + PyTorch | Evalúa $P_\Theta(x, y, z) = \sigma(W_2 \cdot \text{ELU}(W_1 \cdot [x; y; z] + b_1) + b_2)$ combinando *embeddings* densos ($384$-d) y atributos discretos ($10$-d) para emitir un grado de verdad $v \in [0, 1]$. |
| **Escudo Socrático (RAG)** | `Sentence-Transformers` + `FAISS` | Ante $v < \tau$, recupera la estrategia pedagógica más cercana por distancia euclidiana ($L_2$) e impide que el LLM revele la solución completa. |
| **Generador Conversacional** | `Qwen2.5-Math-7B` (`bitsandbytes`) | Modelo matemático cuantizado a 4-bit (NF4/FP16) que redacta retroalimentación en español alineada con las directivas pedagógicas. |
| **Interfaz y Telemetría** | `Gradio` | Interfaz web interactiva con panel de auditoría interna en tiempo real (Grado de Verdad LTN, Vector Ontológico y estado de activación RAG). |

---

## Calibración y Resultados Experimentales

Durante la validación paramétrica del umbral de decisión $\tau$ sobre el conjunto de validación (división estratificada 80/20), el sistema alcanzó su mejor equilibrio operativo en **$\tau = 0.50$**:

| Umbral ($\tau$) | Precision | Recall | F1-Score | Comportamiento del Sistema |
| :---: | :---: | :---: | :---: | :--- |
| `0.30` | `0.6389` | `0.9583` | `0.7667` | Demasiado permisivo con errores sintácticos |
| `0.40` | `0.7667` | `0.9583` | `0.8519` | Alta sensibilidad, baja contención |
| **`0.50` (Óptimo)** | **`0.8148`** | **`0.9167`** | **`0.8627`** | **Balance óptimo entre rigor formal y fluidez** |
| `0.70` | `0.9412` | `0.6667` | `0.7805` | Excesivamente estricto ante variantes lingüísticas |

### Caso de Estudio Validado: $\int x \cdot e^x \, dx$
* **Entrada del estudiante:** `"Elijo u = x y dv = e^x dx"`
* **Vector Ontológico extraído ($z$):** `[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]` ($u \in \text{Algebraica}$, $dv \in \text{Exponencial}$)
* **Grado de Verdad LTN ($v$):** `0.7626` ($v \ge 0.50 \rightarrow$ *Paso Válido*)
* **Respuesta de Huesos (Tutor):** Valida la elección por simplificación al derivar y guía el siguiente paso de la fórmula $\int u \, dv = uv - \int v \, du$.

---

## Ejecución Rápida

### Opción 1: Google Colab (Recomendado — Requiere GPU T4)
1. Haz clic en el botón **Open in Colab** en la parte superior de este repositorio.
2. Verifica que el entorno de ejecución tenga aceleración por hardware **GPU (T4)**.
3. Coloca `ontologia_matematica_base.owl` y `dataset.json` en tu carpeta de trabajo (o ajusta la ruta en las celdas de carga) y ejecuta todas las celdas para desplegar la interfaz web de **Gradio**.

### Opción 2: Instalación Local
```bash
git clone https://github.com/TU_USUARIO/NaPA-NeuroSymbolic-Tutor.git
cd NaPA-NeuroSymbolic-Tutor
pip install -r requirements.txt
```

---

## Estructura del Repositorio

```text
NaPA-NeuroSymbolic-Tutor/
├── notebooks/
│   └── Modelo_Neurosimbolico.ipynb         # Notebook principal con entrenamiento LTN, RAG e interfaz Gradio
├── ontology/
│   ├── ontologia_matematica_base.owl       # Grafo de conocimiento OWL (Cálculo Integral / ILATE)
│   └── dataset.json                        # Dataset sintético etiquetado para preentrenamiento LTN
├── docs/
│   ├── A_Neuro-Symbolic_Tutor.pdf          # Artículo científico publicado (CORE 2026)
│   ├── Presentacion_CORE_2026.pdf          # Diapositivas de la presentación
│   └── Arquitectura_Neurosimbolico.png     # Diapositivas de la presentación
├── assets/
│   └── gradio_telemetry_demo.png           # Captura de la interfaz Gradio y auditoría LTN + RAG
├── requirements.txt                        # Dependencias de Python
└── README.md
```

---

## Publicación y Cita

Este proyecto fue presentado en **CORE 2026** (*Congreso Internacional en Cómputo y Tecnologías Emergentes*). Puedes consultar el artículo completo en `docs/A_Neuro-Symbolic_Tutor.pdf`.

```bibtex
@inproceedings{lopez2026napa,
  title     = {A Neuro-Symbolic Tutor with LLM Support for Solving Calculus Problems},
  author    = {L{\'o}pez Salinas, Eduardo and Barr{\'o}n Fern{\'a}ndez, Ricardo and Gutierrez Andrade, Josue},
  booktitle = {Proceedings of CORE 2026},
  year      = {2026}
}
```