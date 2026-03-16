# M3 Multi-Agent Orchestration with RAG

Proyecto funcional en Python 3.11 para enrutar consultas de clientes hacia agentes RAG especializados por dominio usando LangChain, OpenAI, FAISS y observabilidad con Langfuse.

## Arquitectura

```text
User Query
  -> Intent Classifier (Orchestrator Agent)
  -> Conditional Router (RunnableBranch)
  -> Domain RAG Agent (HR | IT | FINANCE)
  -> Response
  -> Evaluator Agent
  -> Langfuse Observability + Scores
```

### Componentes clave

- `OrchestratorAgent`: clasifica la intención con LCEL y enruta con `RunnableBranch`.
- `HRAgent`, `TechSupportAgent`, `FinanceAgent`: cada uno usa su propio corpus, vector store FAISS y `RetrievalQA`.
- `EvaluatorAgent`: evalúa `relevance`, `accuracy`, `completeness` y `overall` en escala 1-10.
- `Langfuse`: registra clasificación, retrieval, generación y scoring usando callbacks y Score API.

## Estructura del proyecto

```bash
M3_multi_agent_orchestration_rag/
├── data/
│   ├── hr_docs/
│   ├── tech_docs/
│   └── finance_docs/
├── notebooks/
│   └── multi_agent_system.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── observability.py
│   ├── multi_agent_system.py
│   └── agents/
│       ├── __init__.py
│       ├── base_agent.py
│       ├── evaluator.py
│       ├── finance_agent.py
│       ├── hr_agent.py
│       ├── orchestrator.py
│       └── tech_agent.py
├── tests/
│   └── test_queries.json
├── .env.example
├── requirements.txt
└── README.md
```

## Stack

- Python 3.11
- LangChain
- LangChain OpenAI
- Langfuse
- FAISS
- OpenAI embeddings
- tiktoken
- python-dotenv
- Jupyter Notebook

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Completa en `.env`:

```bash
OPENAI_API_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

## Datos

Cada dominio vive en su propia carpeta:

- `data/hr_docs/`
- `data/tech_docs/`
- `data/finance_docs/`

El corpus incluido está redactado para producir más de 50 chunks por dominio con los parámetros por defecto.

Parámetros por defecto:

```bash
TOP_K=4
CHUNK_SIZE=180
CHUNK_OVERLAP=30
```

## Uso

### 1. Construir los vector stores

```bash
python -m src.multi_agent_system --build-indexes --force-rebuild
```

### 2. Ejecutar una consulta puntual

```bash
python -m src.multi_agent_system --question "How do I reset my company password?" --pretty
```

### 3. Ejecutar demo con varias consultas

```bash
python -m src.multi_agent_system --build-indexes --pretty
```

## Respuesta esperada

```json
{
  "user_question": "How do I reset my company password?",
  "classified_intent": "IT",
  "selected_agent": "IT Agent",
  "system_answer": "...",
  "chunks_related": [
    {
      "rank": 1,
      "domain": "IT",
      "source": "identity_and_access.txt",
      "chunk_id": 12,
      "content_preview": "..."
    }
  ],
  "evaluation": {
    "relevance": 9,
    "accuracy": 8,
    "completeness": 9,
    "overall": 9,
    "rationale": "..."
  },
  "session_id": "...",
  "trace_id": "..."
}
```

## Observabilidad con Langfuse

Cuando `LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY` están configuradas:

- la clasificación de intención queda trazada,
- el retrieval de cada agente queda trazado,
- la generación de respuesta queda trazada,
- la evaluación queda trazada,
- los scores `quality_relevance`, `quality_accuracy`, `quality_completeness` y `quality_overall` se envían a Langfuse.

## Consultas de prueba

Ver `tests/test_queries.json` para 10 consultas con categoría esperada.

## Ejemplo de ejecución

```bash
python -m src.multi_agent_system --build-indexes --question "Can I carry over unused vacation days?" --pretty
```

Salida esperada a alto nivel:

1. Se construyen o cargan los tres vector stores.
2. El orquestador clasifica la intención como `HR`.
3. El router envía la consulta al `HR Agent`.
4. El agente recupera chunks del corpus de políticas y responde con RAG.
5. El evaluador genera scores y Langfuse registra toda la ejecución.

## Notebook

El notebook `notebooks/multi_agent_system.ipynb` replica el flujo completo en 10 secciones:

1. Setup and imports
2. Environment configuration
3. Document loading and chunking
4. Vector store creation
5. RAG agent implementation
6. Orchestrator and routing logic
7. End-to-end workflow
8. Langfuse integration
9. Evaluation agent
10. Test queries