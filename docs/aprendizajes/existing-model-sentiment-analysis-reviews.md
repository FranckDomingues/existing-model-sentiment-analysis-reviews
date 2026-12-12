# Análisis de Sentimiento en Reseñas de Clientes — WeLoveReviews
- **Qué pedía el reto:** Explorar 500 reseñas de servicios, aplicar un modelo de sentimiento existente y explicar a una account manager si el texto acompaña un promedio de 4.5 estrellas. Debía incluir notebook ejecutado, falsos negativos, muestra manual y ruta de inferencia de producción.
- **Qué se hizo y decisiones clave:**
  - `src/explore.ipynb`: arco de objetivos, EDA, limpieza, inferencia, distribución, casos difíciles, auditoría manual de 16 y recomendaciones.
  - `src/app.py`: pipeline de inferencia batch y CSV enriquecido; modelo fijado al commit inmutable `8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d`.
  - `data/processed/reviews_with_sentiment.csv`: 500 registros con estrellas predichas, banda, confianza, nombre y revisión.
  - Carga de modelo única en CPU; bandas 1–2 negativa, 3 neutral y 4–5 positiva.
- **Conceptos clave:**
  - Integración de modelo pretrained fijado para reproducibilidad, sin subir pesos.
  - Desajuste de dominio producto vs. servicios: 16 reseñas rating 4–5 fueron etiquetadas negativas y mostraron frases positivas/mixtas.
  - Inferencia por lotes permite cargar el modelo una vez y procesar la colección completa eficientemente.
- **Comandos que conviene recordar:** `.venv/bin/python src/app.py`; `.venv/bin/jupyter nbconvert --to notebook --execute src/explore.ipynb --output explore.executed.ipynb`.
- **Errores que aparecieron y cómo se resolvieron:** El notebook inicial no resolvía importaciones al ejecutarse desde la raíz; añadió detección de raíz y rutas absolutas basadas en `Path`.
- **Dónde aplicarlo en el futuro:** Triage de comentarios, siempre con evaluación humana representativa del dominio y revisión de confianza/desacuerdos antes de tomar decisiones de cliente.
- **Criterios oficiales y evidencia:**

| Criterio | Evidencia |
|---|---|
| Notebook narrativo ejecutado con EDA, limpieza, resultados y conclusiones | `src/explore.ipynb`; 7 celdas ejecutadas con nbconvert. |
| Modelo pipeline y versión fijada | `src/app.py`: Hugging Face `pipeline()` y revisión inmutable. |
| 500 reseñas con inferencia | CSV de salida; 500 filas alineadas con el origen. |
| Modelo carga una vez | `build_sentiment_pipeline()` invocado una vez en `run_inference`, seguido por inferencia batch. |
| Distribución comparada con 4.5 | Notebook y salida: 82.4% positiva, 8.2% neutral, 9.4% negativa; rating humano medio 4.50. |
| Muestra manual y falsos negativos | Auditoría intencional de 16 reseñas; 16 rating 4–5/modelo 1–2 con ejemplos y hipótesis de dominio. |
| Script de producción y CSV | `src/app.py` ejecutado con éxito; escribe `data/processed/reviews_with_sentiment.csv`. |
| Dependencias fijadas | `requirements.txt` contiene versiones exactas. |
