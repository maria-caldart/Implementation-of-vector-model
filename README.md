# Implementación de un modelo de espacio vectorial (tf-idf) para la búsqueda sobre Cranfield

Notebook: `03cranfield-tfidf.ipynb`

## Objetivo
Implementar el **modelo de espacio vectorial** con pesos tf-idf, obtener listas **ordenadas** de documentos para cada consulta y evaluarlas con métricas de ranking (Precision@k, Recall@k, MAP y nDCG).

## Contenido
1. **Carga de datos** (`ir_datasets`, colección Cranfield).
2. **Preprocesamiento configurable** (`preprocesamiento(pre, documentos)` y `preprocesamiento_query`): cualquier combinación de `TOKENIZACION`, `LOWER_CASE_FOLDING`, `STOPWORD_REMOVAL` y `STEMMING`.
3. **Cálculo paso a paso de tf-idf**: frecuencias `f`, `tf` normalizado por la frecuencia máxima del documento, `df`, `idf` y pesos `w = tf·idf`; tabla con los 10 términos de mayor peso de un documento.
4. **Función `calculo_de_wdi(ext, docs)`** con cuatro variantes:
   - `RAW`: tf normalizado + idf = log2(N/df)
   - `LOG_SCALED`: tf = 1 + log2(f)
   - `SMOOTH`: idf suavizado
   - `PROBABILISTIC`: idf probabilístico
5. **Consultas** con pesos binarios, **similitud del coseno** y ranking de los *k* mejores (`calcular_k_relevantes`).
6. **Métricas** (`medir_prediccion`): Recall@k, Precision@k, MAP@k y nDCG@k con relevancia graduada (los juicios -1 aportan 0).
7. **Experimento** (k = 10): 4 niveles de preprocesamiento × 4 variantes de tf-idf, con gráficas.

## Resultados destacados
Mejor combinación: **tokenización + minúsculas + stopwords + stemming con `LOG_SCALED`**.

| Recall@10 | Precision@10 | MAP@10 | nDCG@10 |
|---|---|---|---|
| 0.357 | 0.214 | 0.212 | 0.305 |

El stemming es el paso de preprocesamiento que más aporta, y la variante `SMOOTH` rinde peor sin stopwords/stemming.

## Requisitos
```bash
pip install ir_datasets pandas nltk matplotlib
```
