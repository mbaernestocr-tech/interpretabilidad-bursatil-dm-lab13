# Interpretabilidad, monitoreo y transparencia de modelos bursátiles — Laboratorio 13 (Minería de Datos)

[![Licencia: CC BY 4.0](https://img.shields.io/badge/licencia-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![Notebooks ejecutados](https://img.shields.io/badge/notebooks-5%20ejecutados-brightgreen.svg)
![No es asesoría de inversión](https://img.shields.io/badge/no%20es-asesor%C3%ADa%20de%20inversi%C3%B3n-red.svg)

[![Tablero de transparencia del Sistema Web Integrado Investing AI, pestaña de fichas de modelos](figuras/tablero_1_fichas_de_modelos.png)](https://mbaernestocr-tech.github.io/interpretabilidad-bursatil-dm-lab13/)

**[▶ Abrir el tablero publicado en GitHub Pages](https://mbaernestocr-tech.github.io/interpretabilidad-bursatil-dm-lab13/)**

**ES** · Cinco notebooks de Python, ya ejecutados, que le dan al **Sistema Web Integrado Investing AI** su capa de **transparencia**: explican los modelos de **clasificación**, **regresión** y **optimización** de cartera (permutación, PDP/ICE/ALE, SHAP, Shapley y LIME), vigilan la **deriva** de los datos y dejan fichas de modelo, huellas SHA-256, registro de experimentos y auditoría. La regla que recorre todo el material: **ninguna explicación se muestra sin el desempeño del modelo frente a una referencia ingenua**, porque explicar un modelo no demuestra que acierte.

**EN** · Five executed Python notebooks that add a **transparency layer** to the *Investing AI* integrated web system: they explain the **classification**, **regression** and **portfolio-optimization** models (permutation importance, PDP/ICE/ALE, SHAP, Shapley values and LIME), monitor data **drift**, and produce model cards, SHA-256 fingerprints, experiment tracking and an audit log. One rule runs through everything: **no explanation is shown without the model's performance against a naive baseline**, because explaining a model does not show that it is right.

Material elaborado para el curso de Minería de Datos de la FISI-UNMSM (semestre 2026-II, Tema 14: Interpretabilidad, explicabilidad, monitoreo e implementación), por Ernesto D. Cancho-Rodríguez. Continúa el [Laboratorio 12 (clasificación)](https://github.com/mbaernestocr-tech/clasificacion-bursatil-dm-lab12): explica **esos mismos modelos**, con los mismos 28 activos, los mismos cuatro CSV (cierre del 19-nov-2026) y la misma semilla 2026.

## Contenido

- [Tablero en línea](#tablero-en-línea)
- [Resultados en una mirada](#resultados-en-una-mirada)
- [Notebooks](#notebooks)
- [Guías y presentación en PDF](#guías-y-presentación-en-pdf)
- [Figuras destacadas](#figuras-destacadas)
- [Datos de respaldo](#datos-de-respaldo)
- [Tablero y contrato de datos](#tablero-y-contrato-de-datos-tablero)
- [Diagramas UML](#diagramas-uml-diagramas-y-diagramas_misiones)
- [Scripts del trabajo grupal](#scripts-del-trabajo-grupal-scripts_grupales)
- [Cómo ejecutarlos](#cómo-ejecutarlos)
- [Entorno](#entorno-con-el-que-se-ejecutaron)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Alcance y advertencias](#alcance-y-advertencias)
- [Cómo citar y licencia](#cómo-citar-y-licencia)

## Tablero en línea

**[Abrir el tablero publicado (GitHub Pages)](https://mbaernestocr-tech.github.io/interpretabilidad-bursatil-dm-lab13/)** — abre con los datos cargados. Tiene siete pestañas:

| Pestaña | Qué muestra |
|---|---|
| Fichas de modelos | 7 modelos con su métrica, intervalo del 95 % (cuando aplica), referencia ingenua, veredicto y versión |
| Clasificación | Importancia SHAP global, importancia por permutación, SHAP agrupado, «¿por qué hoy?» y LIME con puerta de estabilidad |
| Regresión | SHAP de la volatilidad de las próximas 22 sesiones y su comparación con la persistencia |
| Optimización | Por activo: peso, aporte al retorno y al riesgo, Shapley del Sharpe, rango plausible del peso y prueba fuera de muestra |
| Recomendaciones | COMPRAR / MANTENER / EVITAR de 10 activos con sus razones y la advertencia de que la selección no se distingue del azar |
| Monitoreo | Semáforo, deriva por variable con umbrales calibrados y habilidad del modelo por trimestre |
| Auditoría | Reproducción de predicciones registradas, huellas de los datos, versiones y políticas de reentrenamiento |

Los datos van incrustados en la página (no consulta ningún servidor ni carga librerías externas), así que se ve igual al abrir el archivo en local. También permite **cargar otro JSON** del mismo contrato, por ejemplo el de un grupo. Es una **foto** con corte al 19-nov-2026, no un tablero en vivo, y no es asesoría de inversión.

| | |
|---|---|
| ![Pestaña de regresión del tablero: importancia SHAP y cascada de la volatilidad esperada](figuras/tablero_3_regresion.png) | ![Pestaña de optimización del tablero: pesos, riesgo, Shapley del Sharpe y prueba fuera de muestra](figuras/tablero_4_optimizacion.png) |
| *Regresión: por qué el modelo espera esa volatilidad.* | *Optimización: tres preguntas por activo y la prueba fuera de muestra.* |

## Resultados en una mirada

Los notebooks contrastan **tres mundos** con el mismo código: **ruido financiero**, **datos sintéticos** con estructura plantada (donde se conoce la verdad) y **datos reales con señal**. Las cifras siguientes salen de la ejecución de los notebooks (SPY salvo indicación; prueba desde el 9-may-2022; precios hasta el cierre del 19-nov-2026).

| Pregunta | Resultado | Referencia o contraste | Lectura |
|---|---|---|---|
| ¿Qué sostiene al clasificador de alta volatilidad? (Gradient Boosting, AUC **0,840**) | Barajar el VIX resta **0,219** de AUC | La siguiente variable (Parkinson) resta 0,021 | El modelo depende sobre todo del VIX |
| ¿La importancia por impureza dice la verdad? (sintético) | Una columna **inútil** (`ruido_id`) recibe 0,165 | Una señal binaria útil recibe 0,035 | En la prueba, la permutación de la inútil es −0,003: la impureza engaña |
| ¿Un modelo sin señal también «explica»? (¿sube SPY en 5 sesiones? Gradient Boosting, AUC de prueba **0,524**) | Aun así reparte importancia: `vol_66` recibe 0,250 por impureza | En entrenamiento el AUC era 0,901; la logística llega a 0,497 en la prueba | Hay barras, pero casi no hay nada que explicar |
| ¿Por qué «alta volatilidad» el 19-nov? | P = **0,871**; el VIX aporta +1,756 de 1,906 en log-odds (base −0,974) | Logística: P = 0,889 | Las contribuciones SHAP suman la predicción (error 2 × 10⁻¹⁵) |
| ¿La regresión de volatilidad supera a la persistencia? | MAE **15,6 %** menor | IC 95 %: de −3,9 % a 36,6 % | Sin señal demostrada: el intervalo incluye 0 |
| ¿SHAP avisa si el regresor no sirve? (retorno a 22 sesiones) | R² = **−0,25** y aun así entrega razones | R² de predecir la media: −0,002 | SHAP explica el modelo, no la realidad |
| ¿La cartera de máximo Sharpe sirve fuera de muestra? | Sharpe 1,31 al estimar y **0,87** fuera | 1/N: 0,99 fuera | No supera a repartir por igual |
| ¿Dicen lo mismo el clasificador y el optimizador? | KO: **EVITAR** y a la vez **30 %** de peso | Preguntas, horizontes y ventanas distintas | No es un error, pero el sistema debe decirlo |
| ¿Cuándo es fiable LIME? | Día del corte: R² local **0,845** | Día tranquilo (21-may-2024): R² 0,154 | La puerta de estabilidad oculta la segunda explicación |
| ¿Basta vigilar la deriva de los datos? (sintético, deriva de concepto) | AUC cae de **0,873 a 0,273** | PSI de las variables ≤ 0,006 | Sin medir el desempeño, la falla pasa inadvertida |
| ¿Sirve la regla fija PSI > 0,25 con el VIX? | La superan el **100 %** de los trimestres de entrenamiento | Umbral calibrado (percentil 95): 6,82 | En series persistentes el umbral se calibra con su historia |
| ¿La deriva anunció la degradación? (18 trimestres reales) | **3** degradaciones sin ninguna alarma | 2 falsas alarmas | No la anunció de forma fiable. Estado al corte: **VERDE**, que no significa mercado en calma |

## Notebooks

| # | Notebook | Pregunta que responde | Técnicas | Colab |
|---|---|---|---|---|
| 1 | [`26.11.27.Lab13-G1_Importancia_PDP_ICE_ejecutado.ipynb`](notebooks/26.11.27.Lab13-G1_Importancia_PDP_ICE_ejecutado.ipynb) | ¿Qué variables sostienen al modelo y cuándo la importancia engaña? | Impureza y permutación (individual y agrupada), PDP, ICE, PDP 2D, ALE | [Abrir](https://colab.research.google.com/github/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13/blob/main/notebooks/26.11.27.Lab13-G1_Importancia_PDP_ICE_ejecutado.ipynb) |
| 2 | [`26.11.27.Lab13-G2_SHAP_Clas_Reg_Opt_ejecutado.ipynb`](notebooks/26.11.27.Lab13-G2_SHAP_Clas_Reg_Opt_ejecutado.ipynb) | ¿Por qué esta predicción, esta cartera y esta recomendación? | Shapley desde cero, TreeSHAP y SHAP lineal, SHAP agrupado, regresión, riesgo de Euler, Shapley del Sharpe, sensibilidad de la cartera | [Abrir](https://colab.research.google.com/github/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13/blob/main/notebooks/26.11.27.Lab13-G2_SHAP_Clas_Reg_Opt_ejecutado.ipynb) |
| 3 | [`26.11.27.Lab13-G3_LIME_Estabilidad_ejecutado.ipynb`](notebooks/26.11.27.Lab13-G3_LIME_Estabilidad_ejecutado.ipynb) | ¿Cuándo se puede creer en una explicación de LIME? | LIME, fidelidad R², estabilidad entre semillas, ancho del núcleo, pendiente frente a contribución | [Abrir](https://colab.research.google.com/github/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13/blob/main/notebooks/26.11.27.Lab13-G3_LIME_Estabilidad_ejecutado.ipynb) |
| 4 | [`26.11.27.Lab13-G4_Deriva_Monitoreo_ejecutado.ipynb`](notebooks/26.11.27.Lab13-G4_Deriva_Monitoreo_ejecutado.ipynb) | ¿Cambió el mercado? ¿La deriva anuncia que el modelo dejó de servir? | PSI, Kolmogórov-Smirnov, Jensen-Shannon, deriva de concepto, 28 activos por trimestre, umbrales calibrados, habilidad Brier, semáforo | [Abrir](https://colab.research.google.com/github/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13/blob/main/notebooks/26.11.27.Lab13-G4_Deriva_Monitoreo_ejecutado.ipynb) |
| 5 | [`26.11.27.Lab13-G5_MLOps_Transparencia_ejecutado.ipynb`](notebooks/26.11.27.Lab13-G5_MLOps_Transparencia_ejecutado.ipynb) | ¿Cómo se registra, audita y publica todo lo anterior? | Huellas SHA-256, fichas con *bootstrap* por bloques, JSONL y MLflow, políticas de reentrenamiento, auditoría, contrato JSON, tablero, GitHub Actions y Pages | [Abrir](https://colab.research.google.com/github/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13/blob/main/notebooks/26.11.27.Lab13-G5_MLOps_Transparencia_ejecutado.ipynb) |

La progresión va de la explicación global a la implementación. **Ejecute G1 a G4 antes de G5**: la quinta guía reúne los cuatro archivos `t14_g*.json` que escriben las anteriores (la carpeta ya trae una copia de ellos).

## Guías y presentación en PDF

Las cinco guías de laboratorio (`guias_pdf/`, versión v2P) acompañan una a una a los notebooks:

| Guía (PDF) | Tema | Páginas | Notebook |
|---|---|---|---|
| [Guía 1](guias_pdf/26.11.27.Lab13-G1.v2P_Importancia_PDP_ICE__W13.DataMining.pdf) | Importancia de características, PDP, ICE y ALE en Investing AI | 28 | [G1](notebooks/26.11.27.Lab13-G1_Importancia_PDP_ICE_ejecutado.ipynb) |
| [Guía 2](guias_pdf/26.11.27.Lab13-G2.v2P_SHAP_Clas_Reg_Opt_W13.Data.Mining.Cancho.pdf) | Shapley y SHAP para clasificación, regresión y optimización | 32 | [G2](notebooks/26.11.27.Lab13-G2_SHAP_Clas_Reg_Opt_ejecutado.ipynb) |
| [Guía 3](guias_pdf/26.11.27.Lab13-G3.v2P_LIME_Estabilidad_W14.Data.Mining.Cancho-Rodríguez.pdf) | LIME, fidelidad y estabilidad de las explicaciones locales | 19 | [G3](notebooks/26.11.27.Lab13-G3_LIME_Estabilidad_ejecutado.ipynb) |
| [Guía 4](guias_pdf/26.11.27.Lab13-G4.v2P_Deriva_Monitoreo_W14.Data.Mining.Ernesto.Cancho.pdf) | Deriva de datos y monitoreo del desempeño en el mercado real | 21 | [G4](notebooks/26.11.27.Lab13-G4_Deriva_Monitoreo_ejecutado.ipynb) |
| [Guía 5](guias_pdf/26.11.27.Lab13-G5.v2P_MLOps_Transparencia_W14.Data.Mining.ECR.pdf) | MLOps ligero e implementación de la transparencia en Investing AI | 22 | [G5](notebooks/26.11.27.Lab13-G5_MLOps_Transparencia_ejecutado.ipynb) |

**Presentación de la clase:** [`26.11.27.DM_S14_Interpretabilidad_InvestingAI.pdf`](presentacion/26.11.27.DM_S14_Interpretabilidad_InvestingAI.pdf) (312 láminas). Las láminas rotuladas «pantalla de referencia» muestran una réplica docente cuyo código no está en este repositorio.

## Figuras destacadas

Figuras producidas por los notebooks (con la foto de datos de este repositorio):

| | |
|---|---|
| ![Importancia por permutación del clasificador de alta volatilidad: domina el VIX](figuras/g1_importancia_por_permutacion.png) | ![ALE frente a PDP centrado para el VIX](figuras/g1_ale_frente_a_pdp_vix.png) |
| *G1 · Barajar el VIX es lo que más daña al modelo.* | *G1 · Efecto del VIX: ALE y PDP centrado.* |
| ![Resumen SHAP del clasificador de alta volatilidad en la prueba](figuras/g2_resumen_shap_volatilidad.png) | ![Cascada SHAP que explica la predicción del 19 de noviembre](figuras/g2_cascada_shap_por_que_hoy.png) |
| *G2 · SHAP global: dirección y tamaño de cada variable.* | *G2 · «¿Por qué hoy?»: de la probabilidad base a la predicción.* |
| ![Peso, riesgo de Euler y Shapley del Sharpe de cada activo](figuras/g2_transparencia_del_optimizador.png) | ![Dispersión de los pesos de LIME entre semillas con 200 y 5000 muestras](figuras/g3_lime_dispersion_por_semilla.png) |
| *G2 · Optimizador: peso, riesgo y valor son preguntas distintas.* | *G3 · LIME cambia con la semilla; con más muestras se estabiliza.* |
| ![Mapa de deriva trimestral de 28 activos](figuras/g4_mapa_de_deriva_28_activos.png) | ![Alarmas de deriva frente a la habilidad Brier trimestral](figuras/g4_deriva_frente_a_desempeno.png) |
| *G4 · Deriva del mercado real: 28 activos por trimestre.* | *G4 · Las alarmas de deriva no anticipan de forma fiable la degradación.* |

## Datos de respaldo

Cada notebook usa **primero** los cuatro CSV de su carpeta (las cifras coinciden entonces con las de las guías); si no están, descarga los precios con `yfinance` (las cifras pueden moverse en centésimas si Yahoo revisó precios históricos). Los CSV ya están en `notebooks/`:

| Archivo | Contenido | SHA-256 (primeros 16) |
|---|---|---|
| `26.11.20.cierres_ajustados_28_activos_2010-01-04_2026-11-19.csv` | Cierres ajustados de 28 activos (índices, ETF sectoriales, acciones, mineras y VIX), 2010-01-04 a 2026-11-19 | `986a3d9e2c9dfdb3` |
| `26.11.20.altos_ajustados_28_activos_2010-01-04_2026-11-19.csv` | Máximos diarios ajustados | `c9b6475acda250d1` |
| `26.11.20.bajos_ajustados_28_activos_2010-01-04_2026-11-19.csv` | Mínimos diarios ajustados | `553269b8171320c5` |
| `26.11.20.volumenes_28_activos_2010-01-04_2026-11-19.csv` | Volúmenes | `40c2254ea3f8b2f7` |

Son los **mismos cuatro archivos** del Laboratorio 12. Sus huellas son las que muestra la pestaña **Auditoría** del tablero: puede comprobarlas con `sha256sum` (Linux y macOS) o `Get-FileHash` (Windows).

Los datos provienen de Yahoo Finance y se incluyen solo con fines educativos y de reproducibilidad. **No** están cubiertos por la licencia de este repositorio: los términos de uso de Yahoo rigen su redistribución.

## Tablero y contrato de datos (`tablero/`)

El tablero no calcula nada: pinta un JSON con el contrato `investing-ai-transparencia/1.0` (fichas, explicaciones, optimización, recomendaciones, monitoreo y auditoría). Separar el cálculo (Python) de la presentación (HTML) es lo que permite publicarlo en un sitio estático.

| Archivo | Qué es |
|---|---|
| [`09_Tablero_Transparencia_InvestingAI.html`](tablero/09_Tablero_Transparencia_InvestingAI.html) ([en línea](https://mbaernestocr-tech.github.io/interpretabilidad-bursatil-dm-lab13/)) | Tablero de un solo archivo con los datos incrustados. **No requiere Internet** y sigue prácticas de accesibilidad (pestañas ARIA, tablas alternativas a los gráficos, texto y tramas además del color). Se abre con doble clic. |
| [`investing_ai_transparencia.json`](tablero/investing_ai_transparencia.json) | Datos del tablero (salida de la Guía 5, corte 19-nov-2026). |
| [`validar_contrato_transparencia.py`](tablero/validar_contrato_transparencia.py) | Validador sin dependencias: comprueba la estructura, que cada explicación tenga su ficha y que las contribuciones sumen la predicción. |
| [`panel_transparencia.js`](tablero/panel_transparencia.js) | El componente que pinta las siete pestañas; se puede integrar en una web propia. |
| [`plantilla_tablero.html`](tablero/plantilla_tablero.html) | Plantilla con la que la Guía 5 genera el tablero. |

```bash
python tablero/validar_contrato_transparencia.py tablero/investing_ai_transparencia.json
```

## Diagramas UML (`diagramas/` y `diagramas_misiones/`)

Once diagramas escritos en [PlantUML](https://plantuml.com/) (`.puml`) y renderizados a imagen (`.png`), con **cuerpos blancos y trazo negro para imprimirlos**: siete de la capa de transparencia del sistema y cuatro de las misiones del trabajo grupal. En GitHub, cada PNG se amplía al abrirlo.

| Diagrama | Qué muestra | Imagen | Código |
|---|---|---|---|
| S1 · Casos de uso | Actores y casos de uso de la capa de transparencia | [PNG](diagramas/26.11.27.S1_UML_Casos_de_Uso_Transparencia.png) | [`.puml`](diagramas/26.11.27.S1_UML_Casos_de_Uso_Transparencia.puml) |
| S2 · Componentes | De los datos al tablero publicado | [PNG](diagramas/26.11.27.S2_UML_Componentes_Transparencia.png) | [`.puml`](diagramas/26.11.27.S2_UML_Componentes_Transparencia.puml) |
| S3 · Clases | Modelo de explicabilidad con aditividad verificable | [PNG](diagramas/26.11.27.S3_UML_Clases_Explicabilidad.png) | [`.puml`](diagramas/26.11.27.S3_UML_Clases_Explicabilidad.puml) |
| S4 · Secuencia | Puerta de estabilidad y fidelidad antes de mostrar una razón | [PNG](diagramas/26.11.27.S4_UML_Secuencia_Puerta_Estabilidad.png) | [`.puml`](diagramas/26.11.27.S4_UML_Secuencia_Puerta_Estabilidad.puml) |
| S5 · Actividades | Semáforo de monitoreo (PSI calibrado y desempeño) | [PNG](diagramas/26.11.27.S5_UML_Actividades_Semaforo.png) | [`.puml`](diagramas/26.11.27.S5_UML_Actividades_Semaforo.puml) |
| S6 · Despliegue | GitHub Actions y GitHub Pages | [PNG](diagramas/26.11.27.S6_UML_Despliegue_Pages_Actions.png) | [`.puml`](diagramas/26.11.27.S6_UML_Despliegue_Pages_Actions.puml) |
| S7 · Actividades | Ninguna explicación sin desempeño | [PNG](diagramas/26.11.27.S7_UML_Actividades_Explicacion_Honesta.png) | [`.puml`](diagramas/26.11.27.S7_UML_Actividades_Explicacion_Honesta.puml) |
| Misión 1 · Actividades | Explicar la clasificación del portafolio del grupo | [PNG](diagramas_misiones/26.11.27.M1_UML_Actividades.png) | [`.puml`](diagramas_misiones/26.11.27.M1_UML_Actividades.puml) |
| Misión 2 · Componentes | Explicar la regresión (volatilidad y retorno) | [PNG](diagramas_misiones/26.11.27.M2_UML_Componentes.png) | [`.puml`](diagramas_misiones/26.11.27.M2_UML_Componentes.puml) |
| Misión 3 · Secuencia | Explicar la optimización del portafolio | [PNG](diagramas_misiones/26.11.27.M3_UML_Secuencia.png) | [`.puml`](diagramas_misiones/26.11.27.M3_UML_Secuencia.puml) |
| Misión 4 · Despliegue | Monitoreo, auditoría y publicación del grupo | [PNG](diagramas_misiones/26.11.27.M4_UML_Despliegue.png) | [`.puml`](diagramas_misiones/26.11.27.M4_UML_Despliegue.puml) |

> El diagrama de despliegue (S6) y el flujo de GitHub Actions que se imprime en la Guía 5 son el **diseño** que cada grupo implementa en su propio sistema. Este repositorio publica el tablero con GitHub Pages desde la rama `main` y no incluye flujos propios de GitHub Actions: solo corre el flujo interno con el que GitHub publica Pages.

![Diagrama de casos de uso de la capa de transparencia](diagramas/miniaturas/diagramas_26.11.27.S1_UML_Casos_de_Uso_Transparencia_mini.png)

![Diagrama de componentes de la capa de transparencia](diagramas/miniaturas/diagramas_26.11.27.S2_UML_Componentes_Transparencia_mini.png)

![Diagrama de clases del modelo de explicabilidad](diagramas/miniaturas/diagramas_26.11.27.S3_UML_Clases_Explicabilidad_mini.png)

![Diagrama de secuencia de la puerta de estabilidad y fidelidad](diagramas/miniaturas/diagramas_26.11.27.S4_UML_Secuencia_Puerta_Estabilidad_mini.png)

![Diagrama de actividades del semáforo de monitoreo](diagramas/miniaturas/diagramas_26.11.27.S5_UML_Actividades_Semaforo_mini.png)

![Diagrama de despliegue con GitHub Actions y GitHub Pages](diagramas/miniaturas/diagramas_26.11.27.S6_UML_Despliegue_Pages_Actions_mini.png)

![Diagrama de actividades: ninguna explicación sin desempeño](diagramas/miniaturas/diagramas_26.11.27.S7_UML_Actividades_Explicacion_Honesta_mini.png)

Para regenerarlos desde el código: `plantuml -tpng diagramas/*.puml diagramas_misiones/*.puml`.

## Scripts del trabajo grupal (`scripts_grupales/`)

Cuatro scripts parametrizados por los tickers del grupo, una misión cada uno: `m1_explicar_clasificacion.py`, `m2_explicar_regresion.py`, `m3_explicar_optimizacion.py` (de 4 a 12 activos) y `m4_monitoreo_y_publicacion.py` (une las tres salidas, valida el contrato y arma el tablero del grupo), más `comun_t14.py` y el validador. Son el **punto de partida** para extender el [Sistema Web Integrado Investing AI](https://github.com/mbaernestocr-tech/ernesto-investing-ai-equipo-a); la integración en el sistema web la hace cada grupo.

```bash
cd scripts_grupales
cp ../notebooks/*.csv ../tablero/panel_transparencia.js ../tablero/plantilla_tablero.html .
python m1_explicar_clasificacion.py QQQ,BVN,SCCO,AAPL,JPM
python m2_explicar_regresion.py QQQ,BVN
python m3_explicar_optimizacion.py BVN,FSM,SCCO,BHP,B,AAPL,JPM,XOM,KO,PFE
python m4_monitoreo_y_publicacion.py QQQ      # genera tablero_grupo.html
```

Los archivos que generan al ejecutarse están en `.gitignore`.

## Cómo ejecutarlos

```bash
git clone https://github.com/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13.git
cd interpretabilidad-bursatil-dm-lab13
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
jupyter lab
```

**En Google Colab**, el botón de la tabla abre solo el notebook. Para que encuentre los datos y los archivos de apoyo, inserte al inicio una celda como esta:

```python
!git clone --depth 1 https://github.com/mbaernestocr-tech/interpretabilidad-bursatil-dm-lab13.git
%cd interpretabilidad-bursatil-dm-lab13/notebooks
!pip install shap==0.49.1 lime==0.2.0.1 mlflow-skinny==3.18.0 --quiet
```

Los notebooks **no se han ejecutado en Colab**; con versiones distintas de las librerías, algunas cifras pueden cambiar.

## Entorno con el que se ejecutaron

Python 3.10.11 · scikit-learn 1.3.1 · XGBoost 3.2.0 (con `n_jobs=1` para resultados repetibles) · SHAP 0.49.1 · LIME 0.2.0.1 · MLflow (mlflow-skinny) 3.18.0 · pandas 2.2.3 · numpy 1.26.4, en Windows con CPU, el 27-nov-2026.

**Comprobación de repetibilidad:** antes de publicar, los cinco notebooks se volvieron a ejecutar en orden sobre una copia limpia de `notebooks/` (en el mismo equipo y entorno) y las 1 275 cifras decimales comparadas de sus salidas coincidieron.

Dos notas de compatibilidad: con esta combinación, `shap.TreeExplainer` falla sobre XGBoost 3.2.0, por lo que los notebooks usan la contribución nativa de XGBoost (`pred_contribs=True`), que es TreeSHAP exacto; y MLflow 3.18 exige `MLFLOW_ALLOW_FILE_STORE=true` para registrar en carpetas locales (la Guía 5 lo define).

## Estructura del repositorio

```text
interpretabilidad-bursatil-dm-lab13/
├── index.html            redirige al tablero (GitHub Pages)
├── notebooks/            5 notebooks ejecutados + 4 CSV + archivos de apoyo de la Guía 5
├── guias_pdf/            5 guías de laboratorio en PDF (v2P)
├── presentacion/         presentación de la clase en PDF
├── figuras/              8 figuras de los notebooks + 4 capturas del tablero
├── diagramas/            7 UML del sistema (.puml y .png) + miniaturas/
├── diagramas_misiones/   4 UML de las misiones del trabajo grupal (.puml y .png)
├── tablero/              tablero HTML sin Internet, JSON, validador, componente y plantilla
├── scripts_grupales/     4 scripts de misiones + comun_t14.py + validador
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Alcance y advertencias

- Material **educativo**. Nada de lo que contiene es asesoría de inversión; las señales COMPRAR / MANTENER / EVITAR ilustran una técnica, y el propio sistema muestra que la selección de activos no se distingue del azar.
- Una explicación describe **cómo decide el modelo**, no por qué se mueve el mercado, y no demuestra causalidad ni acierto.
- El semáforo VERDE significa que no hay alarma según la regla definida; no significa que el mercado esté en calma ni que el modelo vaya a acertar.
- Un resultado sobre datos sintéticos demuestra un mecanismo, no un hecho del mercado; los notebooks indican en cada caso qué datos usan.
- Parte del código y de los textos se elaboró con asistencia de IA generativa (Claude, de Anthropic); el material se publica bajo la responsabilidad del autor.

## Cómo citar y licencia

Use el botón «Cite this repository» de GitHub (archivo [`CITATION.cff`](CITATION.cff)).

© 2026 Ernesto D. Cancho-Rodríguez. Notebooks, código, diagramas y textos bajo [Creative Commons Atribución 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); el texto legal está en [`LICENSE`](LICENSE). Los datos de Yahoo Finance quedan fuera de esta licencia, como se explica arriba.
