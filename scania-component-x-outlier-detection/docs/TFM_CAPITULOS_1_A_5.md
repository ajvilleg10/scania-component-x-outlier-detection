**Detección no supervisada de outliers en series temporales multivariadas para mantenimiento predictivo en vehículos pesados**

# 1. Introducción

El mantenimiento de vehículos pesados depende cada vez más de la capacidad para analizar grandes volúmenes de información operacional y detectar cambios que puedan anticipar condiciones de degradación. Frente al mantenimiento correctivo, que actúa una vez producido el fallo, y al mantenimiento preventivo basado principalmente en intervalos predefinidos, el mantenimiento predictivo utiliza el comportamiento observado del activo para apoyar decisiones de inspección e intervención (Carvalho et al., 2019; Jardine et al., 2006; Mobley, 2002). En este contexto, la detección de outliers constituye una herramienta relevante porque permite identificar patrones que se apartan del comportamiento de referencia sin requerir necesariamente una etiqueta de fallo para cada observación.

El problema adquiere mayor complejidad cuando los datos se presentan como series temporales multivariadas. Una desviación relevante puede no manifestarse como un valor extremo en una única variable, sino como una alteración gradual, una combinación inusual entre señales o un cambio en la estructura temporal conjunta (Blázquez-García et al., 2021; Chandola et al., 2009). Además, los datos industriales suelen presentar ruido, valores faltantes, irregularidad temporal, alta dimensionalidad y una fuerte desproporción entre comportamiento habitual y eventos poco frecuentes. Estas características dificultan tanto el aprendizaje de una representación de normalidad como la evaluación posterior de los detectores.

El presente TFM utiliza **SCANIA Component X**, un dataset industrial real compuesto por lecturas operacionales multivariadas, información de reparaciones y especificaciones de vehículos pesados (Kharazian et al., 2025; Lindgren et al., 2025). Su interés para este trabajo reside en que permite estudiar detección de outliers sobre datos procedentes de una operación real y no sobre anomalías artificiales como fuente principal de evaluación. Sin embargo, la semántica de las referencias disponibles obliga a una interpretación cuidadosa: en validation y test, `class_label` expresa la proximidad temporal del último `readout` respecto del evento de fallo y no identifica directamente qué lectura o subsecuencia constituye una anomalía (Kharazian et al., 2025).

Esta diferencia plantea la pregunta central de la investigación. Si un vehículo se encuentra temporalmente más próximo a una reparación, **¿presentan sus señales operacionales una desviación suficientemente diferenciable para que un detector no supervisado le asigne un score de outlier mayor?** La respuesta no puede asumirse de antemano. Proximidad al fallo y outlierness operacional son conceptos relacionados potencialmente, pero no equivalentes. Por ello, las etiquetas oficiales se utilizan como referencia externa de evaluación y no como objetivo de entrenamiento de los detectores. La construcción del conjunto de referencia utiliza vehículos sin reparación observada en train; las etiquetas de validación permiten identificar referencias negativas y calibrar el umbral de decisión. Por ello, la función de aprendizaje es no supervisada respecto a las etiquetas de proximidad al fallo, mientras que el protocolo incluye decisiones asistidas por referencias externas.

Para estudiar esta cuestión se comparan tres enfoques no supervisados que representan criterios diferentes de atipicidad. El **LSTM Autoencoder** se utiliza como baseline profundo basado en error de reconstrucción secuencial; **USAD** incorpora una estrategia de reconstrucción adversarial diseñada específicamente para detección de anomalías multivariadas (Audibert et al., 2020); y **Anomaly Transformer** utiliza discrepancias entre asociaciones temporales aprendidas y asociaciones previas como parte de su criterio de anomalía (Xu et al., 2022). Como referencia clásica se incorpora **Isolation Forest** (Liu et al., 2008). Esta selección permite comparar formas distintas de construir un score de outlier sin convertir el problema en clasificación supervisada.

La naturaleza de las variables constituye un aspecto central del estudio. Los readouts incluyen contadores numéricos, predominantemente acumulativos, y grupos de bins que describen distribuciones operacionales. Esta estructura, junto con el muestreo irregular, hace necesario estudiar no solo los niveles registrados, sino también sus cambios entre observaciones. Se examinarán los contadores cuya evolución en train permita admitir incrementos y tasas relativas a `time_step`, así como los histogramas para los que resulte válida una representación proporcional. Se conservarán las lecturas originales en las representaciones combinadas, sin asignar magnitudes físicas a variables anonimizadas (Kharazian et al., 2025).

El preprocesamiento se orienta a preservar la magnitud de las desviaciones. Se emplea escalado robusto basado en mediana y rango intercuartílico, ajustado únicamente con el conjunto de entrenamiento de referencia, sin recortar las observaciones extremas. Esta elección no presupone que toda lectura extrema constituya una anomalía; busca evitar una pérdida irreversible de información antes de que el detector pueda evaluarla (Scikit-learn developers, s. f.-a, s. f.-b).

La investigación no se limita a comparar métricas finales. Se estudiará la cobertura de trayectorias, la longitud de ventana, el desplazamiento entre ventanas, las representaciones admitidas, el criterio de scoring y el umbral. La selección de hiperparámetros se realizará mediante un presupuesto común de búsqueda reproducible, con validación separada para seguimiento del aprendizaje, selección y calibración. Los ensayos se seleccionarán por sensibilidad frente a perturbaciones sintéticas controladas y una penalización por pérdida de cobertura, sin utilizar las etiquetas positivas de test ni sus métricas. Los candidatos finalistas se repetirán con tres semillas y el protocolo se fijará antes de evaluar test.

Dado que la referencia de SCANIA está asociada al último readout, la puntuación de la última ventana se adopta como criterio principal a nivel vehículo. Se analizarán agregadores alternativos para contrastar la importancia de la historia y de la recencia. Los controles positivos incluirán picos, cambios de nivel, deriva y desalineación temporal entre canales. Para contrastar H1 se reservará un control independiente de los ensayos utilizados durante la selección de hiperparámetros. Estas perturbaciones sirven como comprobación técnica, no como sustituto de las anomalías reales ni como prueba directa de degradación física.

La contribución del TFM se plantea, por tanto, como una **evaluación experimental reproducible de distintos criterios no supervisados de detección de outliers sobre SCANIA Component X**, organizada en tres preguntas contrastables: sensibilidad ante desviaciones controladas, desempeño comparativo de los detectores y asociación entre atipicidad reciente y proximidad al fallo. El objetivo no es proponer una arquitectura nueva ni demostrar a priori la superioridad de un modelo, sino determinar qué evidencia ofrecen los scores de outlier, cuánto dependen las conclusiones de las decisiones del protocolo y cuáles son las condiciones y limitaciones que deben considerarse al utilizar este dataset para detección de desviaciones operacionales asociadas al mantenimiento predictivo.

# 2. Objetivos

## 2.1. Objetivo general

Evaluar la eficacia de modelos no supervisados para detectar outliers en series temporales multivariadas de SCANIA Component X, analizando su relación con la proximidad a eventos de fallo en vehículos pesados.

## 2.2. Objetivos específicos

1. Evaluar la sensibilidad de los modelos no supervisados ante perturbaciones controladas en las series temporales.
2. Comparar el desempeño de LSTM Autoencoder, USAD y Anomaly Transformer mediante Average Precision, utilizando Isolation Forest como referencia clásica.
3. Analizar la asociación entre los scores de outlier de la última ventana y la proximidad temporal al fallo de los vehículos.

# 3. Marco teórico

## 3.1. Mantenimiento predictivo en entornos industriales

El mantenimiento predictivo busca anticipar condiciones de degradación o riesgo a partir del comportamiento observado de un activo, con el objetivo de planificar intervenciones antes de que se produzcan fallos que generen indisponibilidad, costes de reparación o impactos operacionales. A diferencia del mantenimiento correctivo, que interviene después del fallo, y del mantenimiento preventivo, que se apoya principalmente en intervalos programados, el mantenimiento predictivo utiliza información operacional para estimar cambios relevantes en el estado del sistema (Carvalho et al., 2019; Jardine et al., 2006; Mobley, 2002).

En vehículos pesados, esta perspectiva resulta especialmente relevante porque la operación se desarrolla bajo condiciones heterogéneas de carga, utilización, entorno y configuración. Por tanto, el comportamiento observado en los sensores no necesariamente sigue una única trayectoria homogénea. El análisis debe considerar múltiples variables y su evolución conjunta para distinguir cambios atribuibles al régimen normal de operación de aquellos que puedan requerir atención.

Detección, diagnóstico y pronóstico representan tareas relacionadas pero diferentes. La detección busca identificar comportamientos que se apartan de un patrón de referencia; el diagnóstico intenta establecer la naturaleza o causa del problema; y el pronóstico busca anticipar la evolución futura de la degradación o el tiempo restante hasta un evento (Jardine et al., 2006; Vachtsevanos et al., 2006). El presente TFM se concentra en la primera de estas tareas: **detección de outliers operacionales**. Por ello, no se pretende estimar directamente la vida útil remanente ni entrenar un clasificador de fallos.

## 3.2. Outliers en series temporales multivariadas

Un outlier puede definirse como una observación o patrón que se desvía de forma significativa del comportamiento esperado y cuya diferencia sugiere que ha sido generado por un mecanismo distinto del predominante (Aggarwal, 2017; Hawkins, 1980). En series temporales, la definición es más compleja porque una observación puede ser aparentemente normal si se considera de forma aislada y resultar atípica al analizar su contexto temporal o su relación con otras variables (Blázquez-García et al., 2021; Chandola et al., 2009).

La literatura distingue habitualmente anomalías puntuales, contextuales y colectivas. Las primeras corresponden a observaciones individuales inusuales; las segundas dependen del contexto en que aparece el dato; y las colectivas se manifiestan cuando una secuencia completa presenta un comportamiento diferente aunque sus observaciones individuales no sean necesariamente extremas (Chandola et al., 2009). Este último caso es especialmente importante en datos multivariados de vehículos, donde una desviación puede manifestarse como una alteración gradual o como una pérdida de coherencia entre señales.

En este TFM, el término **outlier temporal multivariado** se utiliza para describir una subsecuencia cuya estructura conjunta difiere del comportamiento aprendido como referencia. Esta definición es deliberadamente operacional: el detector genera un score de atipicidad a partir de los datos y no recibe durante el entrenamiento una etiqueta que indique qué ventana es anómala.

Esta distinción es crucial en SCANIA Component X. Las etiquetas de validation y test describen la proximidad temporal del último `readout` respecto del evento de fallo, pero no identifican directamente qué lectura o subsecuencia constituye una anomalía (Kharazian et al., 2025). En consecuencia, una referencia positiva no debe interpretarse automáticamente como un conjunto de ventanas anómalas. La evaluación estudia si existe una relación entre **outlierness operacional** y **proximidad al fallo**, pero no presupone que ambos conceptos sean equivalentes.

## 3.3. Detección no supervisada y aprendizaje del comportamiento de referencia

La detección de outliers puede abordarse con métodos supervisados, semisupervisados o no supervisados. Los métodos supervisados requieren ejemplos etiquetados de las clases objetivo, mientras que en detección no supervisada el modelo busca identificar estructuras poco frecuentes o inconsistentes sin utilizar dichas etiquetas como señal de optimización (Chandola et al., 2009; Zamanzadeh Darban et al., 2024).

En contextos industriales, la disponibilidad de ejemplos representativos de todas las condiciones defectuosas suele ser limitada. Además, las etiquetas pueden estar definidas a nivel de evento, vehículo o periodo de mantenimiento y no coincidir con la granularidad de cada observación temporal. Por estas razones, los enfoques basados en aprendizaje del comportamiento de referencia resultan atractivos: el detector aprende la estructura predominante de las señales y asigna scores más altos a los patrones que se apartan de ella.

Sin embargo, el aprendizaje sin etiquetas de anomalía por ventana no elimina las decisiones metodológicas. El desempeño puede variar significativamente según el preprocesamiento, la longitud de ventana, la función utilizada para construir el score, el criterio de agregación y el umbral final (Garg et al., 2022; Yahya et al., 2025). Por este motivo, el presente estudio no compara únicamente redes neuronales, sino **criterios completos de detección de outliers bajo un protocolo común**.

## 3.4. Reconstrucción secuencial y LSTM Autoencoder

Los autoencoders aprenden una representación interna de sus entradas y posteriormente intentan reconstruirlas. Cuando se entrenan principalmente con comportamiento de referencia, el error de reconstrucción puede utilizarse como indicador de desviación: patrones coherentes con lo aprendido tienden a reconstruirse con menor error, mientras que patrones diferentes pueden producir errores superiores (Sakurada & Yairi, 2014).

Para series temporales, las redes LSTM permiten incorporar dependencia secuencial mediante mecanismos de memoria y compuertas diseñados para mitigar problemas de gradientes presentes en redes recurrentes convencionales (Hochreiter & Schmidhuber, 1997; Pascanu et al., 2013). Los esquemas encoder-decoder con LSTM se han utilizado en detección multivariable de anomalías aprendiendo secuencias de referencia y utilizando posteriormente el error de reconstrucción como score (Malhotra et al., 2016).

En este estudio, el **LSTM Autoencoder se utiliza como baseline profundo de reconstrucción secuencial**. Su función es proporcionar una referencia metodológica frente a detectores específicamente diseñados para anomalías. Se consideran dos pérdidas de entrenamiento: MSE y Huber. Esta última mantiene un comportamiento cuadrático para residuos pequeños y lineal para residuos grandes (Huber, 1964), lo que puede limitar la influencia de observaciones extremas sobre el ajuste de pesos sin suprimirlas de los datos. El criterio de inferencia se mantiene como error cuadrático medio de reconstrucción en ambas condiciones, para distinguir la pérdida de entrenamiento del score de atipicidad.

## 3.5. Reconstrucción adversarial y USAD

USAD (*UnSupervised Anomaly Detection on Multivariate Time Series*) fue propuesto por Audibert et al. (2020) como un método no supervisado específicamente orientado a series temporales multivariadas. El modelo utiliza un codificador compartido y dos decodificadores que participan en una estrategia adversarial de reconstrucción. La finalidad no es únicamente reducir el error sobre las observaciones de referencia, sino aumentar la capacidad del sistema para diferenciar patrones que no se ajustan a la representación aprendida.

A diferencia de un autoencoder convencional, donde el criterio de detección depende de una única reconstrucción, USAD genera reconstrucciones relacionadas mediante dos decodificadores y construye el score combinando sus errores. El esquema de entrenamiento modifica progresivamente el peso relativo de los términos de reconstrucción y adversariales a lo largo de las épocas (Audibert et al., 2020).

USAD resulta pertinente para este TFM por tres motivos. Primero, fue planteado explícitamente para detección no supervisada en series temporales multivariadas. Segundo, mantiene la lógica de aprender sobre comportamiento de referencia sin utilizar las etiquetas de test como target. Tercero, permite evaluar si las posibles limitaciones de un autoencoder recurrente convencional se deben al paradigma general de reconstrucción o si una formulación adversarial consigue producir un criterio de outlier más discriminativo.

## 3.6. Anomaly Transformer y discrepancia de asociaciones

Los mecanismos de atención permiten representar relaciones entre diferentes posiciones de una secuencia sin depender de una recurrencia estrictamente paso a paso (Vaswani et al., 2017). Sin embargo, utilizar un Transformer genérico no implica por sí mismo disponer de un criterio específico para detectar anomalías.

Anomaly Transformer fue desarrollado por Xu et al. (2022) específicamente para detección no supervisada de anomalías temporales. Su propuesta introduce el concepto de **Association Discrepancy**, basado en la diferencia entre dos tipos de asociación. La *series association* se obtiene mediante las relaciones aprendidas por el mecanismo de atención, mientras que la *prior association* representa una asociación local inducida mediante una distribución gaussiana. La discrepancia entre ambas se utiliza como señal adicional para distinguir comportamientos normales y anómalos.

El método incorpora además una estrategia minimax destinada a contrastar asociaciones de serie y asociaciones previas (Xu et al., 2022). En evaluación, la discrepancia se combina con el error de reconstrucción para construir el score de anomalía. Se utilizará una implementación adaptada al presupuesto computacional del proyecto, con atención de anomalías, prior gaussiano y objetivo minimax; no se afirmará una reproducción exacta de la arquitectura o del protocolo original. No se realizará point adjustment, dado que SCANIA no proporciona intervalos de anomalía verificados.

Anomaly Transformer se selecciona porque, a diferencia de un Transformer genérico utilizado únicamente como mecanismo de representación, incorpora un **criterio de entrenamiento y scoring diseñado específicamente para anomaly detection**. De esta forma, la comparación no evalúa la atención por sí misma, sino una formulación donde la discrepancia de asociaciones participa directamente en la definición del outlier.

## 3.7. Isolation Forest como baseline clásico

Isolation Forest es un método de detección de outliers basado en el principio de que las observaciones atípicas suelen requerir menos particiones aleatorias para ser aisladas que las observaciones frecuentes (Liu et al., 2008). A diferencia de los tres modelos principales, no aprende una reconstrucción secuencial ni una discrepancia de asociaciones.

Su inclusión tiene un propósito metodológico: proporcionar un baseline clásico con una lógica de detección diferente y comprobar si las dificultades observadas son exclusivas de los modelos profundos. Para aplicarlo a las ventanas temporales se requiere una representación vectorial compacta de cada secuencia, manteniendo posteriormente el mismo protocolo de agregación y evaluación a nivel vehículo.

Isolation Forest no se utiliza como sustituto de los métodos secuenciales, sino como referencia externa para contextualizar los resultados.

## 3.8. Evaluación de detectores bajo desbalance y etiquetas indirectas

La evaluación de outlier detection requiere diferenciar entre la calidad del ranking producido por el score y el comportamiento obtenido después de seleccionar un umbral. ROC-AUC evalúa la capacidad de ordenamiento a lo largo de distintos puntos de operación (Fawcett, 2006), mientras que Precision, Recall y F1-score dependen del umbral escogido.

En presencia de fuerte desbalance, PR-AUC resulta especialmente relevante porque refleja directamente el compromiso entre Precision y Recall sobre la clase minoritaria (Davis & Goadrich, 2006; Saito & Rehmsmeier, 2015). Accuracy puede ser elevada incluso cuando el detector no identifica ningún caso de interés; por ello, se conserva únicamente como métrica descriptiva y no como criterio principal de selección.

En este trabajo, la evaluación principal se realiza a nivel vehículo porque la referencia oficial disponible no está definida para cada ventana individual. Los scores generados por las ventanas se agregan mediante estadísticos como media, mediana, máximo y percentiles. La comparación principal utiliza el score de la última ventana disponible, que termina en el último readout de cada vehículo. Esta decisión se fija por la semántica de `class_label`, no por resultados de test. Se contrastará con media, mediana, máximo, percentiles 90, 95 y 99, media de las últimas tres ventanas disponibles, media ponderada por recencia y tendencia del score sobre el índice normalizado de ventanas. Estas alternativas responden a preguntas distintas: atipicidad reciente, persistencia, intensidad máxima o evolución. La ponderación y la tendencia se definen por orden de ventana, no por una unidad física de tiempo.

Asimismo, las cinco clases temporales originales se mantienen para un análisis complementario. Este análisis permite estudiar si los scores cambian de manera sistemática cuando el último `readout` se encuentra más próximo al fallo. La ausencia de una tendencia monotónica no demuestra que toda relación sea inexistente; indica que el detector y las representaciones analizadas no proporcionan evidencia suficiente de ese gradiente. Se reportará el número de vehículos por clase, porque la escasez de referencias positivas limita la precisión de las estimaciones.

La métrica denominada PR-AUC se operacionaliza mediante Average Precision (AP). Su referencia de no discriminación es la prevalencia positiva de la población evaluada. ROC-AUC tiene como referencia de azar 0,5. Se fijarán los umbrales de clasificación en un subconjunto de validación independiente del utilizado para seguir el aprendizaje y seleccionar configuraciones, maximizando F1 para cada score. Las diferencias entre detectores se estimarán sobre los mismos vehículos mediante bootstrap estratificado, sin tratar las ventanas solapadas como observaciones independientes. La variabilidad entre semillas se informará por separado. Para contrastar la sensibilidad técnica se estimarán diferencias pareadas de scores entre ventanas originales y perturbadas, agrupadas por vehículo. Para comparar detectores se estimarán diferencias de Average Precision sobre la cohorte común. La asociación ordinal entre el score de la última ventana y las cinco clases se evaluará mediante el coeficiente de Spearman (Spearman, 1904). Los intervalos de confianza se estimarán mediante bootstrap por vehículo (Efron & Tibshirani, 1993), y los contrastes múltiples se ajustarán con el procedimiento de Holm (1979). Se empleará un nivel de significación de 0,05 y 1.000 réplicas bootstrap. La especificación de los contrastes, sus unidades de análisis y criterios de decisión se desarrollará en la metodología.

## 3.9. Preservación de valores extremos y escalado robusto

El preprocesamiento debe distinguir la corrección de registros inválidos de la eliminación de patrones estadísticamente poco frecuentes. Un valor no finito, una clave temporal inconsistente o un duplicado exacto requieren medidas de calidad de datos. En cambio, un valor extremo válido puede contener evidencia relevante para la detección. La winsorización sustituye observaciones situadas fuera de límites percentilares por dichos límites. Aunque puede reducir la influencia de extremos sobre una estimación, también asigna el mismo valor a lecturas de magnitudes diferentes dentro de una cola. Por tanto, se excluye del protocolo experimental.

El escalado robusto se basa en la transformación z = (x − mediana_train) / IQR_train, donde IQR_train = Q75_train − Q25_train. A diferencia de una transformación de recorte, se trata de una transformación afín con una escala positiva; preserva el orden y las diferencias relativas dentro de una variable. El ajuste de la mediana y de los cuantiles se limita al conjunto de entrenamiento de referencia. Si el rango intercuartílico es nulo o numéricamente degenerado, se utilizará el intervalo Q95 − Q05; si este también degenera, se recurre a una desviación estándar válida y, como último recurso, a una escala unitaria. Se registrará la regla utilizada por atributo. Se excluyen columnas constantes en train y se conservan las lecturas finitas, salvo controles de calidad previamente justificados (Scikit-learn developers, s. f.-a, s. f.-b).

La preservación de la magnitud no implica que todos los valores extremos sean informativos ni asegura mejor desempeño. La eficacia de los detectores se evaluará mediante perturbaciones controladas y referencias externas de proximidad al fallo.

## 3.10. Representación operacional de contadores, histogramas y tiempo irregular

SCANIA Component X reúne ocho contadores numéricos y seis histogramas operacionalmente anonimizados. La mayoría de sus contadores exhibe una naturaleza acumulativa; los histogramas comprimen distribuciones de señales en bins (Kharazian et al., 2025). Un detector que reciba únicamente los niveles puede capturar diferencias de historial o utilización, sin distinguir necesariamente un cambio reciente de comportamiento. Por ello se estudiará la evolución de los contadores conocidos en train antes de admitir transformaciones derivadas.

Para un contador admitido, el incremento entre observaciones consecutivas se define como Δx = x_t − x_(t−1); la tasa se define como Δx/Δt si la separación temporal es positiva. No se asignarán tasas a la primera observación, a pares faltantes ni a diferencias negativas de un contador admitido. Estas últimas se registrarán como posibles reinicios y no se interpretarán automáticamente como reparaciones. Los valores derivados ausentes se tratarán con la misma política train-only de imputación. Las representaciones combinadas conservan las variables originales.

Para cada grupo de histogramas validado, se podrán añadir proporciones calculadas mediante la división de cada bin por la suma de los bins de su grupo. Se exige una fila completa, no negativa y con suma positiva. Estas proporciones permiten examinar la composición relativa, sin presumir la semántica física de los bins ni eliminar los niveles originales. El diagnóstico de admisibilidad se realiza sobre train, con reglas explícitas de suficiencia y consistencia; no se seleccionan las columnas a partir de métricas de test.

El número de lecturas de una ventana no equivale a una duración constante. La variable `delta_time_step` permite que el detector disponga de información sobre los intervalos observados; su inclusión se trata como decisión experimental. Las ventanas siempre permanecen dentro del mismo vehículo y la última se ancla al último readout, incluso cuando el desplazamiento regular no coincida exactamente con ese extremo.

## 3.11. Optimización de hiperparámetros, controles positivos y reproducibilidad

La comparación de detectores requiere que las decisiones de configuración no se deduzcan de la partición destinada a la evaluación final. Optuna permite definir espacios de búsqueda por modelo y registrar los ensayos; el muestreo mediante Tree-structured Parzen Estimator (TPE) dirige la exploración a partir de resultados previos. Hyperband distribuye recursos entre candidatos y permite interrumpir ensayos neuronales poco prometedores (Akiba et al., 2019; Li et al., 2018). Estas estrategias buscan buenas configuraciones dentro de un presupuesto, sin garantizar el óptimo global.

El criterio de selección se fundamentará en la capacidad de ranking sobre perturbaciones sintéticas de picos, cambios de nivel y deriva, promediando ROC-AUC en magnitudes de 1, 3 y 5 unidades de la escala transformada y penalizando la reducción de cobertura respecto a la ventana mínima. Se añadirá una prueba de desalineación circular de canales que conserva sus distribuciones marginales; se informará separadamente porque puede no modificar la representación compacta de Isolation Forest. Las perturbaciones son proxies en espacio transformado, no simulaciones validadas de un fallo físico. En particular, las alteraciones de niveles pueden no conservar toda la coherencia con variables derivadas y una unidad escalada no representa la misma magnitud física entre escaladores. Por ello sus métricas se interpretarán junto a los resultados externos, no como evidencia directa de mantenimiento predictivo.

Se separará validation por vehículo en tres subconjuntos disjuntos: seguimiento del entrenamiento (40 %), selección sintética (30 %) y calibración (30 %). Los detectores se ajustarán con train; las referencias negativas de los dos primeros subconjuntos se emplearán para early stopping y controles de selección, respectivamente. La calibración empleará ambas referencias para fijar umbrales. Los candidatos finalistas se confirmarán mediante tres semillas y la evaluación final se realizará con parámetros congelados. La partición oficial de test ha sido consultada con anterioridad a la fijación de este protocolo; por ello, la evaluación no constituye una confirmación históricamente ciega. Esta limitación no autoriza ajustes retrospectivos.

---

# 4. Estado del arte

## 4.1. Evolución de la detección de anomalías en series temporales multivariadas

La detección de anomalías en series temporales ha evolucionado desde métodos estadísticos y de distancia hacia modelos capaces de representar relaciones no lineales y dependencias temporales complejas. Las revisiones de Blázquez-García et al. (2021), Zamanzadeh Darban et al. (2024) y Wang et al. (2025) muestran una diversidad considerable de enfoques, entre ellos reconstrucción, predicción, modelos probabilísticos, redes recurrentes, Transformers y estrategias híbridas.

Estas revisiones coinciden en que no existe un detector universalmente superior. La comparación depende de la naturaleza del patrón anómalo, la granularidad de las etiquetas, el desbalance, la dimensionalidad, la longitud de las secuencias y la forma de construir el score. Mejri et al. (2024) refuerzan esta idea al mostrar que las diferencias entre detectores pueden cambiar de manera importante según el dataset y el protocolo de evaluación.

En consecuencia, una comparación metodológicamente útil debe mantener constantes las decisiones externas al detector siempre que sea posible. Esta premisa orienta el presente TFM: los modelos principales utilizan las mismas particiones, reglas de preprocesamiento y búsqueda, métricas y criterios de evaluación; cada detector puede disponer de una configuración seleccionada dentro del mismo presupuesto. La búsqueda de configuraciones y la evaluación final se mantienen separadas para preservar la comparabilidad de los criterios de detección.

## 4.2. Métodos basados en reconstrucción

Los autoencoders constituyen una de las familias más utilizadas en detección no supervisada de anomalías. Sakurada y Yairi (2014) mostraron el uso de autoencoders para aprender representaciones no lineales y detectar muestras con errores de reconstrucción elevados. Posteriormente, Malhotra et al. (2016) trasladaron esta lógica a datos multisensor mediante un LSTM encoder-decoder, incorporando explícitamente la estructura secuencial.

En aplicaciones industriales, Fathi et al. (2021) emplearon autoencoders para detectar condiciones anómalas en un robot delta, mostrando la utilidad del error de reconstrucción cuando los ejemplos defectuosos son limitados. Sin embargo, la literatura reciente advierte que el éxito de estos métodos no depende solo de la red: la definición del score, el preprocesamiento y el tamaño de ventana pueden cambiar significativamente el desempeño (Garg et al., 2022; Yahya et al., 2025).

Esta evidencia justifica conservar un LSTM Autoencoder como referencia, pero también motiva comparar criterios especializados que no dependan exclusivamente de un error de reconstrucción convencional.

## 4.3. Reconstrucción adversarial para detección multivariada

Audibert et al. (2020) propusieron USAD como un detector no supervisado para series temporales multivariadas. El método utiliza dos autoencoders relacionados mediante un esquema de entrenamiento adversarial. Frente a una única reconstrucción, el objetivo busca generar una dinámica que aumente la sensibilidad a entradas que no se comportan como las observaciones utilizadas para aprender la normalidad.

La relevancia de USAD para el presente estudio no radica únicamente en que utilice redes neuronales profundas, sino en que modifica el **criterio de aprendizaje de la anomalía**. Por ello, su comparación con LSTM Autoencoder permite evaluar si una formulación adversarial produce una separación distinta en SCANIA Component X bajo las mismas reglas de selección, datos de referencia, escalado principal y evaluación. Los parámetros específicos y la representación temporal pueden diferir cuando se seleccionen mediante el mismo protocolo.

## 4.4. Detectores basados en atención y asociación temporal

Los Transformers han dado lugar a diversos enfoques para series temporales. Tuli et al. (2022) presentaron TranAD, que combina atención, self-conditioning y entrenamiento adversarial para anomalías multivariadas. Wu et al. (2023) desarrollaron TimesNet como una arquitectura general para múltiples tareas de series temporales, mientras Yu (2024) propuso DTAAD combinando convoluciones temporales y atención.

Entre los métodos específicamente orientados a anomaly detection, Anomaly Transformer introduce una diferencia conceptual relevante. Xu et al. (2022) no utilizan la atención únicamente como mecanismo de representación, sino que derivan de ella una **association discrepancy** que forma parte del criterio de anomalía. Esta característica lo convierte en un candidato más adecuado para la pregunta de investigación del presente TFM que un Transformer Encoder genérico.

Para este TFM se priorizan detectores cuyo criterio de anomalía esté explícitamente definido. Por ello, Anomaly Transformer se utiliza como representante de los métodos basados en atención y asociación temporal, en lugar de emplear un Transformer genérico cuya función principal sea únicamente reconstruir la entrada.

## 4.5. Detección de anomalías en mantenimiento predictivo

El mantenimiento predictivo constituye un contexto natural para anomaly detection cuando se dispone de grandes volúmenes de comportamiento habitual y un número reducido de fallos confirmados. Davari et al. (2021) aplicaron deep learning y detección de anomalías a una unidad de producción de aire en el sector ferroviario. Fathi et al. (2021) utilizaron autoencoders en un robot industrial, y Pinciroli Vago et al. (2024) estudiaron predicción de fallos a partir de series multivariadas en un caso industrial.

Estos trabajos muestran que la utilidad práctica depende de algo más que obtener una métrica elevada. La granularidad temporal, la anticipación respecto del evento y el coste de falsas alarmas afectan la interpretación. Ghorbani et al. (2024), mediante PATE, resaltan precisamente la importancia de incorporar proximidad temporal al evaluar detección de anomalías en series.

SCANIA Component X presenta una dificultad adicional: la referencia oficial clasifica vehículos según la distancia temporal del último readout al fallo. Por tanto, la evaluación de outlier detection debe reconocer que dicha referencia expresa **riesgo temporal o proximidad**, pero no identifica directamente un intervalo anómalo.

## 4.6. Trabajos recientes sobre SCANIA Component X

Kharazian et al. (2025) publicaron SCANIA Component X como un dataset industrial real de series temporales multivariadas con datos operacionales, registros de reparación y especificaciones de vehículos. Los autores señalan su utilidad para clasificación, regresión, survival analysis y anomaly detection. El dataset constituye un recurso relevante por su escala, su origen industrial y su temporalidad irregular, pero también introduce dificultades como anonimización, histogramas de sensores, missingness y desbalance.

Entre los trabajos recientes sobre SCANIA Component X se encuentran estudios de **predicción supervisada y optimización de decisiones de mantenimiento**. Kim y Kim (2026) propusieron un framework LightGBM de dos etapas con aprendizaje sensible al coste para detectar fallos próximos y clasificar su severidad. Mraihi et al. (2026) evaluaron CNN, Transformer y TCN en una formulación binaria sensible al coste, optimizando el umbral según la matriz oficial de costes.

Estos trabajos son relevantes porque demuestran que las etiquetas del dataset pueden utilizarse con éxito en problemas supervisados de riesgo o fallo. Sin embargo, responden a una pregunta diferente de la planteada en este TFM: **si un detector entrenado sin utilizar `class_label` como target puede producir scores de outlier que se relacionen con la proximidad temporal al fallo**.

El alcance de este trabajo se delimita a comparar LSTM Autoencoder, USAD y una implementación adaptada de Anomaly Transformer bajo un protocolo común de detección no supervisada a nivel vehículo. No se formula una afirmación de ausencia universal de trabajos previos ni de novedad arquitectónica; la aportación reside en la evaluación reproducible de criterios de atipicidad, representaciones operacionales y decisiones de scoring.

## 4.7. Decisiones metodológicas como fuente de variabilidad

Garg et al. (2022) muestran que el rendimiento de los detectores multivariados puede cambiar de manera considerable debido al scoring y al posprocesamiento, aun sin modificar la arquitectura central. Yahya et al. (2025) también destacan la influencia de window size, thresholding y diseño experimental en métodos basados en reconstrucción.

Estas observaciones son especialmente relevantes para SCANIA Component X. Una ventana fija impone un número mínimo de lecturas y puede excluir una fracción importante de vehículos. Además, debido a que `time_step` no representa una frecuencia constante, dos ventanas con el mismo número de observaciones pueden cubrir duraciones diferentes. Finalmente, un score extremo aislado puede producir conclusiones distintas según se utilice máximo, media o un percentil como agregador.

Por ello, se considerarán ventanas de 5, 10, 20, 30, 40 y 50 lecturas, con desplazamientos de 1, 3, 5 o 10 lecturas cuando sean compatibles con su longitud. Un diagnóstico previo verificará la suficiencia de referencias de desarrollo y excluirá candidatos inviables mediante reglas definidas antes del entrenamiento. La optimización incorporará la cobertura de vehículos y comparará las configuraciones sobre una cohorte común. La búsqueda considerará también la variable temporal y las representaciones derivadas admitidas, manteniendo fijo el escalado robusto sin recorte.

El criterio principal de score se vincula al último readout, mientras que el percentil 95 y los demás agregadores constituyen comparaciones preespecificadas. La evaluación de un score por vehículo debe tener en cuenta que la referencia describe proximidad al fallo, no una etiqueta individual de anomalía. La elección de una arquitectura o de un score no se considera una mejora probada hasta observar sus resultados y su incertidumbre.

## 4.8. Brecha de investigación y contribución del TFM

La revisión del estado del arte muestra métodos maduros de reconstrucción, reconstrucción adversarial y atención específica para anomalías, así como un creciente interés por SCANIA Component X en problemas supervisados de mantenimiento predictivo. No obstante, permanece abierta la cuestión de si la proximidad temporal al fallo disponible en SCANIA puede ser recuperada indirectamente mediante **scores no supervisados de outlierness**, especialmente cuando la referencia oficial no señala qué subsecuencia concreta es anómala.

A partir de la literatura revisada, la comparación se diseña para evitar que la contribución quede reducida a enfrentar arquitecturas genéricas. En su lugar, se evalúan **criterios de outlier diferentes** bajo un protocolo homogéneo, lo que permite estudiar si la definición operacional de atipicidad modifica la relación entre los scores y las referencias temporales de SCANIA Component X:

- reconstrucción secuencial mediante LSTM Autoencoder;
- reconstrucción adversarial mediante USAD;
- discrepancia de asociaciones mediante Anomaly Transformer.

Isolation Forest se incorpora como baseline clásico mediante una representación de media y desviación estándar por variable de cada ventana. El trabajo examina además el valor de preservar extremos, incorporar cambios operacionales, seleccionar hiperparámetros con trazabilidad y alinear el score con el último readout. La comparación se complementa con controles sintéticos, sensibilidad de preprocesamiento y windowing, perfiles en las cinco clases originales, análisis de estabilidad por semilla e intervalos de confianza. Se emplearán PySpark para la preparación y Parquet para almacenar ventanas, mientras que PyTorch y scikit-learn ejecutarán los detectores por separado, de forma compatible con los recursos de Google Colab.

Por tanto, el aporte no se formula como la propuesta de una nueva arquitectura ni como la búsqueda retrospectiva de un modelo ganador. El aporte es una **evaluación experimental reproducible de distintos criterios de detección de outliers sobre un dataset industrial real**, orientada a determinar qué limitaciones provienen del detector y cuáles están relacionadas con la representación temporal, el scoring y la semántica de las referencias de SCANIA Component X.

---

# 5. Hipótesis

Las hipótesis se orientan a contrastar la sensibilidad de los detectores, su desempeño comparativo y la asociación entre la atipicidad operacional y la proximidad al fallo. Las referencias de SCANIA Component X no constituyen etiquetas de anomalía por ventana (Kharazian et al., 2025). Los contrastes se definirán antes de la evaluación final.

## 5.1. Hipótesis específicas

**H1.** Los modelos no supervisados asignan scores de outlier significativamente mayores a las ventanas con perturbaciones controladas que a sus ventanas originales.

**H2.** Al menos uno de los detectores especializados, USAD o Anomaly Transformer, obtiene una Average Precision significativamente superior a la de LSTM Autoencoder sobre las referencias positivas de SCANIA Component X.

**H3.** Existe una asociación positiva significativa entre los scores de outlier de la última ventana y la proximidad temporal al fallo de los vehículos.

---

# Referencias

Aggarwal, C. C. (2017). *Outlier analysis* (2nd ed.). Springer. https://doi.org/10.1007/978-3-319-47578-3

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). Association for Computing Machinery. https://doi.org/10.1145/3292500.3330701

Audibert, J., Michiardi, P., Guyard, F., Marti, S., & Zuluaga, M. A. (2020). USAD: UnSupervised anomaly detection on multivariate time series. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 3395–3404). Association for Computing Machinery. https://doi.org/10.1145/3394486.3403392

Blázquez-García, A., Conde, A., Mori, U., & Lozano, J. A. (2021). A review on outlier/anomaly detection in time series data. *ACM Computing Surveys, 54*(3), Article 56. https://doi.org/10.1145/3444690

Carvalho, T. P., Soares, F. A. A. M. N., Vita, R., Francisco, R. da P., Basto, J. P., & Alcalá, S. G. S. (2019). A systematic literature review of machine learning methods applied to predictive maintenance. *Computers & Industrial Engineering, 137*, Article 106024. https://doi.org/10.1016/j.cie.2019.106024

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing Surveys, 41*(3), Article 15. https://doi.org/10.1145/1541880.1541882

Davari, N., Veloso, B., Ribeiro, R. P., Pereira, P. M., & Gama, J. (2021). Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry. In *2021 IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA)* (pp. 1–10). IEEE. https://doi.org/10.1109/DSAA53316.2021.9564181

Davis, J., & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. In *Proceedings of the 23rd International Conference on Machine Learning* (pp. 233–240). Association for Computing Machinery. https://doi.org/10.1145/1143844.1143874

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall. https://doi.org/10.1201/9780429246593

Fathi, K., van de Venn, H. W., & Honegger, M. (2021). Predictive maintenance: An autoencoder anomaly-based approach for a 3 DoF delta robot. *Sensors, 21*(21), Article 6979. https://doi.org/10.3390/s21216979

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010

Garg, A., Zhang, W., Samaran, J., Ramasamy, S., & Foo, C.-S. (2022). An evaluation of anomaly detection and diagnosis in multivariate time series. *IEEE Transactions on Neural Networks and Learning Systems, 33*(6), 2508–2517. https://doi.org/10.1109/TNNLS.2021.3105827

Ghorbani, R., Reinders, M. J. T., & Tax, D. M. J. (2024). PATE: Proximity-aware time series anomaly evaluation. In *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining* (pp. 872–883). Association for Computing Machinery. https://doi.org/10.1145/3637528.3671971

Hawkins, D. M. (1980). *Identification of outliers*. Chapman and Hall. https://doi.org/10.1007/978-94-015-3994-4

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. https://doi.org/10.2307/4615733

Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics, 35*(1), 73–101. https://doi.org/10.1214/aoms/1177703732

Jardine, A. K. S., Lin, D., & Banjevic, D. (2006). A review on machinery diagnostics and prognostics implementing condition-based maintenance. *Mechanical Systems and Signal Processing, 20*(7), 1483–1510. https://doi.org/10.1016/j.ymssp.2005.09.012

Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O., & Andersson Reyna, O. (2025). SCANIA Component X dataset: A real-world multivariate time series dataset for predictive maintenance. *Scientific Data, 12*, Article 493. https://doi.org/10.1038/s41597-025-04802-6

Kim, S.-W., & Kim, Y. S. (2026). Two-stage LightGBM framework for cost-sensitive prediction of impending failures of Component X in Scania trucks. *Computers, Materials & Continua, 86*(3), 50. https://doi.org/10.32604/cmc.2025.073492

Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018). Hyperband: A novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research, 18*(185), 1–52. https://jmlr.org/papers/v18/16-558.html

Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z., & Magnússon, S. (2025). *SCANIA Component X dataset: A real-world multivariate time series dataset for predictive maintenance* (Version 3) [Data set]. Researchdata.se. https://doi.org/10.5878/bnh5-ka77

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17

Malhotra, P., Ramakrishnan, A., Anand, G., Vig, L., Agarwal, P., & Shroff, G. (2016). *LSTM-based encoder-decoder for multi-sensor anomaly detection* [Preprint]. arXiv. https://arxiv.org/abs/1607.00148

Mejri, N., Lopez-Fuentes, L., Roy, K., Chernakov, P., Ghorbel, E., & Aouada, D. (2024). Unsupervised anomaly detection in time-series: An extensive evaluation and analysis of state-of-the-art methods. *Expert Systems with Applications, 256*, Article 124922. https://doi.org/10.1016/j.eswa.2024.124922

Mobley, R. K. (2002). *An introduction to predictive maintenance* (2nd ed.). Butterworth-Heinemann. https://doi.org/10.1016/B978-0-7506-7531-4.X5000-3

Mraihi, A., Dimidov, V., Doorshi, R., & Khoshkangini, R. (2026). Cost-sensitive deep learning for Scania Component X: Minimising operational cost via asymmetric threshold optimisation. *PHM Society European Conference, 9*(1), 1–10. https://doi.org/10.36001/phme.2026.v9i1.4963

Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. In *Proceedings of the 30th International Conference on Machine Learning* (pp. 1310–1318). PMLR. https://proceedings.mlr.press/v28/pascanu13.html

Pinciroli Vago, N. O., Forbicini, F., & Fraternali, P. (2024). Predicting machine failures from multivariate time series: An industrial case study. *Machines, 12*(6), Article 357. https://doi.org/10.3390/machines12060357

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), Article e0118432. https://doi.org/10.1371/journal.pone.0118432

Sakurada, M., & Yairi, T. (2014). Anomaly detection using autoencoders with nonlinear dimensionality reduction. In *Proceedings of the MLSDA 2014 2nd Workshop on Machine Learning for Sensory Data Analysis* (pp. 4–11). Association for Computing Machinery. https://doi.org/10.1145/2689746.2689747

Scikit-learn developers. (s. f.-a). *Compare the effect of different scalers on data with outliers*. Scikit-learn. https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html

Scikit-learn developers. (s. f.-b). *RobustScaler*. Scikit-learn. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html

Spearman, C. (1904). The proof and measurement of association between two things. *The American Journal of Psychology, 15*(1), 72–101. https://doi.org/10.2307/1412159

Tuli, S., Casale, G., & Jennings, N. R. (2022). TranAD: Deep transformer networks for anomaly detection in multivariate time series data. *Proceedings of the VLDB Endowment, 15*(6), 1201–1214. https://doi.org/10.14778/3514061.3514067

Vachtsevanos, G., Lewis, F. L., Roemer, M., Hess, A., & Wu, B. (2006). *Intelligent fault diagnosis and prognosis for engineering systems*. John Wiley & Sons. https://doi.org/10.1002/9780470117842

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In I. Guyon, U. von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), *Advances in neural information processing systems* (Vol. 30). Curran Associates. https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

Wang, F., Jiang, Y., Zhang, R., Wei, A., Xie, J., & Pang, X. (2025). A survey of deep anomaly detection in multivariate time series: Taxonomy, applications, and directions. *Sensors, 25*(1), Article 190. https://doi.org/10.3390/s25010190

Wu, H., Hu, T., Liu, Y., Zhou, H., Wang, J., & Long, M. (2023). TimesNet: Temporal 2D-variation modeling for general time series analysis. In *International Conference on Learning Representations*. https://arxiv.org/abs/2210.02186

Xu, J., Wu, H., Wang, J., & Long, M. (2022). Anomaly Transformer: Time series anomaly detection with association discrepancy. In *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.2110.02642

Yahya, M. A., Moya, A. R., & Ventura, S. (2025). Deep learning for multivariate time series anomaly detection: An evaluation of reconstruction-based methods. *Artificial Intelligence Review, 58*, Article 400. https://doi.org/10.1007/s10462-025-11401-9

Yu, L. (2024). DTAAD: Dual TCN-attention networks for anomaly detection in multivariate time series data. *Knowledge-Based Systems, 295*, Article 111849. https://doi.org/10.1016/j.knosys.2024.111849

Zamanzadeh Darban, Z., Webb, G. I., Pan, S., Aggarwal, C. C., & Salehi, M. (2024). Deep learning for time series anomaly detection: A survey. *ACM Computing Surveys, 57*(1), Article 15. https://doi.org/10.1145/3691338
