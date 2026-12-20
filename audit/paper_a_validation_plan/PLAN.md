# Paper A: plan de validación tras la revisión bibliográfica

**Fecha:** 2026-12-20. **Estado:** propuesta registrada; análisis no ejecutados. No modifica el manuscrito ni supone un nuevo envío.

## Pregunta y alcance

En los pronósticos diarios de PM₁₀ a 4–7 días, ¿cuánta mejora en error medio y cuánta capacidad de detección conservan Ridge y HGB frente a una referencia sencilla que combina estacionalidad e inercia? Aportación de reevaluación empírica, no de método ni de prioridad bibliográfica.

## Contrastes en un único conjunto de casos comparables

1. **Error de concentración.** Reutilizar las predicciones archivadas de Ridge y HGB. Añadir una referencia que amortigüe la última anomalía disponible hacia la media del mes objetivo. Ajustar por estación y horizonte con datos ya disponibles en cada origen. Mantener persistencia, media móvil de 365 días y media histórica mensual como referencias de diagnóstico. Comparar diferencias de RMSE e incertidumbre sobre las mismas fechas objetivo; documentar recuentos por estación y horizonte. Los horizontes comparten fechas y los errores pueden depender en el tiempo: no tratar las celdas como réplicas independientes.
2. **Detección.** Contrastar la detección de concentraciones altas (P90 definido con datos anteriores, no un límite legal) a tasas comparables de falsos positivos. Fijar antes el rango de interés y el mínimo de eventos. La ROC retrospectiva mide discriminación; no demuestra la utilidad de una regla operativa. Para evaluar una regla de aviso, fijar los umbrales en datos previos y reportar la tasa obtenida en prueba. Si hay pocos eventos, mantener el resultado como exploratorio.
3. **Diagnóstico secundario.** Interpretar la dispersión de los pronósticos junto con correlación y sesgo. No exigir que un pronóstico puntual reproduzca toda la varianza observada ni tratar la varianza como tercera aportación.

## Datos y puerta previa

- **Red española (17 estaciones):** evaluación principal. Antes de calcular métricas, reconciliar la clave del archivo de predicciones con la serie original de Elx-Agroalimentari (código GVA 03065006, con coincidencia de 55/55 valores y de los días sin dato en enero de 2018 y 2024). Contar fechas y eventos comunes antes de mirar errores; volver a calcular las referencias existentes sobre el nuevo soporte. Documentar el solapamiento del CSV con el [repositorio del estudio de validación estática/rolling](https://github.com/EduIntellect/pm10-forecasting-validation) y citar el [preprint relacionado](https://arxiv.org/abs/2603.20315), sin inferir identidad de predicciones.
- **Chipre:** posible validación externa. Solo si hay PM₁₀ diario observado, historial suficiente para ajustar la referencia sin información futura y suficientes días altos en prueba. No se requieren etiquetas de polvo ni se reabre la validación de DUST-NETLOAD. Si Chipre no es elegible, seleccionar una única red externa por cobertura y comparabilidad antes de evaluar resultados.
- **Elche Centro:** campaña de filtros separada. Usar días medidos y explicitar el supuesto de retraso de laboratorio; los días reconstruidos no son observaciones de verificación. No agrupar este contraste con el principal. No se incluyen datos de la campaña en esta nota.

Antes de ejecutar, fijar reglas de elegibilidad, esquema de incertidumbre y criterios de interpretación. Una estimación imprecisa no demuestra equivalencia. No añadir modelos complejos ni países sin una pregunta de validación concreta.

## Antecedentes

- [MLAir: referencias climatológicas y de persistencia](https://gmd.copernicus.org/articles/14/1553/2021/).
- [SOCAIRE: persistencia con estructura cíclica en previsión a 48 h](https://doi.org/10.1016/j.envsoft.2021.105084).
- [FAIRMODE: evaluación separada del error y las superaciones](https://gmd.copernicus.org/articles/16/6029/2023/).
- [Petetin et al.: métricas continuas y categóricas para ozono](https://acp.copernicus.org/articles/22/11603/2022/).
