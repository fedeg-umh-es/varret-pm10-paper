# Nota de continuidad: anticipación local de episodios de PM₁₀

**Estado: PARK para el diseño auditado.** Esta nota conserva una pregunta para retomar la línea; no enmienda un protocolo, no modifica los resultados de la auditoría y no abre un trabajo de P33. No autoriza descarga de datos, entrenamiento, calibración ni manuscrito.

## Pregunta

¿Aporta una estación centinela información disponible al emitir el aviso para detectar el **primer día de una superación local** con mayor antelación que el historial de la estación objetivo, sin aumentar la carga de falsas alarmas?

La contribución candidata no es usar otra estación, otro modelo ni otro umbral. Es separar el aviso verdaderamente anticipado de la coincidencia entre estaciones y cuantificar su valor añadido frente a una referencia local informativa.

Para el diseño diario original: la estación objetivo aún no supera el umbral en el origen y supera el umbral al día siguiente. Mantener el criterio principal `>45 µg/m³` y tratar `≥45 µg/m³` solo como sensibilidad; 45 es el umbral de esa auditoría, no una afirmación normativa. Distinguir fecha de observación, momento de disponibilidad y hora de emisión del aviso. Dos cruces en la misma fecha diaria no constituyen un día de adelanto; una lectura disponible después de emitir el aviso tampoco cuenta. Una asociación entre estaciones no demuestra transporte ni causalidad.

## Qué ya se conoce

- Madrid: [alertas de superación de PM₁₀ con CAViaR](https://doi.org/10.1016/j.apr.2022.101355). Invalida presentar la predicción de superaciones como contribución por sí sola.
- Portugal: [PM₁₀ y comportamiento al inicio frente a la fase persistente](https://www.mdpi.com/2813-4168/4/4/28). El trabajo usa reanálisis retrospectivo y no valida un aviso operativo.
- [PM₂.₅: valor añadido de la meteorología para pronosticar inicios frente al historial local](https://www.mdpi.com/2073-4433/17/11/1123). Es un precedente cercano para el contraste incremental; estudia otra fuente de información y usa reanálisis retrospectivo.

La revisión es inicial: no acredita que el contraste centinela sea inédito. La [auditoría descriptiva original](../scripts/auditoria_inicios_pm10.py) se ejecutó el 7 de diciembre de 2026 con Elche, València-Vivers y Zarra. El diseño quedó aparcado por escasez de inicios a escala de estación y régimen y sensibilidad a la inclusión de valores exactamente iguales al umbral. La auditoría no midió habilidad predictiva.

## Único paso propuesto antes de reconsiderar el PARK

Si se autoriza retomarlo, hacer en el HP Victus un inventario **en modo lectura** de los archivos disponibles, sin volver a ejecutar la auditoría original. Buscar una red con cobertura común suficiente y metadatos de disponibilidad, no solo fechas nominales de observación. Devolver una tabla con estación objetivo y candidata, periodo en común, procedencia de la hora de disponibilidad, número de oportunidades y número de fechas de inicio distintas, separando adelanto de coincidencia. No contar repetidamente una misma fecha regional como evidencia independiente.

Mantener PARK si no se acredita la disponibilidad a la hora del aviso o no hay suficientes episodios para estimar la detección con incertidumbre útil. Si el inventario supera esa comprobación, fijar antes de estimar resultados una comparación temporal emparejada: un modelo de historial local frente al mismo modelo con la señal centinela, sobre los mismos días elegibles; comparar detección de inicios a igual número de falsas alarmas en ese conjunto, sin seleccionar el umbral de alerta en el conjunto de prueba. Definir de antemano qué precisión y diferencia serían útiles y considerar la dependencia temporal y entre estaciones. Ese contraste sería una decisión posterior, no parte de esta nota.
