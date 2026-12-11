# Paper A · Vista revisada de cuatro comparadores

Las fuentes son las tablas congeladas de PM₁₀ diario de [Paper A](../README.md). La cohorte incluye HGB, Ridge, SARIMA y seasonal naive. La persistencia figura como referencia en excedencias y Murphy. El [registro de auditoría](../../../audit/paper_a_four_models/README.md) documenta la exclusión metodológica posterior al diagnóstico, la comparación BH histórica y las limitaciones.

Desde la raíz del repositorio, con Python 3.12 y las versiones de pandas, NumPy y Matplotlib de [requirements-reproduction.txt](../../../requirements-reproduction.txt):

    python scripts/build_paper_a_four_models.py \
      --historical evidence/paper_a \
      --output evidence/paper_a/four_model_revision \
      --package submission_package/ems

Los cuatro CSV con nombres terminados en all_stations contienen la vista filtrada, con 476 filas de varianza y 476 de DM, 1.785 de excedencias y 595 de Murphy. La salida de DM conserva p, q, estadístico y número de pares históricos y añade q y significación revisados. dm_significance_changes.csv identifica las dos decisiones que cambian. El manifiesto de derivación registra el commit de referencia, los SHA-256 de entrada y salida y las fuentes de las figuras regeneradas. Los CSV auxiliares registran los datos exactos graficados y los denominadores. En la tabla diagnóstica, collapse, retained y near_ideal son recuentos sobre 119 celdas por comparador.

Los perfiles usan mediana e IQR por horizonte. La figura skill–alpha y el resumen gráfico usan las medianas marginales y sus IQR, calculados sobre las 119 celdas de cada comparador. La figura de excedencias usa medias de métricas por celda, con denominadores de FAR condicionados a que haya alarma. La descomposición muestra medianas de participaciones por componente y mediana de MSE. Las series se describen en sus respectivos soportes.
