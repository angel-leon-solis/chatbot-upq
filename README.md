# Chatbot UPQ

Asistente local de preguntas frecuentes de la Universidad Politécnica de Querétaro. Clasifica cada consulta con un modelo supervisado y recupera del CSV la respuesta asociada. La aplicación utiliza archivos locales para responder.

## Integrantes

- Ángel León Solís
- Jesús Eduardo Vargas Bautista
- alan gael aguilar reyes
- Miguel Ivan Estrada Olguin

## Instalación en Windows

1. Instala Python 3.14 y abre PowerShell.
2. Clona el repositorio, crea el entorno virtual e instala las dependencias.

   ```powershell
   git clone https://github.com/angel-leon-solis/chatbot-upq.git
   cd chatbot-upq
   py -3.14 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Entrenamiento

Abre la carpeta del repositorio en VS Code con las extensiones Python y Jupyter. Abre `entrenamiento.ipynb`, selecciona como kernel el Python de `.venv` y ejecuta todas las celdas desde la raíz del repositorio. El notebook valida y limpia el CSV, divide los datos, vectoriza, compara ambos modelos y genera `modelos/modelo.pkl` y `modelos/vectorizador.pkl`.

El corpus tiene **405 preguntas**, distribuidas en **20 intenciones** con al menos 20 variantes por intención. La división estratificada usa 324 preguntas para entrenamiento y 81 para prueba. El TF-IDF de palabras y caracteres se ajusta con el conjunto de entrenamiento y ambos clasificadores se evalúan con el mismo conjunto de prueba.

| Modelo | Aciertos | Exactitud | F1 macro |
|---|---:|---:|---:|
| Regresión logística | 74 de 81 | 91.4 % | 0.909 |
| Naive Bayes multinomial | 69 de 81 | 85.2 % | 0.844 |

Se eligió regresión logística por su mayor F1 macro. El notebook incluye las matrices de confusión de ambos modelos. Tres de los siete errores del modelo seleccionado confundieron la solicitud de constancia con la consulta sobre su costo.

## Interfaz local

Con los modelos incluidos en el repositorio o los regenerados, ejecuta desde PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abre [localhost:8501](http://localhost:8501). Si vuelves a entrenar mientras Streamlit está abierto, detén el proceso con Ctrl+C e inícialo de nuevo. La aplicación pide aclaración cuando no reconoce términos de la pregunta o la probabilidad máxima queda por debajo de 0.15. Los enlaces que muestra el chat sirven para consultar las fuentes desde el navegador.

## Archivos principales

| Archivo | Contenido |
|---|---|
| `datos/preguntas_upq.csv` | Preguntas, intenciones, respuestas y fuentes |
| `entrenamiento.ipynb` | Entrenamiento, comparación, matrices y exportación |
| `modelos/modelo.pkl` y `modelos/vectorizador.pkl` | Clasificador y vectorizador que carga la interfaz |
| `app.py` | Chat de Streamlit y lógica de respuesta |
