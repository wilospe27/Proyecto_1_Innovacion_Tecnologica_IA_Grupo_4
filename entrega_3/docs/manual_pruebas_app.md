# 🧪 Manual de pruebas del prototipo

Guía para abrir la app, cargar grabaciones y explicar lo que aparece en pantalla. Los resultados de cada caso los obtuvimos con la app y los modelos entregados; si un resultado cambia, algo en el entorno es distinto.

## 1. Abrir la app

1. Abrir la carpeta `entrega_3/app` y hacer doble clic en `ejecutar_app.bat`.
2. Aparece una ventana negra que comprueba Python, las librerías y los modelos. No se cierra mientras se usa la app.
3. A los pocos segundos el navegador abre `http://localhost:8501`.

La primera predicción con Perch 2.0 tarda cerca de medio minuto porque carga el modelo; las siguientes toman pocos segundos. Antes de una demostración conviene analizar una grabación con cada modelo para que queden cargados.

Para cerrar la app se cierra la ventana negra o se pulsa `Ctrl + C` en ella.

## 2. Qué hay en la pantalla

Arriba hay cuatro cifras del proyecto (15 especies, 822 grabaciones, 665 minutos y el mejor F1 macro por grabación) y tres pestañas:

| Pestaña | Para qué sirve |
|---|---|
| **Identificar** | Cargar un audio y ver la especie sugerida. Es la que se usa en la demostración. |
| **Cómo funciona** | Los cinco pasos del sistema y cómo lo evaluamos. |
| **Qué tan bueno es** | La comparación de los cinco enfoques con intervalos de confianza y el F1 por especie. |

En **Identificar**, a la izquierda están los controles:

- **Modelo:** Perch 2.0 (el predeterminado y el más preciso), EfficientNet-B0 o CNN base.
- **Sorpréndeme:** elige al azar una grabación de prueba.
- **Audio:** de dónde viene la grabación (ver la sección 4).
- **Comparar con los otros modelos:** analiza el mismo audio con los tres modelos.

## 3. Cómo funciona por dentro

Desde que se carga un audio hasta que aparece la sugerencia, la app sigue siempre el mismo camino:

![Flujo de la app: entrada, preparación del audio, modelo, decisión y lo que se muestra en pantalla](figuras/flujo_app.png)

1. **Preparar el audio.** Venga de un archivo, del micrófono o de un ejemplo de prueba, el audio se convierte a mono a 32 kHz y se usa solo el primer minuto, igual que en el entrenamiento.
2. **Cortar en ventanas.** El audio se divide en ventanas de 5 segundos que se solapan a la mitad. Una grabación de 50 segundos produce 19 ventanas.
3. **Probabilidades por ventana.** El modelo elegido analiza cada ventana y le da una probabilidad a cada una de las 15 especies. Perch 2.0 resume la ventana en 1.536 números y una regresión logística decide; EfficientNet-B0 y la CNN base convierten la ventana en un espectrograma log-Mel de 128 × 501 y la propia red decide.
4. **Promedio.** Se promedian las probabilidades de todas las ventanas. Así un error en una ventana aislada no cambia el resultado.
5. **Sugerencia.** La app muestra las tres especies con mayor probabilidad promedio; la primera es la sugerencia.

Con ese resultado la pantalla arma cuatro cosas: el resultado (especie, probabilidad media y ventanas a su favor), los avisos (acierto o error en los ejemplos de prueba, y confianza baja si la probabilidad es menor del 50 %), la comparación entre los tres modelos y el mapa de calor por ventana.

Los modelos se cargan una sola vez y quedan en memoria, y cada análisis se guarda: por eso repetir una grabación ya analizada es inmediato.

## 4. Tres formas de cargar una grabación

### A. Ejemplo de prueba (la recomendada para demostrar)

1. En **Audio** elegir «Ejemplo de prueba».
2. En **Especie real del ejemplo** elegir la especie.
3. En **Grabación** elegir el código de xeno-canto (por ejemplo `XC1083725`).

Son las 119 grabaciones del conjunto de prueba: el modelo no las escuchó al entrenar. Como la app conoce la especie real, dice si **acertó** o **se equivocó**.

### B. Subir archivo

1. En **Audio** elegir «Subir archivo».
2. Pulsar **Upload** (o arrastrar el archivo) y escoger un audio `.wav`, `.mp3`, `.flac` u `.ogg`.

Las grabaciones del proyecto están en `entrega_3/data/raw/<Especie>/`. La app usa solo el primer minuto del audio. Con un archivo subido la app no conoce la especie real, así que no muestra «Acertó» ni «Se equivocó».

### C. Grabar

1. En **Audio** elegir «Grabar» y permitir el uso del micrófono en el navegador.
2. Pulsar el micrófono, grabar al menos 5 segundos y detener.

Sirve para probar con un canto que suene en otro dispositivo. La calidad depende del micrófono y del ruido del lugar; no evaluamos este uso de forma sistemática.

## 5. Cómo leer el resultado

| Elemento | Qué significa |
|---|---|
| Nombre de la especie | La sugerencia: la especie con mayor probabilidad promedio. |
| Etiquetas de arriba | Grupo de la especie, si es endémica y el **F1 del modelo con esa especie** en prueba. Verde (0,85 o más) indica que el modelo suele acertar con ella; naranja o rojo, que hay que confiar menos. |
| **Probabilidad media** | Promedio de la probabilidad de esa especie en todas las ventanas de 5 s. |
| **Ventanas a su favor** | En cuántas ventanas esa especie fue la más probable. |
| **Tiempo de análisis** | Segundos que tardó el modelo. |
| **Acertó / Se equivocó** | Solo con ejemplos de prueba. Si se equivoca, dice si la especie real está entre las tres sugerencias. |
| **Confianza baja** | Aparece cuando la probabilidad media es menor del 50 %. |
| **Las tres más probables** | Las tres sugerencias con su probabilidad. |
| **Qué escuchó el modelo, ventana por ventana** | Mapa de calor: cada fila es una especie y cada columna una ventana. Entre más clara la celda, más probable. |
| Espectrograma | La imagen del sonido que analiza la red: tiempo en horizontal y tono en vertical. |

## 6. Casos de prueba

### Caso 1 · Un canto fácil

- **Cargar:** «Ejemplo de prueba» › *Cyphorhinus thoracicus* › `XC1083725`.
- **Resultado esperado con Perch 2.0:** *Cyphorhinus thoracicus*, probabilidad media de 100 %, 19 de 19 ventanas a su favor y el aviso «Acertó».
- **Con «Comparar con los otros modelos»:** «Los 3 modelos coinciden», los tres con 100 %.
- **Cómo explicarlo:** es un canto de notas puras y muy estereotipado. Los tres modelos lo reconocen sin dudar, y el mapa de calor muestra una sola fila clara de principio a fin.

### Caso 2 · Un canto difícil

- **Cargar:** «Ejemplo de prueba» › *Troglodytes aedon* › `XC414148`, con «Comparar con los otros modelos» activado.
- **Resultado esperado con Perch 2.0:** *Troglodytes aedon*, 100 %, 7 de 7 ventanas y «Acertó».
- **En la comparación:** «1 de 3 modelos coinciden con Perch 2.0». EfficientNet-B0 sugiere *Zonotrichia capensis* con 68 % y la CNN base sugiere la misma con 39 %; ambos aparecen como «se equivocó».
- **Cómo explicarlo:** el cucarachero común y el copetón tienen cantos parecidos. El modelo preentrenado con sonidos de animales los distingue; los dos que entrenamos con nuestros datos no. Es la hipótesis H1 en un solo ejemplo. También muestra que una probabilidad alta no garantiza un acierto: EfficientNet-B0 se equivoca con 68 %.

### Caso 3 · Un error del mejor modelo

- **Cargar:** «Ejemplo de prueba» › *Zonotrichia capensis* › `XC649653`.
- **Resultado esperado con Perch 2.0:** sugiere *Rupornis magnirostris* con 38 %. Aparecen «Se equivocó», con la nota de que la especie real está entre las tres sugerencias (segunda, con 30 %), y «Confianza baja».
- **Cómo explicarlo:** Perch 2.0 falla en 4 de las 119 grabaciones de prueba, y esta es una. La app no esconde el error: avisa que la confianza es baja y la especie correcta sigue entre las tres opciones. Por eso mostramos tres sugerencias y no una sola.

### Caso 4 · Subir un archivo

- **Cargar:** «Subir archivo» › `entrega_3/data/raw/Cyphorhinus_thoracicus/XC1083725.wav`.
- **Resultado esperado:** el mismo del caso 1 (100 %, 19 de 19 ventanas), sin el aviso «Acertó», porque la app no conoce la especie real de un archivo subido.
- **Cómo explicarlo:** así la usaría una persona con su propia grabación. El archivo se convierte a mono a 32 kHz, se corta en ventanas de 5 s y se promedian las probabilidades.

### Caso 5 · Sorpréndeme

- **Cargar:** pulsar **Sorpréndeme**.
- **Resultado esperado:** una grabación de prueba al azar. Con Perch 2.0 acierta en 115 de 119; con EfficientNet-B0, en 107; con la CNN base, en 96.
- **Cómo explicarlo:** demuestra que los ejemplos no están escogidos a dedo. Si sale un error, se lee tal cual.

## 7. Preguntas que pueden hacer

- **¿Qué pasa si subo el canto de un ave que no está entre las 15?** El modelo siempre responde con una de las 15 especies que conoce. El aviso de confianza baja ayuda, pero solo aparece si la probabilidad es menor del 50 %. Detectar «ninguna de las anteriores» es trabajo futuro.
- **¿Por qué solo el primer minuto?** Porque así entrenamos: las grabaciones tienen duraciones muy distintas y el primer minuto las hace comparables.
- **¿Por qué ventanas de 5 segundos?** Un canto dura pocos segundos. Las ventanas se solapan a la mitad para no partir un canto, y al promediarlas se corrigen errores aislados.
- **¿Por qué dejar tres modelos si Perch 2.0 es mejor?** Los otros dos son de 4 a 5 veces más rápidos y no necesitan TensorFlow. Además, cuando los tres coinciden la sugerencia es más confiable.
- **¿Necesita internet o GPU?** No. Corre en un portátil sin GPU; solo las tipografías de la interfaz se descargan de internet.

## 8. Si algo falla

| Síntoma | Qué hacer |
|---|---|
| La ventana negra dice que faltan los modelos | Copiar `cnn_base.pt` y `efficientnet_b0.pt` a `entrega_3/experiments/checkpoints`. No se suben a GitHub por su tamaño. |
| No aparece Perch 2.0 entre los modelos | Falta TensorFlow en el entorno. Ver «Perch 2.0 en el prototipo» en [`instalacion.md`](instalacion.md). |
| «Ejemplo de prueba» dice «Sin ejemplos» | Faltan los audios en `entrega_3/data/raw`, que no se versionan. |
| El navegador no se abre | Escribir a mano la dirección que muestra la ventana negra (por ejemplo `http://localhost:8501`). |
| La primera predicción tarda mucho | Es la carga del modelo. Esperar; las siguientes son rápidas. |
