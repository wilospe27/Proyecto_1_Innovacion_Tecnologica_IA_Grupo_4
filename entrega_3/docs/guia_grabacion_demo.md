# 🎥 Guía de grabación: demostración de la app y conclusiones

Paso a paso para grabar el último bloque del video: la demostración del prototipo, las conclusiones y el cierre. Las capturas son de la app real y los resultados que aparecen son los que se obtienen al seguir los pasos.

## 1. Tiempo disponible

Los demás bloques del video suman 8:32. Para no pasar de 10 minutos, este bloque tiene dos opciones:

| Opción | Duración de este bloque | Condición |
|---|---|---|
| Recomendada | Hasta 1:55 | El video completo se acelera un 10 % al unirlo; queda cerca de 9:30. |
| Sin acelerar | Hasta 1:25 | Hay que acortar la demostración a dos pasos. |

Reparto sugerido para la opción recomendada:

| Parte | Qué se ve | Tiempo |
|---|---|---|
| Demostración | La app en el navegador | 1:00 |
| Conclusiones | Diapositiva «Conclusiones» | 0:30 |
| Limitaciones | Diapositiva «Limitaciones y lo que sigue» | 0:15 |
| Cierre | Diapositiva «Gracias» | 0:10 |

## 2. Antes de grabar

1. Abrir la carpeta `entrega_3/app` y hacer doble clic en `ejecutar_app.bat`. La app se abre sola en el navegador.
2. Recorrer una vez los tres pasos de la demostración. Así los modelos quedan cargados y los resultados aparecen al instante durante la grabación.
3. Dejar la app como en la figura 1: modelo «Perch 2.0», audio «Ejemplo de prueba», especie *Cyphorhinus thoracicus* y grabación `XC1083725`, con «Comparar con los otros modelos» apagado.
4. Poner el navegador en pantalla completa (`F11`) con un zoom de 110 % a 125 %, para que el texto se lea en el video.
5. Cerrar notificaciones y otras ventanas. Subir el volumen para que se oigan los cantos.
6. Abrir `presentacion_proyecto.pptx` en la diapositiva «Conclusiones» y dejarla lista en otra ventana.

## 3. Demostración paso a paso

### Paso 1 · Un canto fácil (15 segundos)

La pantalla ya muestra el resultado. Pulsar el botón de reproducir y dejar sonar dos o tres segundos del canto.

![Paso 1. Con la grabación XC1083725, Perch 2.0 sugiere Cyphorhinus thoracicus con 100 %, 19 de 19 ventanas, y la app confirma que acertó](figuras/guia/01_caso_facil.png)

**Qué decir:** «Esta es la aplicación. Elijo una grabación de prueba, que el modelo nunca escuchó. Sugiere *Cyphorhinus thoracicus* con 100 % de probabilidad, y la app confirma que acertó.»

### Paso 2 · Un canto difícil (30 segundos)

1. En **Especie real del ejemplo** elegir *Troglodytes aedon*. La grabación `XC414148` queda seleccionada sola.
2. Activar **Comparar con los otros modelos**.

![Paso 2. Con la grabación XC414148, Perch 2.0 sugiere Troglodytes aedon con 100 % y 7 de 7 ventanas](figuras/guia/02_caso_dificil.png)

Después, bajar con la rueda del ratón hasta la comparación y el mapa de calor.

![Paso 2, parte baja. Solo Perch 2.0 acierta; EfficientNet-B0 y la CNN base sugieren Zonotrichia capensis. Debajo, el mapa de calor por ventana y el espectrograma](figuras/guia/03_comparacion_y_mapa.png)

**Qué decir:** «Ahora un caso difícil, un cucarachero común, y comparo los tres modelos. Perch 2.0 acierta con 100 %; EfficientNet y nuestra CNN lo confunden con el copetón. Abajo, el mapa de calor muestra qué escuchó el modelo en cada ventana de cinco segundos.»

### Paso 3 · Sorpréndeme (15 segundos)

1. Subir al inicio de la página.
2. Pulsar **Sorpréndeme**. La app elige al azar una de las 119 grabaciones de prueba.
3. Leer el resultado tal como salga. Perch 2.0 acierta en 115 de las 119; si sale un error, se deja.

**Qué decir:** «Y para que vean que no escogimos los ejemplos, pulso Sorpréndeme: una grabación de prueba al azar. Todo corre en un portátil sin GPU, en segundos.»

Para la opción sin acelerar se omite este paso.

## 4. Conclusiones y cierre

Pasar a la presentación y avanzar una diapositiva por cada parte.

### Conclusiones (30 segundos)

![Diapositiva de conclusiones](figuras/guia/07_conclusiones.png)

**Qué decir:** «Cinco conclusiones. Primera: con datos abiertos y sin GPU superamos la meta con tres modelos. Segunda: trabajar sobre el espectrograma completo rinde más que resumirlo. Tercera: la forma de evaluar puede inventar resultados; hay que separar por grabación. Cuarta: aprovechar un modelo preentrenado con sonidos de animales rinde mucho más que entrenar desde cero. Y quinta: con el prototipo, cualquier persona puede usar el sistema.»

### Limitaciones y lo que sigue (15 segundos)

![Diapositiva de limitaciones y trabajo futuro](figuras/guia/08_limitaciones.png)

**Qué decir:** «Nuestras limitaciones: entrenamos cada modelo una sola vez, la prueba tiene 119 grabaciones y todo viene de xeno-canto. Lo que sigue: usar varias semillas, detectar varias especies a la vez y probar con grabaciones de campo del Valle del Cauca.»

### Cierre (10 segundos)

![Diapositiva de cierre](figuras/guia/09_cierre.png)

**Qué decir:** «Todo el proyecto está en GitHub. Gracias a quienes comparten sus grabaciones en xeno-canto, y gracias a ustedes por su atención.»

## 5. Si quiere mostrar cómo se sube un archivo

No hace falta para el video, pero sirve si lo preguntan en la presentación oral.

1. En **Audio** elegir «Subir archivo».
2. Pulsar **Upload** y escoger un audio `.wav`, `.mp3`, `.flac` u `.ogg`, por ejemplo `entrega_3/data/raw/Cyphorhinus_thoracicus/XC1083725.wav`.

![Vista de «Subir archivo» antes de cargar un audio](figuras/guia/05_subir_archivo.png)

El resultado es el mismo del paso 1, sin el aviso «Acertó», porque la app no conoce la especie real de un archivo subido.

## 6. Al terminar

- Revisar que la grabación tenga sonido: la voz y los cantos de la app.
- Comprobar la duración: hasta 1:55 en la opción recomendada.
- Guardar el video en `entrega_3/docs/Video` con un nombre que indique el orden, por ejemplo `6. Wilson demo y conclusiones.mp4`.
- Si la primera predicción tardó durante la toma, repetirla: es la carga del modelo y se evita con el paso 2 de «Antes de grabar».
