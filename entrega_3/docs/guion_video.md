# 🎬 Guion del video (10 minutos) y de la presentación oral

El video se arma con la presentación [`presentacion_proyecto.pptx`](presentacion_proyecto.pptx): cada integrante graba su voz, un archivo por diapositiva, y la demostración del prototipo va como grabación de pantalla. Usamos 18 de las 29 diapositivas para no pasar de 10 minutos; los resultados son los del reporte final.

## Video · máximo 10 minutos

### Reparto

| Integrante | Diapositivas | Tema | Tiempo aproximado |
|---|---|---|---|
| Wilson | 1, 2, 25 y 29 | Apertura, demostración y cierre | 2:30 |
| Martín | 4, 5, 26 y 27 | Problema, pregunta, conclusiones y limitaciones | 1:55 |
| Adriana | 8, 9, 11 y 12 | Datos, preprocesamiento y forma de evaluar | 1:40 |
| Santiago | 15, 18, 19, 20, 21 y 24 | Modelos, resultados e hipótesis | 2:35 |

Si cada toma respeta el tiempo de la tabla, el video dura cerca de 8:50, contando las pausas entre diapositivas: queda más de un minuto de margen frente al límite de 10:00. Los tiempos son topes; a un ritmo tranquilo, de unas 140 palabras por minuto, los textos toman un poco menos.

### Texto por diapositiva

El número de diapositiva es el de la presentación original. El nombre del archivo debe empezar con ese número en dos cifras.

| Diap. | Quién | Archivo | Tiempo | Qué decimos |
|---|---|---|---|---|
| 1 | Wilson | `01_wilson.m4a` | 0:20 | ¿Qué ave está cantando? Somos el Grupo 4 y construimos un sistema que escucha una grabación y sugiere la especie. Lo que ven de fondo es el espectrograma de un canto real de *Cyphorhinus thoracicus*, una grabación que el modelo nunca escuchó: así «ve» el sonido nuestro modelo. |
| 2 | Wilson | `02_wilson.m4a` | 0:25 | El proyecto en cuatro cifras: 15 especies del Valle del Cauca, 822 grabaciones, cinco enfoques comparados y un F1 macro de 0,97 por grabación con el mejor modelo. En términos simples: de 119 grabaciones que el modelo nunca había escuchado, acertó la especie en 115. |
| 4 | Martín | `04_martin.m4a` | 0:30 | Colombia es el país con más especies de aves del mundo: la lista oficial registra 1.966, y 83 solo viven aquí. Muchas se oyen antes de verse, pero identificarlas por el canto depende de expertos escasos, y las grabadoras automáticas producen mucho más audio del que una persona puede escuchar. Las herramientas globales, como BirdNET o Merlin, ayudan, pero funcionan peor con las especies neotropicales poco documentadas. |
| 5 | Martín | `05_martin.m4a` | 0:25 | Nuestra pregunta fue concreta y medible: ¿puede un modelo de aprendizaje profundo, entrenado con grabaciones abiertas, identificar la especie en grabaciones que nunca vio, con un F1 macro de alrededor de 0,70? Lo reportamos siempre con intervalo de confianza. El alcance: una especie principal por grabación, entre 15 aves. |
| 8 | Adriana | `08_adriana.m4a` | 0:25 | Los datos vienen de xeno-canto, una base abierta de cantos de aves. Descargamos 870 grabaciones de buena calidad y descartamos 48, casi todas porque tenían de fondo otra de nuestras especies. Quedaron 822 grabaciones: 665 minutos de audio de 178 personas distintas, cada una con su licencia y su autor. |
| 9 | Adriana | `09_adriana.m4a` | 0:20 | Estas son las 15 especies. Algunas se ven muy distintas en el espectrograma; otras, como los cucaracheros del género *Henicorhina*, son muy parecidas. Las incluimos a propósito, para que la prueba fuera exigente. |
| 11 | Adriana | `11_adriana.m4a` | 0:25 | Los modelos no escuchan como nosotros: convertimos el audio en una imagen. Tomamos el primer minuto de cada grabación y lo cortamos en ventanas de 5 segundos, solapadas a la mitad. Cada ventana se vuelve un espectrograma: el eje horizontal es el tiempo, el vertical el tono y el brillo la energía. Así obtuvimos 11.159 ventanas. |
| 12 | Adriana | `12_adriana.m4a` | 0:30 | Esta es la clave metodológica. Cada color es una grabación y cada cuadro una ventana. Todas las ventanas de una grabación quedan en la misma partición, así que la prueba solo tiene grabaciones que el modelo nunca escuchó. El error común es repartir las ventanas al azar: como las ventanas vecinas son casi idénticas, el modelo reconoce la grabación y no la especie, y el resultado se infla. |
| 15 | Santiago | `15_santiago.m4a` | 0:35 | Comparamos cinco enfoques. Los clásicos resumen cada ventana en 80 números que describen el timbre. La CNN base es una red que diseñamos y entrenamos desde cero sobre el espectrograma. EfficientNet-B0 es una red preentrenada con fotografías, que ajustamos a nuestros datos. Y Perch 2.0 es un modelo bioacústico de Google DeepMind, entrenado con millones de sonidos de animales: lo usamos sin modificarlo y solo entrenamos un clasificador sencillo encima. |
| 18 | Santiago | `18_santiago.m4a` | 0:25 | Estos son los resultados, con la misma partición y las mismas métricas. La línea punteada es la meta de 0,70. Por ventana, los clásicos rondan 0,60, la CNN supera 0,73, EfficientNet llega a 0,80 y Perch a 0,88. Por grabación, Perch alcanza 0,97: 15 centésimas por encima de la CNN. |
| 19 | Santiago | `19_santiago.m4a` | 0:20 | Un solo número puede engañar, por eso calculamos intervalos de confianza. El intervalo de Perch queda completamente por encima del valor de la CNN: su ventaja es sólida. El de EfficientNet se traslapa con ambos: es mejor que la CNN, pero con menos certeza. |
| 20 | Santiago | `20_santiago.m4a` | 0:30 | De las cuatro hipótesis, dos reciben apoyo: los modelos preentrenados superan a la red entrenada desde cero, y repartir por ventana infla el resultado. Una recibe apoyo parcial: la CNN supera a los clásicos por ventana, pero por grabación la diferencia es pequeña. Y una no recibe apoyo: la aumentación de datos casi no cambió el resultado. Reportarlo también es hacer ciencia. |
| 21 | Santiago | `21_santiago.m4a` | 0:20 | Esta es quizá la lección más importante. Con la partición por ventana, la potenciación de gradiente parece casi perfecta: 0,93. Con la partición correcta tiene 0,59. Esa diferencia de 0,34 viene solo de cómo se evalúa. |
| 24 | Santiago | `24_santiago.m4a` | 0:25 | Un resultado tan bueno exige sospechar. Perch se entrenó con xeno-canto, así que pudo haber visto nuestras grabaciones de prueba. Lo verificamos con las grabaciones subidas después de su entrenamiento, que no pudo conocer: acierta 12 de 12. La muestra es pequeña, pero no hay señales de fuga. |
| 25 | Wilson | `25_demo.mp4` | 1:30 | Grabación de pantalla de la app, con la voz de Wilson (ver «Demostración»). |
| 26 | Martín | `26_martin.m4a` | 0:35 | Cinco conclusiones. Primera: con datos abiertos y sin GPU superamos la meta con tres modelos. Segunda: trabajar sobre el espectrograma completo rinde más que resumirlo. Tercera: la forma de evaluar puede inventar resultados; hay que separar por grabación. Cuarta: aprovechar un modelo preentrenado con sonidos de animales rinde mucho más que entrenar desde cero. Y quinta: con el prototipo, cualquier persona puede usar el sistema. |
| 27 | Martín | `27_martin.m4a` | 0:25 | También tenemos limitaciones: entrenamos cada modelo una sola vez, la prueba tiene 119 grabaciones y todo viene de xeno-canto, no de grabadoras en campo. Lo que sigue: repetir con varias semillas, detectar varias especies a la vez y probar con grabaciones reales del Valle del Cauca. |
| 29 | Wilson | `29_wilson.m4a` | 0:15 | Todo el proyecto está en GitHub: el código, el reporte y el prototipo. Gracias a las personas que comparten sus grabaciones en xeno-canto, y gracias a ustedes por su atención. |

### Demostración (diapositiva 25)

Wilson graba la pantalla con la app abierta y narra mientras la usa. Duración máxima: 1:30.

1. **Ejemplo fácil (20 s):** *C. thoracicus* XC1083725. Los tres modelos aciertan con probabilidad cercana al 100 %. Dejar sonar unos segundos del canto.
2. **Ejemplo difícil (45 s):** *T. aedon* XC414148 con «Comparar con los otros modelos» activado. Perch 2.0 acierta con 100 %; EfficientNet-B0 (68 %) y la CNN base (39 %, con aviso de confianza baja) lo confunden con *Z. capensis*. Mostrar el mapa de calor por ventana.
3. **«Sorpréndeme» (25 s):** una grabación de prueba al azar, para mostrar que no escogimos los ejemplos a dedo. Si el modelo se equivoca, se deja: mostrar un error es más honesto.

### Cómo grabar las voces

- Grabar con la grabadora del celular o con la Grabadora de sonidos de Windows, en un lugar silencioso y con el micrófono a un palmo de la boca.
- **Un archivo por diapositiva**, con el nombre de la tabla. Sirven los formatos `.m4a`, `.mp3` y `.wav`.
- Enviar los archivos como documento o subirlos a una carpeta compartida. Las notas de voz de WhatsApp (`.ogg` u `.opus`) no sirven.
- Dejar medio segundo de silencio al comienzo y al final, y repetir la toma si pasa del tiempo de la tabla.
- La demostración se graba con la app ya abierta y los modelos cargados (la primera predicción tarda más), con la barra de juegos de Windows (`Win + Alt + R`), que captura la pantalla, el sonido de los cantos y el micrófono.

### Cómo se arma

Quien arme el video reúne los archivos en una carpeta y ejecuta un script de PowerShell que inserta cada audio en su diapositiva, ajusta el tiempo de cada una a la duración de la voz y exporta un MP4 en 1080p con PowerPoint. Antes de exportar, el script muestra la duración total y avisa si supera los 10 minutos.

Antes de publicar:

- Ver el video completo y comprobar que las voces y los cantos se escuchan claros y con un volumen parecido.
- Los audios de la demostración son de xeno-canto y exigen atribución: las licencias Creative Commons se reconocen en la diapositiva de cierre.
- Subir el video y agregar el enlace al README y al reporte final.

## Presentación oral · última sesión

Esquema de 8 a 10 diapositivas, reutilizando las figuras del video:

1. **Título** y equipo.
2. **El problema** en una frase y por qué importa en Colombia.
3. **Pregunta y objetivo** con la meta aproximada (F1 macro ≈ 0,70 con intervalo de confianza).
4. **Datos:** 15 especies, 822 grabaciones; una figura de espectrogramas.
5. **Cómo evaluamos:** partición por grabación y la lección de H3.
6. **Resultados:** tabla de los cinco enfoques con intervalos.
7. **Hipótesis:** H1 a H4 con su decisión.
8. **Demostración en vivo** (con un video de respaldo por si falla la conexión o el equipo).
9. **Conclusiones, limitaciones y trabajo futuro.**
10. **Preguntas.**

**Preguntas que conviene preparar**

- ¿Por qué no usaron BirdNET directamente? (Comparamos con Perch 2.0, un modelo del mismo tipo; además, su desempeño baja en el Neotrópico.)
- ¿Perch no había visto ya sus grabaciones de prueba? (Lo verificamos: en las 12 grabaciones subidas después de su entrenamiento acierta todas.)
- ¿Por qué dejaron EfficientNet y la CNN en la app si Perch es mejor? (Son 4 a 5 veces más rápidos y no necesitan TensorFlow; la comparación muestra cuándo coinciden los modelos.)
- ¿Cómo saben que el modelo no aprendió el ruido del sitio? (No lo descartamos: está entre las limitaciones; seis especies tienen su banda más distintiva por debajo de 1 kHz.)
- ¿Por qué bajaron la meta de 0,80 a 0,70? (La recalibramos con el análisis exploratorio, como habíamos previsto; la reportamos con intervalo de confianza.)
- ¿Funciona con grabaciones de celular? (No lo evaluamos de forma sistemática; es trabajo futuro.)
