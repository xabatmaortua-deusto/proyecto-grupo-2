# Estabilidad: qué puede fallar y qué hacer

Repaso del sistema completo (29-12, Garai): se han provocado los fallos uno a uno en simulación, con la visión de verdad
y una pinza simulada que coge, pierde y suelta fichas, y se ha corregido lo que dejaba al robot colgado o le hacía dar
por buena una ficha mal puesta. **Falta repetirlo con el robot real** (última sección). El nodo de gestos no entra en el
repaso: el que hay aquí escribe siempre BOLA.

## Antes de lanzar, en el laboratorio

1. **2,5 cm libres alrededor de cada ficha**, también hasta el borde de la bandeja: es lo que ocupan los dedos al bajar.
2. La zona de la palabra y la pinza, vacías. Los 4 ArUco, a la vista de la cámara.
3. El brazo cerca de home. Si tiene la base girada más de 120° respecto a home, el robot no se mueve y lo dice.
4. **Un solo sistema lanzado.** Cerrar la ventana de la terminal no lo para: hay que hacer Ctrl+C. Si queda otro
   abierto, los dos moverían el robot; el orquestador lo ve, lo dice y no se mueve.
5. Velocidades bajas en `mesa.yaml` (0,1 y 0,05) y alguien con la seta de emergencia.
6. El ordenador, enchufado y sin otros programas pesados. RViz y el visor de la cámara gastan y no hacen falta:
   `launch_rviz:=false` y `visor:=false`.

Para otra palabra: la zona de la palabra vacía, las fichas en la bandeja y volver a lanzar **todo**. Si solo se vuelve a
lanzar el orquestador, los gestos le repiten la última palabra y se pone a colocarla otra vez.

## Si algo falla

El orquestador dice en el log qué pasa. Cuando acaba en `ERROR`, el robot se queda quieto donde está y ya no sigue: hay
que mirar qué ha pasado, **vaciar la pinza y la zona de la palabra**, llevar el brazo cerca de home y volver a lanzar.

| Qué pasa | Qué hace el sistema | Qué hacer |
|---|---|---|
| No coge la ficha, o se le escurre al subir | Vuelve a home, mira otra vez la bandeja y repite, 3 veces por ficha | Nada |
| No hay ficha de esa letra (o no la lee), está lejos, tiene otra pegada o no ha podido con ella | Lo dice y vuelve a mirar cada 5 s | Poner la ficha, o moverla un poco |
| No llegan detecciones (cámara, ArUco tapados) | Lo dice cada 10 s y sigue esperando. Si la cámara se cuelga, se vuelve a lanzar sola | Mirar el cable y los ArUco |
| Se para el nodo de la pinza (basta un fallo de red) | El launch lo vuelve a lanzar y el robot repite la orden. Si no vuelve en unos 45 s, `ERROR` | Mirar la red |
| La pinza no se abre | `ERROR`, con la anchura medida, antes de bajar a por la ficha o de subir del hueco | Mirar la pinza en el teach pendant |
| La ficha se cae por el camino | `ERROR`: no la cuenta como colocada | Recogerla y volver a lanzar |
| Parada de seguridad, o External Control parado | `ERROR` | Quitar la parada y volver a lanzar |
| Un parón del ordenador corta un movimiento | Sigue desde donde está | Si se repite, cerrar programas |
| Se para MoveIt o el nodo que mueve el brazo | `ERROR` en 5-20 s | Ctrl+C y volver a lanzar |
| Hay que pararlo ya | Ctrl+C corta el movimiento, pero **lo que para el robot de verdad es la seta de emergencia** | |

Después de una parada de seguridad el robot no sigue solo, aunque se quite enseguida: es a propósito, para que antes lo
mire una persona.

## Qué se ha corregido

| Antes | Ahora |
|---|---|
| Si se paraba la pinza o MoveIt, o no había visión, se quedaba **colgado sin decir nada** | Avisa, y si no se arregla acaba en `ERROR` |
| Decía «Palabra colocada» aunque la ficha se hubiera caído o la pinza no la hubiera soltado | Mira la anchura de la pinza al cerrar, al subir, antes de bajar al hueco y al soltar |
| Si la ficha se movía al cogerla, repetía con la posición vieja y la dejaba a 8 mm de su sitio | Vuelve a mirar: a 0,2 mm |
| Una palabra de una letra se perdía si llegaba antes de que el robot estuviera listo | La escucha desde el principio |
| Al volver a lanzar solo el orquestador, MoveIt se acordaba de las fichas de antes y esquivaba **obstáculos que ya no estaban**: no podía bajar | Empieza siempre con la escena limpia |
| Con Ctrl+C a medio movimiento, el orquestador se cerraba pero **el brazo seguía** hasta acabarlo | Se para en el acto |
| Con el ordenador cargado, un movimiento cortado acababa en `ERROR`, y se podía usar una posición del brazo atrasada: la ficha habría quedado girada | Sigue desde donde está, y el giro se calcula en vez de medirse |
| El orquestador ocupaba un núcleo entero del ordenador solo con escuchar al brazo, y el nodo de fichas otros dos mirando todas las imágenes | Un tercio de núcleo y uno (mira como mucho 5 imágenes por segundo): queda más ordenador para mover el robot |
| Bajaba a por una ficha aunque los dedos cayeran encima de la de al lado (MoveIt no sabe que está ahí) | Coge otra igual o pide que las separen |
| Con sombras o con la mesa clara se perdían fichas: 126 vistas de 210 | 210 de 210 |
| La O salía tumbada la mitad de las veces | Sale a lo largo de la ficha (puede quedar boca abajo: es simétrica) |
| Solo se usaban 5 huecos | Los 6 |

## Comprobado en simulación

Con la visión de verdad, comprobando el agarre y con las fichas repartidas al azar, las 47 de estas 10 palabras quedan
en su hueco y derechas (la O puede quedar boca abajo):

| Palabras | A cuánto del centro del hueco | Torcidas | Velocidad (general y al coger y dejar) |
|---|---|---|---|
| VALOBO | 0,1-0,7 mm | 0,0° | La de `mesa.yaml`: 0,1 y 0,05 |
| BOLAVW, WALABO, VOLABA, LOBO, WAVO, LOLA, BOBO, BOLA y OLA | 0,0-0,7 mm | 0,1° como mucho | 0,5 y 0,3, para acabar antes |

Es el error de la visión y del robot simulados: con la cámara y la mesa reales hay que sumarle el de la calibración.

- Todos los fallos de la tabla «Si algo falla», y tres palabras seguidas con un agarre fallido por medio.
- Ctrl+C con el brazo en marcha: se para en el acto.
- 25 arranques seguidos con el ordenador saturado, todos bien.
- 1052 imágenes estropeadas (cortadas, negras, con ruido…): el nodo de fichas no se ha parado con ninguna.

## Falta comprobar con el robot real

- Que la anchura de la pinza que se lee abierta coincide con la pedida (±5 mm). Si no, dirá que «tendría que haberse
  abierto» y no bajará.
- La visión con la cámara y la luz definitivas.
- Los huecos 3, 4 y 5: con el robot real solo se ha llegado a palabras de 3 letras.
- Una parada de seguridad a medias, y quitar y poner el cable de la cámara y de la red.
