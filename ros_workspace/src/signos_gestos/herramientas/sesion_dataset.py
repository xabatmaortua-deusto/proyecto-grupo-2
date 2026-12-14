r"""Sesión guiada del dataset de manos: fotos, vídeos de letras y palabras, sin saltarse nada.

Qué hace
--------
Una sesión es UNA persona con UNA luz (dia o artificial). La herramienta lleva a la persona
paso a paso por todo lo que tiene que grabar (docs/DATASET.md, apartado 4) y en la pantalla
dice siempre qué toca hacer:

    1. Fotos: 10 por letra (A B L O V W), cada una con una variación distinta  -> 60 fotos
    2. Vídeos: 3 de 5 s por clase (A B L O V W y «nada»), cada uno distinto     -> 21 vídeos
    3. Palabras: las asignadas a esa persona (PALABRAS, abajo), una vez cada una -> 2 o 3

Los ficheros salen con los nombres y carpetas de siempre, así que el resto de herramientas
(recortar_fotos.py, grabar_letras.py --video, evaluar...) los leen sin cambios:

    datos/fotos/<LETRA>/<persona>_<fecha>.jpg
    datos/videos/<LETRA>/<persona>_<fecha>.mp4      (vídeo limpio: sin espejo ni dibujos)
    datos/palabras/<PALABRA>/<persona>_<fecha>.mp4

Cada fichero se apunta en datos/sesiones/<persona>.csv (fichero, persona, luz, tipo, clave,
variante, fecha). Uno por persona, para que al subirlos al Drive nadie pise el de otro. Con él:
    - se sabe qué luz tiene cada fichero sin cambiar los nombres;
    - si se cierra a medias, al volver a lanzarlo con la misma persona y luz sigue donde se quedó;
    - con la r se borra lo último (fichero y fila) y se repite.

Uso (desde Windows, que es donde se ve la cámara ELP; solo hace falta OpenCV)
-----------------------------------------------------------------------------
    python herramientas/sesion_dataset.py --persona ane --luz dia [--camara 1]

Teclas (con la ventana seleccionada)
------------------------------------
    ESPACIO  foto: cuenta atrás de 2 s y foto · vídeo de letra: cuenta atrás y 5 s de grabación
             palabra: empieza a grabar (cuenta atrás de 3 s) y, otra vez ESPACIO, termina
    r        borra lo último que se ha guardado en esta sesión y lo vuelve a pedir
    e/E g/G b/B a p   ajustes de la cámara, como en ajustar_camara.py (antes de empezar)
    q        salir (se puede seguir después)

Técnicas vistas en clase (tema 4): cv2.VideoCapture, cv2.VideoWriter, cv2.imshow y cv2.putText.
"""
import argparse
import csv
import os
import sys
import time

import cv2

CARPETA_HERRAMIENTAS = os.path.dirname(os.path.abspath(__file__))
CARPETA_PAQUETE = os.path.dirname(CARPETA_HERRAMIENTAS)
sys.path.insert(0, CARPETA_HERRAMIENTAS)

from ajustar_camara import abrir_camara, ajustar, escribir, limpiar_persona  # noqa: E402

CARPETA_DATOS = os.path.join(CARPETA_PAQUETE, 'datos')
CARPETA_REGISTROS = os.path.join(CARPETA_DATOS, 'sesiones')
CAMPOS = ['fichero', 'persona', 'luz', 'tipo', 'clave', 'variante', 'fecha']

LETRAS = ['A', 'B', 'L', 'O', 'V', 'W']
NADA = 'nada'
LUCES = ['dia', 'artificial']
SEGUNDOS_LETRA = 5
SEGUNDOS_MAX_PALABRA = 30
CUENTA = {'foto': 2, 'video': 1, 'palabra': 3}      # segundos de cuenta atrás antes de cada paso
CARPETAS = {'foto': 'fotos', 'video': 'videos', 'palabra': 'palabras'}

# Una foto por variación: así las 10 fotos de cada letra no son casi iguales
VARIANTES_FOTO = [
    'de frente, en el centro',
    'de frente, mas cerca de la camara',
    'de frente, mas lejos de la camara',
    'en la parte izquierda de la imagen',
    'en la parte derecha de la imagen',
    'mas arriba',
    'mas abajo',
    'girando la muneca un poco a la izquierda (20 grados)',
    'girando la muneca un poco a la derecha (20 grados)',
    'como te salga natural',
]
# Las 3 grabaciones de cada clase (docs/DATASET.md, apartado 4.1)
VARIANTES_VIDEO = [
    'de frente, a la distancia normal, moviendo la mano un poco',
    'alejandola y acercandola a la camara',
    'girando la muneca (20 grados) y cambiando la altura',
]
VARIANTES_NADA = [
    'mano en reposo, relajada, sin hacer ninguna letra',
    'subiendo y bajando la mano',
    'pasando de una letra a otra sin pararte en ninguna',
]
INSTRUCCION_PALABRA = ('brazos bajados 2 s, cada letra 1 s, en letra doble suelta el gesto; '
                       'al final baja los brazos 2 s')

# Palabras de cada persona: cada palabra la graban 2 o 3. Una persona nueva: --palabras
PALABRAS = {
    'ainhoa': ['VALLA', 'BLOWAV'],          # BOLA, OLA y LOBO ya los grabó el 10/12
    'ane': ['LOBO', 'OLA', 'BLOWAV'],
    'keltse': ['BOLA', 'VALLA', 'BLOWAV'],
    'xabier': ['LOBO', 'BOLA', 'VALLA'],
}


def fps_valido(fps):
    """Los fps que da la cámara, o 30 si no los sabe.

    Con DirectShow la ELP devuelve -1, y VideoWriter con fps negativos no se abre: quedaba
    un vídeo de 0 bytes.
    """
    return fps if fps and fps > 0 else 30.0


def construir_plan(palabras):
    """Todos los pasos de una sesión, en orden: lista de (tipo, clave, variante)."""
    plan = [('foto', letra, v) for letra in LETRAS for v in VARIANTES_FOTO]
    for clase in LETRAS + [NADA]:
        variantes = VARIANTES_NADA if clase == NADA else VARIANTES_VIDEO
        plan += [('video', clase, v) for v in variantes]
    plan += [('palabra', p, INSTRUCCION_PALABRA) for p in palabras]
    return plan


def ruta_registro(persona):
    """datos/sesiones/<persona>.csv."""
    return os.path.join(CARPETA_REGISTROS, persona + '.csv')


def leer_registro(ruta):
    """Filas del registro (lista vacía si todavía no existe)."""
    if not os.path.exists(ruta):
        return []
    with open(ruta, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def escribir_registro(filas, ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, 'w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS)
        escritor.writeheader()
        escritor.writerows(filas)


def pendientes(plan, filas, persona, luz):
    """Los pasos del plan que faltan, según lo que ya está en el registro para esa persona y luz.

    Se cuenta por (tipo, clave): si ya hay 4 fotos de la A, faltan las variaciones 5 a 10.
    """
    hechas = {}
    for fila in filas:
        if fila['persona'] == persona and fila['luz'] == luz:
            clave = (fila['tipo'], fila['clave'])
            hechas[clave] = hechas.get(clave, 0) + 1
    faltan = []
    for paso in plan:
        clave = paso[:2]
        if hechas.get(clave, 0) > 0:
            hechas[clave] -= 1
        else:
            faltan.append(paso)
    return faltan


def ruta_nueva(tipo, clave, persona, extension):
    """datos/<fotos|videos|palabras>/<clave>/<persona>_<fecha>.<ext>, sin pisar nada."""
    carpeta = os.path.join(CARPETA_DATOS, CARPETAS[tipo], clave)
    os.makedirs(carpeta, exist_ok=True)
    base = os.path.join(carpeta, f"{persona}_{time.strftime('%Y%m%d-%H%M%S')}")
    ruta, n = base + extension, 2
    while os.path.exists(ruta):                     # dos ficheros en el mismo segundo
        ruta, n = f'{base}-{n}{extension}', n + 1
    return ruta


def anotar(ruta, persona, luz, paso):
    """Añade el fichero recién guardado al registro de la persona."""
    filas = leer_registro(ruta_registro(persona))
    filas.append({'fichero': os.path.relpath(ruta, CARPETA_PAQUETE).replace(os.sep, '/'),
                  'persona': persona, 'luz': luz, 'tipo': paso[0], 'clave': paso[1],
                  'variante': paso[2], 'fecha': time.strftime('%Y-%m-%d %H:%M:%S')})
    escribir_registro(filas, ruta_registro(persona))


def deshacer_ultimo(persona, luz):
    """Borra el último fichero de esta persona y luz (y su fila). Devuelve su ruta o None."""
    filas = leer_registro(ruta_registro(persona))
    for i in range(len(filas) - 1, -1, -1):
        if filas[i]['persona'] == persona and filas[i]['luz'] == luz:
            fila = filas.pop(i)
            ruta = os.path.join(CARPETA_PAQUETE, *fila['fichero'].split('/'))
            if os.path.exists(ruta):
                os.remove(ruta)
            escribir_registro(filas, ruta_registro(persona))
            return fila['fichero']
    return None


def dibujar(frame, paso, n_hecho, n_total, persona, luz, estado, resto):
    """Vista en espejo (como un selfie) con lo que toca hacer. El fichero se guarda sin espejo."""
    vista = cv2.flip(frame, 1)
    alto, ancho = vista.shape[:2]
    cv2.rectangle(vista, (0, 0), (ancho, 130), (0, 0, 0), -1)
    if paso is None:
        escribir(vista, 'SESION TERMINADA. Pulsa q para salir.', (30, 80), (0, 255, 0), 1.3)
        return vista
    tipo, clave, variante = paso
    nombre = {'foto': 'FOTO', 'video': f'VIDEO {SEGUNDOS_LETRA} s', 'palabra': 'PALABRA'}[tipo]
    escribir(vista, f'{nombre}:  {clave}', (30, 55), (0, 255, 255), 1.5)
    escribir(vista, variante, (30, 105), (255, 255, 255), 0.75)
    escribir(vista, f'{persona} - luz {luz} - paso {n_hecho + 1} de {n_total}', (ancho - 470, 40),
             (200, 200, 200), 0.6)
    if estado == 'cuenta':
        escribir(vista, f'PREPARATE {resto:.0f}', (ancho // 2 - 200, alto // 2),
                 (0, 220, 255), 2.2)
    elif estado == 'graba':
        cv2.circle(vista, (ancho - 50, 90), 18, (0, 0, 230), -1)
        if tipo == 'video':
            texto = f'GRABANDO {resto:.1f} s'
        else:
            texto = f'GRABANDO {resto:.0f} s (ESPACIO para parar)'
        escribir(vista, texto, (30, alto - 60), (0, 0, 255), 1.0)
    escribir(vista, 'ESPACIO: empezar   r: repetir lo ultimo   q: salir', (30, alto - 20),
             (255, 255, 255), 0.6)
    return vista


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--persona', required=True, help='quién graba: ainhoa, ane, keltse, xabier...')
    ap.add_argument('--luz', required=True, choices=LUCES, help='luz de esta sesión')
    ap.add_argument('--camara', type=int, default=1, help='número de cámara (1, la ELP)')
    ap.add_argument('--palabras', nargs='+', help='si la persona no está en PALABRAS')
    args = ap.parse_args()

    persona = limpiar_persona(args.persona)
    palabras = [p.upper() for p in args.palabras] if args.palabras else PALABRAS.get(persona)
    if not persona or palabras is None:
        raise SystemExit(f'{persona!r} no tiene palabras asignadas: usa --palabras LOBO BOLA ...')
    plan = construir_plan(palabras)
    faltan = pendientes(plan, leer_registro(ruta_registro(persona)), persona, args.luz)
    print(f'{persona}, luz {args.luz}: faltan {len(faltan)} de {len(plan)} pasos')

    cap = abrir_camara(args.camara)
    if not cap.isOpened():
        raise SystemExit(f'No se pudo abrir la cámara {args.camara}')
    fps = fps_valido(cap.get(cv2.CAP_PROP_FPS))
    cv2.namedWindow('Sesion dataset', cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    estado, t_estado, escritor, ruta = 'espera', 0.0, None, None

    while True:
        ok, frame = cap.read()
        if not ok:
            print('La cámara no da imagen')
            break
        ahora = time.monotonic()
        paso = faltan[0] if faltan else None
        cuenta = CUENTA[paso[0]] if paso else 0

        terminado = False
        if estado == 'cuenta' and ahora - t_estado >= cuenta:
            if paso[0] == 'foto':
                ruta = ruta_nueva(*paso[:2], persona, '.jpg')
                cv2.imencode('.jpg', frame)[1].tofile(ruta)      # tofile: admite tildes
                terminado = True
            else:
                ruta = ruta_nueva(*paso[:2], persona, '.mp4')
                escritor = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                           frame.shape[1::-1])
                if not escritor.isOpened():              # sin esto quedaban vídeos de 0 bytes
                    os.remove(ruta)
                    raise SystemExit(f'No se pudo crear el vídeo {ruta} (fps={fps})')
                estado, t_estado = 'graba', ahora
        if estado == 'graba':
            escritor.write(frame)                                # el fotograma limpio
            dur = ahora - t_estado
            limite = SEGUNDOS_LETRA if paso[0] == 'video' else SEGUNDOS_MAX_PALABRA
            if dur >= limite:
                escritor.release()
                terminado = True
        if terminado:
            anotar(ruta, persona, args.luz, paso)
            print(f'  guardado {os.path.relpath(ruta, CARPETA_PAQUETE)}  ({paso[2]})')
            faltan.pop(0)
            estado = 'espera'

        if estado == 'cuenta':
            resto = cuenta - (ahora - t_estado)
        elif estado == 'graba':
            resto = SEGUNDOS_LETRA - (ahora - t_estado) if paso[0] == 'video' else ahora - t_estado
        else:
            resto = 0
        vista = dibujar(frame, faltan[0] if faltan else None, len(plan) - len(faltan), len(plan),
                        persona, args.luz, estado, resto)
        cv2.imshow('Sesion dataset', vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord('q'), 27):
            if estado == 'graba':                                # no dejar un vídeo a medias
                escritor.release()
                os.remove(ruta)
            break
        parar = estado == 'graba' and tecla == ord(' ') and paso[0] == 'palabra'
        if parar and ahora - t_estado > 2:
            escritor.release()
            anotar(ruta, persona, args.luz, paso)
            print(f'  guardado {os.path.relpath(ruta, CARPETA_PAQUETE)}')
            faltan.pop(0)
            estado = 'espera'
        elif estado == 'espera':
            if tecla == ord(' ') and paso is not None:
                estado, t_estado = 'cuenta', ahora
            elif tecla == ord('r'):
                borrado = deshacer_ultimo(persona, args.luz)
                print(f'  borrado {borrado}: se repite' if borrado else '  no hay nada que borrar')
                faltan = pendientes(plan, leer_registro(ruta_registro(persona)), persona,
                                    args.luz)
            else:
                ajustar(tecla, cap)

    cap.release()
    cv2.destroyAllWindows()
    print(f'{persona}, luz {args.luz}: faltan {len(faltan)} de {len(plan)} pasos')
    print(f'Registro: {ruta_registro(persona)}')


if __name__ == '__main__':
    main()
