"""E1: evaluación final de los métodos de reconocimiento."""

import numpy as np

from signos_gestos.comun.evaluar import (
    LETRAS,
    formar_palabra,
)

CLASES = list(LETRAS) + ['nada']


def normalizar(etiqueta):
    """Unifica la clase nada y la salida de rechazo '?'."""
    return 'nada' if etiqueta == '?' else etiqueta


def metricas_letras(reales, predichas):
    """Calcula métricas de letras, rechazos y falsas activaciones."""
    if len(reales) != len(predichas):
        raise ValueError('Número diferente de etiquetas y predicciones')

    reales = [normalizar(r) for r in reales]
    predichas = [normalizar(p) for p in predichas]

    total = len(reales)
    correctas = sum(r == p for r, p in zip(reales, predichas))
    letras_validas = sum(r != 'nada' for r in reales)

    rechazos = sum(
        r != 'nada' and p == 'nada'
        for r, p in zip(reales, predichas)
    )

    ejemplos_nada = sum(r == 'nada' for r in reales)

    falsas_activaciones = sum(
        r == 'nada' and p != 'nada'
        for r, p in zip(reales, predichas)
    )

    return {
        'total': total,
        'correctas': correctas,
        'accuracy': correctas / total if total else None,
        'letras_validas': letras_validas,
        'rechazos': rechazos,
        'tasa_rechazo': (
            rechazos / letras_validas if letras_validas else None
        ),
        'ejemplos_nada': ejemplos_nada,
        'falsas_activaciones': falsas_activaciones,
        'tasa_falsas_activaciones': (
            falsas_activaciones / ejemplos_nada
            if ejemplos_nada else None
        ),
    }


def matriz_letras(reales, predichas):
    """Matriz de confusión incluyendo la clase nada."""
    if len(reales) != len(predichas):
        raise ValueError('Número diferente de etiquetas y predicciones')

    indices = {clase: i for i, clase in enumerate(CLASES)}
    matriz = np.zeros((len(CLASES), len(CLASES)), dtype=int)

    for real, predicha in zip(reales, predichas):
        real = normalizar(real)
        predicha = normalizar(predicha)

        if real not in indices or predicha not in indices:
            raise ValueError(
                f'Etiquetas desconocidas: {real}, {predicha}'
            )

        matriz[indices[real], indices[predicha]] += 1

    return matriz


def metricas_palabras(reales, predichas):
    """Calcula el acierto de palabras completas."""
    if len(reales) != len(predichas):
        raise ValueError('Número diferente de palabras y predicciones')

    total = len(reales)
    correctas = sum(r == p for r, p in zip(reales, predichas))

    return {
        'total': total,
        'correctas': correctas,
        'accuracy': correctas / total if total else None,
    }


def agrupar(registros, campo):
    """Agrupa resultados por un campo."""
    grupos = {}

    for registro in registros:
        clave = registro[campo]
        grupos.setdefault(clave, []).append(registro)

    return grupos


def procesar_letras(crear_reconocer, videos, via):
    """Procesa cada vídeo una vez y conserva sus predicciones."""
    from signos_gestos.comun.evaluar import predecir_video

    registros = []

    for video in videos:
        reconocer = crear_reconocer()

        try:
            predichas = predecir_video(
                reconocer,
                str(video['ruta'])
            )
        finally:
            propietario = getattr(reconocer, '__self__', None)
            cerrar = getattr(propietario, 'cerrar', None)

            if callable(cerrar):
                cerrar()

        if not predichas:
            raise ValueError(
                f"Vídeo sin fotogramas: {video['ruta']}"
            )

        registros.append({
            **video,
            'via': via,
            'predichas': predichas,
        })

    return registros


def resumir_letras(registros):
    """Calcula métricas a partir de predicciones ya realizadas."""
    reales = []
    predichas = []

    for registro in registros:
        p = registro['predichas']
        reales.extend([registro['real']] * len(p))
        predichas.extend(p)

    return metricas_letras(reales, predichas)


def resumir_por(registros, campo):
    """Calcula métricas agrupadas sin repetir las predicciones."""
    filas = []

    for clave, grupo in sorted(agrupar(registros, campo).items()):
        filas.append({
            campo: clave,
            **resumir_letras(grupo),
        })

    return filas


def procesar_palabras(crear_reconocer, videos, via):
    """Reconoce palabras utilizando la clase Palabra existente."""
    registros = procesar_letras(crear_reconocer, videos, via)

    return [
        {
            **registro,
            'reconocida': formar_palabra(registro['predichas']),
        }
        for registro in registros
    ]


def resumir_palabras(registros):
    """Calcula el acierto de palabras completas."""
    return metricas_palabras(
        [r['real'] for r in registros],
        [r['reconocida'] for r in registros],
    )


def identificar_video(ruta):
    """Extrae la persona, fecha y hora del nombre del vídeo."""
    from pathlib import Path
    from datetime import datetime

    nombre = Path(ruta).stem
    persona, fecha = nombre.split('_', 1)

    instante = datetime.strptime(fecha, '%Y%m%d-%H%M%S')

    return persona.lower(), instante


def identificar_luz(persona, instante, sesiones):
    """Busca la sesión correspondiente a una grabación."""
    coincidencias = [
        s for s in sesiones
        if s['persona'].lower() == persona.lower()
        and s['inicio'] <= instante <= s['fin']
    ]

    if len(coincidencias) != 1:
        raise ValueError(
            f'Sesión ausente o ambigua: {persona}, {instante}'
        )

    luz = coincidencias[0]['luz']

    if luz not in ('dia', 'artificial'):
        raise ValueError(f'Iluminación desconocida: {luz}')

    return luz


def guardar_tabla(ruta, filas):
    """Guarda una tabla de resultados en formato CSV."""
    import csv
    from pathlib import Path

    if not filas:
        raise ValueError('No hay resultados para guardar')

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    with ruta.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(
            f,
            fieldnames=list(filas[0]),
            delimiter=';'
        )
        escritor.writeheader()
        escritor.writerows(filas)


def guardar_matriz(carpeta, registros, via):
    """Guarda la matriz de confusión en CSV y PNG."""
    from pathlib import Path
    from signos_gestos.comun.evaluar import guardar

    carpeta = Path(carpeta)

    reales = []
    predichas = []

    for registro in registros:
        p = registro['predichas']
        reales.extend([registro['real']] * len(p))
        predichas.extend(p)

    matriz = matriz_letras(reales, predichas)

    filas = [
        {'letra': clase}
        for clase in CLASES
    ] + [{'letra': 'total'}]

    destino = carpeta / via

    guardar(
        str(destino),
        matriz,
        CLASES,
        filas,
        f'Evaluacion final - {via}'
    )

    (destino / 'matriz.csv').replace(
        carpeta / f'matriz_{via}.csv'
    )

    (destino / 'matriz.png').replace(
        carpeta / f'matriz_{via}.png'
    )

    (destino / 'resumen.csv').unlink()
    destino.rmdir()


def exportar_resultados(carpeta, letras, palabras):
    """Genera las tablas comparativas y matrices de ambas vias."""
    from pathlib import Path

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    globales = []
    por_letra = []
    por_persona = []
    por_luz = []
    por_palabra = []
    resumen_palabras = []

    for via, registros in sorted(agrupar(letras, 'via').items()):

        globales.append({
            'via': via,
            **resumir_letras(registros)
        })

        for campo, destino in [
            ('real', por_letra),
            ('persona', por_persona),
            ('luz', por_luz)
        ]:
            destino.extend(
                {'via': via, **fila}
                for fila in resumir_por(registros, campo)
            )

        guardar_matriz(carpeta, registros, via)

    for via, registros in sorted(agrupar(palabras, 'via').items()):

        resumen_palabras.append({
            'via': via,
            **resumir_palabras(registros)
        })

        for r in registros:
            por_palabra.append({
                'via': via,
                'persona': r['persona'],
                'luz': r['luz'],
                'real': r['real'],
                'reconocida': r['reconocida'],
                'correcta': r['real'] == r['reconocida']
            })

    guardar_tabla(carpeta / 'comparacion_mano.csv', globales)
    guardar_tabla(carpeta / 'comparacion_letras.csv', por_letra)
    guardar_tabla(carpeta / 'comparacion_personas.csv', por_persona)
    guardar_tabla(carpeta / 'comparacion_luz.csv', por_luz)

    if por_palabra:
        guardar_tabla(
            carpeta / 'comparacion_palabras.csv',
            por_palabra
        )
        guardar_tabla(
            carpeta / 'resumen_palabras.csv',
            resumen_palabras
        )


def preparar_videos(carpeta, personas, sesiones, etiquetas=None):
    """Selecciona los vídeos de test y añade sus metadatos."""
    from signos_gestos.comun.evaluar import buscar_videos

    if not personas:
        raise ValueError('Es obligatorio indicar las personas de test')

    encontrados = buscar_videos(
        str(carpeta),
        etiquetas=etiquetas,
        personas=personas
    )

    if not encontrados:
        raise ValueError(f'No hay vídeos de test en {carpeta}')

    videos = []

    for real, ruta in encontrados:
        persona, instante = identificar_video(ruta)
        luz = identificar_luz(persona, instante, sesiones)

        videos.append({
            'ruta': ruta,
            'real': real,
            'persona': persona,
            'luz': luz,
        })

    presentes = {v['persona'] for v in videos}
    esperadas = {p.lower() for p in personas}

    if presentes != esperadas:
        raise ValueError(
            f'Faltan vídeos de las personas: {esperadas - presentes}'
        )

    return videos


def ejecutar_evaluacion_mano(
    videos_letras,
    videos_palabras,
    ruta_modelo,
    salida
):
    """Compara la vía clásica y ResNet18 sobre los mismos vídeos."""
    from pathlib import Path
    from signos_gestos.comun.evaluar import crear_clasico
    from signos_gestos.dl.reconocer import ReconocedorDL

    if not Path(ruta_modelo).is_file():
        raise FileNotFoundError(ruta_modelo)

    if not videos_letras or not videos_palabras:
        raise ValueError('Faltan vídeos de letras o palabras')

    vias = {
        'clasico': crear_clasico,
        'dl': lambda: ReconocedorDL(
            str(ruta_modelo)
        ).reconocer,
    }

    letras = []
    palabras = []

    for via, crear_reconocer in vias.items():
        print(f'Evaluando letras: {via}', flush=True)

        letras.extend(
            procesar_letras(
                crear_reconocer,
                videos_letras,
                via
            )
        )

        print(f'Evaluando palabras: {via}', flush=True)

        palabras.extend(
            procesar_palabras(
                crear_reconocer,
                videos_palabras,
                via
            )
        )

    exportar_resultados(salida, letras, palabras)

    return letras, palabras


def cargar_sesiones(ruta):
    """Carga el registro de sesiones desde un CSV."""
    import csv
    from datetime import datetime

    sesiones = []

    with open(ruta, encoding='utf-8-sig', newline='') as f:
        lector = csv.DictReader(f, delimiter=';')

        campos = {'persona', 'inicio', 'fin', 'luz'}

        if not campos.issubset(lector.fieldnames or []):
            raise ValueError('Faltan columnas en el registro')

        for fila in lector:
            persona = fila['persona'].strip().lower()
            inicio = datetime.fromisoformat(fila['inicio'])
            fin = datetime.fromisoformat(fila['fin'])
            luz = fila['luz'].strip().lower()

            if not persona:
                raise ValueError('Persona vacía')

            if inicio >= fin:
                raise ValueError('Intervalo de sesión incorrecto')

            if luz not in ('dia', 'artificial'):
                raise ValueError(f'Iluminación desconocida: {luz}')

            sesiones.append({
                'persona': persona,
                'inicio': inicio,
                'fin': fin,
                'luz': luz,
            })

    if not sesiones:
        raise ValueError('Registro de sesiones vacío')

    return sesiones


def main():
    """Ejecuta la evaluación de la mano desde terminal."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description='E1: evaluación final de la mano'
    )

    parser.add_argument('--personas', nargs='+', required=True)
    parser.add_argument('--sesiones', required=True)
    parser.add_argument('--modelo', required=True)
    parser.add_argument('--videos', default='datos/videos')
    parser.add_argument('--palabras', default='datos/palabras')
    parser.add_argument(
        '--salida',
        default='docs/figuras/evaluacion_final'
    )

    parser.add_argument(
        '--confirmar-test',
        action='store_true',
        help='Confirma que los modelos y umbrales son definitivos'
    )

    args = parser.parse_args()

    if not args.confirmar_test:
        parser.error('Es necesario confirmar la evaluación final')

    salida = Path(args.salida)

    if salida.exists():
        parser.error(
            'La carpeta de resultados ya existe. '
            'No se sobrescribirá una evaluación anterior.'
        )

    comprobar_modelo(args.modelo, args.personas)

    sesiones = cargar_sesiones(args.sesiones)

    videos_letras = preparar_videos(
        args.videos,
        args.personas,
        sesiones,
        CLASES
    )

    videos_palabras = preparar_videos(
        args.palabras,
        args.personas,
        sesiones
    )

    faltantes = [
        (persona, luz, clase)
        for persona in args.personas
        for luz in ('dia', 'artificial')
        for clase in CLASES
        if not any(
            v['persona'] == persona.lower()
            and v['luz'] == luz
            and v['real'] == clase
            for v in videos_letras
        )
    ]

    if faltantes:
        parser.error(f'Faltan clases o sesiones de test: {faltantes}')

    ejecutar_evaluacion_mano(
        videos_letras,
        videos_palabras,
        args.modelo,
        salida
    )

    print(f'Resultados guardados en {salida}')



def comprobar_division(datos, personas):
    """Comprueba que el modelo y el conjunto de test son compatibles."""
    campos = {
        'personas_train',
        'personas_val',
        'personas_test',
        'provisional',
    }

    if not campos.issubset(datos):
        raise ValueError('El modelo no contiene la división del dataset')

    if datos['provisional']:
        raise ValueError('No se puede evaluar un modelo provisional')

    def conjunto(valores):
        return {str(p).strip().lower() for p in valores}

    train = conjunto(datos['personas_train'])
    val = conjunto(datos['personas_val'])
    test = conjunto(datos['personas_test'])
    seleccionadas = conjunto(personas)

    if not train or not val or not test:
        raise ValueError('División del dataset incompleta')

    if train & val or train & test or val & test:
        raise ValueError('Existe solapamiento entre los conjuntos')

    if seleccionadas != test:
        raise ValueError(
            'Las personas seleccionadas no coinciden con el test'
        )


def comprobar_modelo(ruta, personas):
    """Comprueba los metadatos del modelo antes de evaluar."""
    import torch

    datos = torch.load(str(ruta), map_location='cpu')

    comprobar_division(datos, personas)


if __name__ == '__main__':
    main()
