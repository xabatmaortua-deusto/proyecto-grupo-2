def test_resumir_letras():
    from herramientas.evaluacion_final import resumir_letras

    registros = [
        {'real': 'A', 'predichas': ['A', 'A', '?']},
        {'real': 'B', 'predichas': ['A', 'B']},
    ]

    resultado = resumir_letras(registros)

    assert resultado['total'] == 5
    assert resultado['correctas'] == 3
    assert resultado['accuracy'] == pytest.approx(0.6)


def test_resumir_por_persona_y_luz():
    from herramientas.evaluacion_final import resumir_por

    registros = [
        {
            'persona': 'ane',
            'luz': 'dia',
            'real': 'A',
            'predichas': ['A', 'A'],
        },
        {
            'persona': 'xabier',
            'luz': 'artificial',
            'real': 'B',
            'predichas': ['B', '?'],
        },
    ]

    personas = {
        r['persona']: r
        for r in resumir_por(registros, 'persona')
    }

    luces = {
        r['luz']: r
        for r in resumir_por(registros, 'luz')
    }

    assert personas['ane']['accuracy'] == 1.0
    assert personas['xabier']['accuracy'] == 0.5
    assert luces['dia']['accuracy'] == 1.0
    assert luces['artificial']['accuracy'] == 0.5


def test_resumir_palabras():
    from herramientas.evaluacion_final import resumir_palabras

    registros = [
        {'real': 'BOLA', 'reconocida': 'BOLA'},
        {'real': 'LOBO', 'reconocida': 'LOBO'},
        {'real': 'VALLA', 'reconocida': 'VALA'},
    ]

    resultado = resumir_palabras(registros)

    assert resultado['total'] == 3
    assert resultado['correctas'] == 2
    assert resultado['accuracy'] == pytest.approx(2 / 3)


def test_procesar_video_una_sola_vez(monkeypatch):
    from herramientas.evaluacion_final import (
        procesar_letras,
        resumir_por,
    )

    llamadas = []

    def predecir_falso(reconocer, ruta):
        llamadas.append(ruta)
        return ['A', 'A', '?']

    monkeypatch.setattr(
        'signos_gestos.comun.evaluar.predecir_video',
        predecir_falso
    )

    videos = [
        {
            'ruta': 'video1.mp4',
            'real': 'A',
            'persona': 'ane',
            'luz': 'dia',
        },
    ]

    registros = procesar_letras(
        lambda: lambda frame: 'A',
        videos,
        'clasico'
    )

    resumir_por(registros, 'real')
    resumir_por(registros, 'persona')
    resumir_por(registros, 'luz')

    assert llamadas == ['video1.mp4']
    assert registros[0]['via'] == 'clasico'
import pytest

from herramientas.evaluacion_final import (
    CLASES,
    normalizar,
    metricas_letras,
    matriz_letras,
    metricas_palabras,
    agrupar,
)


def test_normalizar_nada():
    assert normalizar('?') == 'nada'
    assert normalizar('nada') == 'nada'
    assert normalizar('A') == 'A'


def test_metricas_letras():
    m = metricas_letras(
        ['A', 'B', 'V', 'nada', 'nada'],
        ['A', 'B', '?', '?', 'W']
    )

    assert m['total'] == 5
    assert m['correctas'] == 3
    assert m['accuracy'] == pytest.approx(0.6)
    assert m['rechazos'] == 1
    assert m['tasa_rechazo'] == pytest.approx(1 / 3)
    assert m['falsas_activaciones'] == 1
    assert m['tasa_falsas_activaciones'] == pytest.approx(0.5)


def test_rechazar_nada_es_correcto():
    m = metricas_letras(['nada'], ['?'])
    assert m['accuracy'] == 1.0
    assert m['falsas_activaciones'] == 0
    assert m['tasa_rechazo'] is None


def test_sin_ejemplos_nada():
    m = metricas_letras(['A', 'B'], ['A', 'B'])
    assert m['accuracy'] == 1.0
    assert m['tasa_falsas_activaciones'] is None


def test_metricas_vacias():
    m = metricas_letras([], [])
    assert m['total'] == 0
    assert m['accuracy'] is None
    assert m['tasa_rechazo'] is None


def test_matriz_confusion():
    m = matriz_letras(
        ['A', 'B', 'V', 'nada', 'nada'],
        ['A', 'B', '?', '?', 'W']
    )

    i = {c: n for n, c in enumerate(CLASES)}

    assert m.shape == (7, 7)
    assert m.sum() == 5
    assert m.trace() == 3
    assert m[i['V'], i['nada']] == 1
    assert m[i['nada'], i['W']] == 1
    assert m[i['nada'], i['nada']] == 1


def test_etiqueta_desconocida():
    with pytest.raises(ValueError):
        matriz_letras(['A'], ['X'])


def test_longitudes_diferentes():
    with pytest.raises(ValueError):
        metricas_letras(['A', 'B'], ['A'])

    with pytest.raises(ValueError):
        matriz_letras(['A', 'B'], ['A'])

    with pytest.raises(ValueError):
        metricas_palabras(['BOLA'], [])


def test_metricas_palabras():
    m = metricas_palabras(
        ['BOLA', 'LOBO', 'VALLA'],
        ['BOLA', 'LOBO', 'VALA']
    )

    assert m['total'] == 3
    assert m['correctas'] == 2
    assert m['accuracy'] == pytest.approx(2 / 3)


def test_agrupar_personas_y_luz():
    registros = [
        {'persona': 'ane', 'luz': 'dia'},
        {'persona': 'ane', 'luz': 'artificial'},
        {'persona': 'xabier', 'luz': 'dia'},
    ]

    personas = agrupar(registros, 'persona')
    luces = agrupar(registros, 'luz')

    assert len(personas['ane']) == 2
    assert len(personas['xabier']) == 1
    assert len(luces['dia']) == 2
    assert len(luces['artificial']) == 1


def test_identificar_video():
    from datetime import datetime
    from herramientas.evaluacion_final import identificar_video

    persona, instante = identificar_video(
        'datos/videos/A/xabier_20261210-103000.mp4'
    )

    assert persona == 'xabier'
    assert instante == datetime(2026, 12, 10, 10, 30)


def test_identificar_luz():
    from datetime import datetime
    from herramientas.evaluacion_final import identificar_luz

    sesiones = [
        {
            'persona': 'xabier',
            'inicio': datetime(2026, 12, 10, 10),
            'fin': datetime(2026, 12, 10, 11),
            'luz': 'dia',
        },
        {
            'persona': 'xabier',
            'inicio': datetime(2026, 12, 10, 16),
            'fin': datetime(2026, 12, 10, 17),
            'luz': 'artificial',
        },
    ]

    assert identificar_luz(
        'xabier', datetime(2026, 12, 10, 10, 30), sesiones
    ) == 'dia'

    assert identificar_luz(
        'xabier', datetime(2026, 12, 10, 16, 30), sesiones
    ) == 'artificial'

    with pytest.raises(ValueError):
        identificar_luz(
            'xabier', datetime(2026, 12, 10, 13), sesiones
        )

    with pytest.raises(ValueError):
        identificar_luz(
            'xabier', datetime(2026, 12, 10, 10, 30),
            sesiones + [sesiones[0]]
        )


def test_exportar_resultados(tmp_path):
    import csv
    from herramientas.evaluacion_final import exportar_resultados

    letras = [
        {
            'via': 'clasico',
            'persona': 'ane',
            'luz': 'dia',
            'real': 'A',
            'predichas': ['A', '?']
        },
        {
            'via': 'dl',
            'persona': 'ane',
            'luz': 'dia',
            'real': 'A',
            'predichas': ['A', 'A']
        }
    ]

    palabras = [
        {
            'via': 'clasico',
            'persona': 'ane',
            'luz': 'dia',
            'real': 'BOLA',
            'reconocida': 'BOA'
        },
        {
            'via': 'dl',
            'persona': 'ane',
            'luz': 'dia',
            'real': 'BOLA',
            'reconocida': 'BOLA'
        }
    ]

    exportar_resultados(tmp_path, letras, palabras)

    archivos = [
        'comparacion_mano.csv',
        'comparacion_letras.csv',
        'comparacion_personas.csv',
        'comparacion_luz.csv',
        'comparacion_palabras.csv',
        'resumen_palabras.csv',
        'matriz_clasico.csv',
        'matriz_clasico.png',
        'matriz_dl.csv',
        'matriz_dl.png'
    ]

    for archivo in archivos:
        assert (tmp_path / archivo).is_file()
        assert (tmp_path / archivo).stat().st_size > 0

    with (tmp_path / 'comparacion_mano.csv').open() as f:
        filas = {
            r['via']: r
            for r in csv.DictReader(f, delimiter=';')
        }

    assert float(filas['clasico']['accuracy']) == 0.5
    assert float(filas['dl']['accuracy']) == 1.0


def test_preparar_videos(tmp_path):
    from datetime import datetime
    from herramientas.evaluacion_final import preparar_videos

    carpeta = tmp_path / 'A'
    carpeta.mkdir()

    (carpeta / 'ane_20261210-103000.mp4').touch()
    (carpeta / 'xabier_20261210-103000.mp4').touch()

    sesiones = [
        {
            'persona': 'ane',
            'inicio': datetime(2026, 12, 10, 10),
            'fin': datetime(2026, 12, 10, 11),
            'luz': 'dia',
        }
    ]

    videos = preparar_videos(
        tmp_path, ['ane'], sesiones, ['A']
    )

    assert len(videos) == 1
    assert videos[0]['persona'] == 'ane'
    assert videos[0]['luz'] == 'dia'
    assert videos[0]['real'] == 'A'


def test_preparar_videos_sin_personas(tmp_path):
    from herramientas.evaluacion_final import preparar_videos

    with pytest.raises(ValueError):
        preparar_videos(tmp_path, [], [])


def test_preparar_videos_sin_datos(tmp_path):
    from herramientas.evaluacion_final import preparar_videos

    with pytest.raises(ValueError):
        preparar_videos(tmp_path, ['ane'], [])


def test_cargar_sesiones(tmp_path):
    from herramientas.evaluacion_final import cargar_sesiones

    ruta = tmp_path / 'sesiones.csv'

    ruta.write_text(
        'persona;inicio;fin;luz\n'
        'ane;2026-12-10 10:00:00;2026-12-10 11:00:00;dia\n',
        encoding='utf-8'
    )

    sesiones = cargar_sesiones(ruta)

    assert len(sesiones) == 1
    assert sesiones[0]['persona'] == 'ane'
    assert sesiones[0]['luz'] == 'dia'
    assert sesiones[0]['inicio'].hour == 10


def test_cargar_sesiones_invalidas(tmp_path):
    from herramientas.evaluacion_final import cargar_sesiones

    ruta = tmp_path / 'sesiones.csv'

    ruta.write_text(
        'persona;inicio;fin;luz\n'
        'ane;2026-12-10 11:00:00;2026-12-10 10:00:00;dia\n',
        encoding='utf-8'
    )

    with pytest.raises(ValueError):
        cargar_sesiones(ruta)


def test_evaluacion_integral(tmp_path, monkeypatch):
    from herramientas.evaluacion_final import ejecutar_evaluacion_mano
    import signos_gestos.comun.evaluar as evaluar
    import signos_gestos.dl.reconocer as dl

    llamadas = []

    def predecir_falso(reconocer, ruta):
        llamadas.append(ruta)
        return ['A'] * 12

    class ReconocedorFalso:
        def __init__(self, ruta):
            pass

        def reconocer(self, frame):
            return 'A'

        def cerrar(self):
            pass

    monkeypatch.setattr(evaluar, 'predecir_video', predecir_falso)
    monkeypatch.setattr(
        evaluar, 'crear_clasico', lambda: lambda frame: 'A'
    )
    monkeypatch.setattr(dl, 'ReconocedorDL', ReconocedorFalso)

    modelo = tmp_path / 'modelo.pt'
    modelo.touch()

    letras = [{
        'ruta': 'letra.mp4',
        'persona': 'ane',
        'luz': 'dia',
        'real': 'A',
    }]

    palabras = [{
        'ruta': 'palabra.mp4',
        'persona': 'ane',
        'luz': 'dia',
        'real': 'A',
    }]

    salida = tmp_path / 'resultados'

    r_letras, r_palabras = ejecutar_evaluacion_mano(
        letras, palabras, modelo, salida
    )

    assert len(r_letras) == 2
    assert len(r_palabras) == 2
    assert llamadas.count('letra.mp4') == 2
    assert llamadas.count('palabra.mp4') == 2

    assert (salida / 'comparacion_mano.csv').is_file()
    assert (salida / 'comparacion_palabras.csv').is_file()
    assert (salida / 'matriz_clasico.png').is_file()
    assert (salida / 'matriz_dl.png').is_file()


@pytest.fixture
def division_modelo():
    return {
        'personas_train': ['persona1', 'persona2'],
        'personas_val': ['persona3'],
        'personas_test': ['persona4'],
        'provisional': False,
    }


def test_division_correcta(division_modelo):
    from herramientas.evaluacion_final import comprobar_division

    comprobar_division(division_modelo, ['persona4'])


def test_modelo_provisional(division_modelo):
    from herramientas.evaluacion_final import comprobar_division

    division_modelo['provisional'] = True

    with pytest.raises(ValueError):
        comprobar_division(division_modelo, ['persona4'])


def test_persona_entrenamiento_en_test(division_modelo):
    from herramientas.evaluacion_final import comprobar_division

    with pytest.raises(ValueError):
        comprobar_division(division_modelo, ['persona1'])


def test_solapamiento_division(division_modelo):
    from herramientas.evaluacion_final import comprobar_division

    division_modelo['personas_test'] = ['persona3']

    with pytest.raises(ValueError):
        comprobar_division(division_modelo, ['persona3'])


def test_modelo_sin_metadatos():
    from herramientas.evaluacion_final import comprobar_division

    with pytest.raises(ValueError):
        comprobar_division({}, ['persona4'])
