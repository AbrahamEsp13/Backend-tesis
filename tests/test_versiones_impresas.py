"""2.6 Versiones A/B impresas: crear y guardar versiones, leer la versión de la hoja y calificar con ella."""
import random

import lectura_hojas as lh
import versiones
from database import Cuestionario
from identificadores import normalizar_preguntas
from test_lectura_hojas import dibujar_hoja, fotografiar

PREGUNTAS = [
    {"pregunta": "Capital de Francia", "opciones": ["a) Roma", "b) París", "c) Lima"], "respuesta_correcta": "b) París",
     "justificacion_pedagogica": "j", "puntuacion": 1},
    {"pregunta": "El Sol es una estrella", "tipo": "verdadero_falso", "opciones": ["Verdadero", "Falso"],
     "respuesta_correcta": "Verdadero", "justificacion_pedagogica": "j", "puntuacion": 1},
    {"pregunta": "2 + 2", "opciones": ["a) 4", "b) 5", "c) 6", "d) 7"], "respuesta_correcta": "a) 4",
     "justificacion_pedagogica": "j", "puntuacion": 1},
]
# Versión B fija: preguntas 3, 1, 2; opciones de la 3 al revés y de la 1 como "Lima, París, Roma"
ORDEN_B = {"preguntas": [2, 0, 1], "opciones": {"2": [3, 2, 1, 0], "0": [2, 1, 0]}}


def ruta(datos, parte):
    return f"/api/cuestionarios/{datos['examen_id']}/{parte}"


def preparar(db, datos, con_b=True):
    cuestionario = db.get(Cuestionario, datos["examen_id"])
    cuestionario.preguntas_json = normalizar_preguntas(PREGUNTAS)
    if con_b:
        ids = [p["id"] for p in cuestionario.preguntas_json]
        cuestionario.versiones_impresas = {"configuracion": {"cantidad": 2}, "ordenes": {"B": {**ORDEN_B, "ids": ids}}}
    db.commit()


# ---------- Crear versiones ----------

def test_generar_versiones_impresas():
    preguntas = normalizar_preguntas(PREGUNTAS)
    ordenes = versiones.generar_versiones_impresas(preguntas, 3, True, True, False, random.Random(1))
    assert set(ordenes) == {"B", "C"}
    for orden in ordenes.values():
        assert sorted(orden["preguntas"]) == [0, 1, 2]
        assert "1" not in orden["opciones"]  # verdadero/falso no se baraja
    # La versión impresa conserva la clave (es para el docente) y sigue a la pregunta original
    b = versiones.preguntas_en_orden(preguntas, {**ORDEN_B, "ids": [p["id"] for p in preguntas]}, con_clave=True)
    assert [p["indice_original"] for p in b] == [2, 0, 1]
    assert b[0]["opciones"] == ["d) 7", "c) 6", "b) 5", "a) 4"] and b[0]["respuesta_correcta"] == "a) 4"


def test_crear_reemplazar_y_quitar_versiones(cliente, clase_con_examen, db):
    preparar(db, clase_con_examen, con_b=False)
    docente = clase_con_examen["docente"]
    url = ruta(clase_con_examen, "versiones-impresas")
    assert [v["letra"] for v in cliente.get(url, headers=docente).json()["versiones"]] == ["A"]

    creadas = cliente.put(url, headers=docente, json={"cantidad": 3, "barajar_preguntas": True, "barajar_opciones": True}).json()
    assert [v["letra"] for v in creadas["versiones"]] == ["A", "B", "C"]
    assert creadas["versiones"][0]["preguntas_json"][0]["pregunta"] == "Capital de Francia"  # A = el original
    assert all("respuesta_correcta" in p for v in creadas["versiones"] for p in v["preguntas_json"])
    # Reimprimir da las mismas versiones
    assert cliente.get(url, headers=docente).json()["versiones"] == creadas["versiones"]

    # Nada que cambie entre versiones, o equivalentes sin generar
    assert cliente.put(url, headers=docente, json={"cantidad": 2, "barajar_preguntas": False, "barajar_opciones": False}).status_code == 400
    sin_variantes = cliente.put(url, headers=docente, json={"cantidad": 2, "barajar_preguntas": False, "barajar_opciones": False, "equivalentes": True})
    assert sin_variantes.status_code == 400 and "equivalentes" in sin_variantes.json()["detail"]

    assert [v["letra"] for v in cliente.put(url, headers=docente, json={"cantidad": 1}).json()["versiones"]] == ["A"]
    assert cliente.get(url, headers=clase_con_examen["estudiante"]).status_code == 403


def test_versiones_con_preguntas_equivalentes(cliente, clase_con_examen, db):
    preparar(db, clase_con_examen, con_b=False)
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    preguntas = [dict(p) for p in cuestionario.preguntas_json]
    preguntas[0]["variantes"] = [{"id": "va_1", "base": versiones.huella(preguntas[0]), "pregunta": "Capital de Italia",
                                  "opciones": ["Roma", "Quito", "Lima"], "correcta": 0, "respuesta_correcta": "Roma"}]
    cuestionario.preguntas_json = preguntas
    db.commit()
    datos = cliente.put(ruta(clase_con_examen, "versiones-impresas"), headers=clase_con_examen["docente"],
                        json={"cantidad": 2, "barajar_preguntas": False, "barajar_opciones": False, "equivalentes": True}).json()
    b = datos["versiones"][1]["preguntas_json"]
    assert b[0]["pregunta"] == "Capital de Italia" and b[0]["respuesta_correcta"] == "Roma"
    assert all("variantes" not in p for v in datos["versiones"] for p in v["preguntas_json"])


# ---------- Leer y registrar ----------

def test_leer_y_registrar_una_hoja_de_la_version_b(cliente, clase_con_examen, db):
    preparar(db, clase_con_examen)
    docente = clase_con_examen["docente"]
    assert cliente.get(ruta(clase_con_examen, "hojas/estudiantes"), headers=docente).json()["versiones"] == ["A", "B"]

    # En la hoja B: 1) "a) 4" está en la posición D; 2) París está en la B; 3) Falso
    hoja = dibujar_hoja([4, 3, 2], {0: 3, 1: 1, 2: 1}, version="B")
    leida = cliente.post(ruta(clase_con_examen, "hojas/leer"), headers=docente,
                         files={"foto": ("hoja.jpg", fotografiar(hoja, angulo=4), "image/jpeg")})
    assert leida.status_code == 200, leida.text
    datos = leida.json()
    assert datos["version"] == "B" and datos["version_sin_leer"] is False
    assert [(r["pregunta"], r["indice_original"], r["indice"], r["opcion"]) for r in datos["lectura"]] == [
        (0, 2, 3, "a) 4"), (1, 0, 1, "b) París"), (2, 1, 1, "Falso")]
    assert datos["preguntas_json"][0]["pregunta"] == "2 + 2"

    registro = cliente.post(ruta(clase_con_examen, "hojas/registrar"), headers=docente, json={
        "estudiante_id": clase_con_examen["usuario_estudiante"]["id"], "version": "B",
        "respuestas": {"0": 3, "1": 1, "2": 1}}).json()["intento"]
    assert registro["puntos_obtenidos"] == 2 and registro["puntos_totales"] == 3
    assert registro["respuestas"] == {"0": "b) París", "1": "Falso", "2": "a) 4"}  # por índice original

    # La revisión la muestra como se imprimió
    revision = cliente.get(f"/api/intentos/{registro['id']}", headers=docente).json()
    assert revision["intento"]["orden"]["preguntas"] == [2, 0, 1]


def test_hoja_sin_fila_de_version_es_la_a_y_el_docente_puede_corregirla(cliente, clase_con_examen, db):
    preparar(db, clase_con_examen)
    docente = clase_con_examen["docente"]
    hoja = dibujar_hoja([3, 2, 4], {0: 1, 1: 0, 2: 0})  # impresa antes de crear versiones
    foto = fotografiar(hoja)
    datos = cliente.post(ruta(clase_con_examen, "hojas/leer"), headers=docente, files={"foto": ("h.jpg", foto, "image/jpeg")}).json()
    assert datos["version"] == "A" and datos["version_sin_leer"] is True
    assert [r["opcion"] for r in datos["lectura"]] == ["b) París", "Verdadero", "a) 4"]

    # El docente elige otra versión: se vuelve a leer con su disposición
    forzada = cliente.post(ruta(clase_con_examen, "hojas/leer"), headers=docente, data={"version": "B"},
                           files={"foto": ("h.jpg", foto, "image/jpeg")}).json()
    assert forzada["version"] == "B" and forzada["preguntas_json"][0]["pregunta"] == "2 + 2"
    assert cliente.post(ruta(clase_con_examen, "hojas/leer"), headers=docente, data={"version": "D"},
                        files={"foto": ("h.jpg", foto, "image/jpeg")}).status_code == 400
    assert cliente.post(ruta(clase_con_examen, "hojas/registrar"), headers=docente, json={
        "estudiante_id": clase_con_examen["usuario_estudiante"]["id"], "version": "C", "respuestas": {}}).status_code == 400


def test_la_fila_de_version_no_afecta_las_marcas():
    hoja = dibujar_hoja([4, 4, 4], {0: 0, 1: 2, 2: 3}, version="C")
    resultado = lh.leer_hoja(fotografiar(hoja, angulo=-3, perspectiva=0.03), [4, 4, 4], con_vista=False,
                             versiones={"A": [4, 4, 4], "B": [4, 4, 4], "C": [4, 4, 4]})
    assert resultado["version"] == "C" and resultado["version_leida"] == "C"
    assert [r["indice"] for r in resultado["lectura"]] == [0, 2, 3]


# ---------- 5.7: imprimir una selección de preguntas ----------

def test_orden_parcial_no_agrega_las_demas_preguntas():
    preguntas = normalizar_preguntas(PREGUNTAS)
    ids = [p["id"] for p in preguntas]
    parcial = {"preguntas": [2, 0], "opciones": {}, "ids": ids, "parcial": True}
    assert versiones.normalizar_orden(parcial, preguntas) == {"preguntas": [2, 0], "opciones": {}, "parcial": True}
    assert versiones.presentadas(parcial, preguntas) == {0, 2}
    assert versiones.presentadas({"preguntas": [2, 0], "opciones": {}, "ids": ids}, preguntas) is None
    assert versiones.normalizar_orden({"preguntas": [2, 0], "opciones": {}, "ids": ids}, preguntas)["preguntas"] == [2, 0, 1]
    # Si el docente borra una pregunta elegida, la selección la pierde (no se cambia por otra)
    assert versiones.presentadas(parcial, preguntas[1:]) == {1}


def test_calificar_solo_las_preguntas_presentadas():
    from calificacion import calificar
    preguntas = normalizar_preguntas(PREGUNTAS)
    respuestas = {"0": preguntas[0]["id_correcta"]}
    assert calificar(preguntas, respuestas)["calificacion"] == round(10 / 3, 2)
    resultado = calificar(preguntas, respuestas, presentadas={0, 2})
    assert resultado["puntos_totales"] == 2 and resultado["puntos_obtenidos"] == 1 and resultado["calificacion"] == 5
    assert len(resultado["respuestas_correctas"]) == 3  # las listas siguen siendo por pregunta


def test_versiones_de_una_seleccion_barajan_solo_esas_preguntas():
    preguntas = normalizar_preguntas(PREGUNTAS)
    ordenes = versiones.generar_versiones_impresas(preguntas, 4, True, True, False, random.Random(3), seleccion=[2, 0])
    for orden in ordenes.values():
        assert sorted(orden["preguntas"]) == [0, 2] and orden["parcial"] is True
        assert set(orden["opciones"]) <= {"0", "2"}
        assert len(versiones.preguntas_en_orden(preguntas, orden, con_clave=True)) == 2


def test_imprimir_leer_y_calificar_una_seleccion(cliente, clase_con_examen, db):
    preparar(db, clase_con_examen, con_b=False)
    docente = clase_con_examen["docente"]
    url = ruta(clase_con_examen, "versiones-impresas")
    ids = [p["id"] for p in db.get(Cuestionario, clase_con_examen["examen_id"]).preguntas_json]

    # Solo "2 + 2" y "Capital de Francia", en ese orden, sin otras versiones
    datos = cliente.put(url, headers=docente, json={"cantidad": 1, "seleccion": [ids[2], ids[0]]}).json()
    assert [v["letra"] for v in datos["versiones"]] == ["A"]
    assert [p["pregunta"] for p in datos["versiones"][0]["preguntas_json"]] == ["2 + 2", "Capital de Francia"]
    assert datos["configuracion"]["seleccion"] == [ids[2], ids[0]]
    assert cliente.get(ruta(clase_con_examen, "hojas/estudiantes"), headers=docente).json()["se_puede_leer"] is True

    # La hoja impresa tiene 2 renglones: "a) 4" (correcta) y "a) Roma" (incorrecta)
    hoja = dibujar_hoja([4, 3], {0: 0, 1: 0})
    leida = cliente.post(ruta(clase_con_examen, "hojas/leer"), headers=docente,
                         files={"foto": ("hoja.jpg", fotografiar(hoja, angulo=2), "image/jpeg")})
    assert leida.status_code == 200, leida.text
    assert [(r["indice_original"], r["opcion"]) for r in leida.json()["lectura"]] == [(2, "a) 4"), (0, "a) Roma")]

    intento = cliente.post(ruta(clase_con_examen, "hojas/registrar"), headers=docente, json={
        "estudiante_id": clase_con_examen["usuario_estudiante"]["id"], "version": "A",
        "respuestas": {"0": 0, "1": 0}}).json()["intento"]
    # La pregunta que no se imprimió no cuenta
    assert intento["puntos_obtenidos"] == 1 and intento["puntos_totales"] == 2 and intento["calificacion"] == 5
    assert intento["orden"] == {"preguntas": [2, 0], "opciones": {}, "parcial": True}

    # Con versiones: la B baraja solo las elegidas
    con_b = cliente.put(url, headers=docente, json={"cantidad": 2, "seleccion": [ids[2], ids[0]]}).json()
    assert sorted(p["indice_original"] for p in con_b["versiones"][1]["preguntas_json"]) == [0, 2]

    # Todas en el orden del examen = sin selección
    assert cliente.put(url, headers=docente, json={"cantidad": 1, "seleccion": ids}).json()["configuracion"] is None


def test_seleccion_invalida(cliente, clase_con_examen, db):
    preparar(db, clase_con_examen, con_b=False)
    docente = clase_con_examen["docente"]
    url = ruta(clase_con_examen, "versiones-impresas")
    ids = [p["id"] for p in db.get(Cuestionario, clase_con_examen["examen_id"]).preguntas_json]
    for seleccion in ([], [ids[0], ids[0]], [ids[0], "pr_noexiste"]):
        assert cliente.put(url, headers=docente, json={"cantidad": 1, "seleccion": seleccion}).status_code == 400
