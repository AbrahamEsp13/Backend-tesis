"""6.4 Mapa de temas débiles: último intento por pregunta, agrupación por página o por tema de la guía, permisos."""
import datetime

import guia
import temas_debiles
from database import Cuestionario, Intento


def pregunta(texto, clave, pagina=None, fragmento=None, pagina_fin=None):
    p = {"pregunta": texto, "opciones": ["a", "b"], "respuesta_correcta": clave, "justificacion_pedagogica": "j", "puntuacion": 1}
    if pagina is not None:
        p["fuente"] = {"texto": f"cita de {texto}", "fragmento": fragmento or f"fragmento {pagina}",
                       "pagina": pagina, "pagina_fin": pagina_fin or pagina}
    return p


PREGUNTAS = [
    pregunta("p1", "a", pagina=2, fragmento="La herencia reutiliza código."),
    pregunta("p2", "a", pagina=2, fragmento="La herencia reutiliza código."),
    pregunta("p3", "a", pagina=4, fragmento="Las clases definen atributos.", pagina_fin=5),
    pregunta("p4", "a", pagina=4, fragmento="Las clases definen atributos.", pagina_fin=5),
    pregunta("p5", "a", pagina=9, fragmento="El polimorfismo."),
    pregunta("manual", "a"),
]


def preparar(cliente, registrar, crear_cuestionario, preguntas=PREGUNTAS):
    docente, usuario_docente = registrar("docente", "docente")
    estudiante, _ = registrar("ana", "estudiante")
    examen_id = crear_cuestionario(usuario_docente["id"], preguntas=preguntas)
    clase = cliente.post("/api/clases", headers=docente, json={"nombre": "3A"}).json()["clase"]
    cliente.post(f"/api/clases/{clase['id']}/cuestionarios/{examen_id}", headers=docente)
    cliente.post("/api/clases/unirse", headers=estudiante, json={"codigo": clase["codigo"]})
    return docente, estudiante, examen_id


def entregar(cliente, estudiante, examen_id, respuestas, db=None, horas_atras=0):
    respuesta = cliente.post(f"/api/cuestionarios/{examen_id}/intentos", headers=estudiante, json={"respuestas": respuestas})
    assert respuesta.status_code == 200, respuesta.text
    intento_id = respuesta.json()["intento"]["id"]
    if horas_atras:
        intento = db.get(Intento, intento_id)
        intento.fecha -= datetime.timedelta(hours=horas_atras)
        db.commit()
    return intento_id


def ver(cliente, estudiante, examen_id):
    return cliente.get(f"/api/cuestionarios/{examen_id}/temas-debiles", headers=estudiante)


# ---------- Endpoints ----------

def test_agrupa_por_pagina_del_mas_debil_al_mas_fuerte(cliente, registrar, crear_cuestionario):
    _, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    # Falla p1 y p2 (pág. 2), p3 (págs. 4-5) y la manual; acierta p4 y p5
    intento_id = entregar(cliente, estudiante, examen_id, {"0": "b", "1": "b", "2": "b", "3": "a", "4": "a", "5": "b"})
    respuesta = ver(cliente, estudiante, examen_id)
    assert respuesta.status_code == 200, respuesta.text
    datos = respuesta.json()
    assert datos["agrupado_por"] == "pagina" and datos["ultimo_intento_id"] == intento_id
    assert (datos["preguntas"], datos["falladas"], datos["intentos"]) == (6, 4, 1)
    resumen = [(g["titulo"], g["nivel"], g["falladas"], g["total"], g["porcentaje"]) for g in datos["grupos"]]
    assert resumen == [
        ("Página 2", "repasar", 2, 2, 0),
        ("Preguntas sin página del material", "repasar", 1, 1, 0),
        ("Páginas 4-5", "repasar", 1, 2, 50),
        ("Página 9", "bien", 0, 1, 100),
    ]
    pagina_2 = datos["grupos"][0]
    assert pagina_2["paginas"] == [2, 2]
    assert pagina_2["errores"][0] == {"pregunta": "p1", "cita": "cita de p1", "pagina": 2, "pagina_fin": 2}
    assert datos["grupos"][1]["errores"] == [{"pregunta": "manual", "cita": None, "pagina": None, "pagina_fin": None}]


def test_cuenta_el_ultimo_intento_de_cada_pregunta(cliente, registrar, crear_cuestionario, db):
    _, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    entregar(cliente, estudiante, examen_id, {"0": "b", "1": "b", "2": "b", "3": "b", "4": "b", "5": "b"}, db, horas_atras=2)
    entregar(cliente, estudiante, examen_id, {"0": "a", "1": "a", "2": "a", "3": "a", "4": "a", "5": "a"})
    datos = ver(cliente, estudiante, examen_id).json()
    assert datos["falladas"] == 0 and datos["intentos"] == 2
    assert {g["nivel"] for g in datos["grupos"]} == {"bien"}


def test_por_tema_si_la_guia_esta_activa_y_al_dia(cliente, registrar, crear_cuestionario, db):
    _, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    cuestionario = db.get(Cuestionario, examen_id)
    fragmentos = guia.fragmentos_del_examen(cuestionario.preguntas_json)
    datos_ia = {"introduccion": "", "temas": [
        {"titulo": "Herencia y clases", "resumen": "r", "ideas_clave": [], "fragmentos": [1, 2]},
        {"titulo": "Polimorfismo", "resumen": "r", "ideas_clave": [], "fragmentos": [3]},
    ]}
    cuestionario.guia_json = {**guia.validar_guia(datos_ia, fragmentos), "firma": guia.firma(fragmentos)}
    cuestionario.guia_estudio = False
    db.commit()
    entregar(cliente, estudiante, examen_id, {"0": "b", "1": "a", "2": "a", "3": "a", "4": "b", "5": "a"})

    # Guía no activa: por página
    assert ver(cliente, estudiante, examen_id).json()["agrupado_por"] == "pagina"

    cuestionario.guia_estudio = True
    db.commit()
    datos = ver(cliente, estudiante, examen_id).json()
    assert datos["agrupado_por"] == "tema" and datos["guia_activa"] is True
    resumen = [(g["tipo"], g["titulo"], g["falladas"], g["total"]) for g in datos["grupos"]]
    assert resumen == [
        ("tema", "Polimorfismo", 1, 1),
        ("tema", "Herencia y clases", 1, 4),
        ("sin_fuente", "Preguntas sin página del material", 0, 1),
    ]
    assert datos["grupos"][1]["paginas"] == [2, 5]

    # Si cambia el material (la guía ya no está al día), vuelve a agrupar por página
    cuestionario.preguntas_json = [*cuestionario.preguntas_json[:4], pregunta("p5", "a", pagina=9, fragmento="Otro texto.")
                                   | {"id": cuestionario.preguntas_json[4]["id"]}, cuestionario.preguntas_json[5]]
    db.commit()
    assert ver(cliente, estudiante, examen_id).json()["agrupado_por"] == "pagina"


def test_la_guia_no_expone_las_huellas(cliente, registrar, crear_cuestionario, db):
    docente, _, examen_id = preparar(cliente, registrar, crear_cuestionario)
    cuestionario = db.get(Cuestionario, examen_id)
    fragmentos = guia.fragmentos_del_examen(cuestionario.preguntas_json)
    cuestionario.guia_json = {**guia.validar_guia({"temas": [{"titulo": "T", "resumen": "r", "fragmentos": [1]}]}, fragmentos),
                              "firma": guia.firma(fragmentos)}
    db.commit()
    assert "huellas" in cuestionario.guia_json["temas"][0]
    tema = cliente.get(f"/api/cuestionarios/{examen_id}/guia", headers=docente).json()["guia"]["temas"][0]
    assert "huellas" not in tema and tema["titulo"] == "T"


def test_guia_sin_huellas_usa_las_paginas_del_tema():
    temas = [{"titulo": "Uno", "paginas": [1, 3]}, {"titulo": "Dos", "paginas": [4, 6]}]
    estado = {
        "a": {"pregunta": pregunta("x", "a", pagina=4, pagina_fin=5), "acertada": False},
        "b": {"pregunta": pregunta("y", "a", pagina=8), "acertada": True},
    }
    grupos = temas_debiles.agrupar(estado, temas)
    assert [(g["tipo"], g["titulo"]) for g in grupos] == [("tema", "Dos"), ("pagina", "Página 8")]


def test_respuestas_ocultas_y_permisos(cliente, registrar, crear_cuestionario, db):
    docente, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    assert ver(cliente, estudiante, examen_id).status_code == 404  # sin intentos
    entregar(cliente, estudiante, examen_id, {"0": "b"})
    assert ver(cliente, docente, examen_id).status_code == 403
    otra, _ = registrar("beto", "estudiante")
    assert ver(cliente, otra, examen_id).status_code == 404
    assert ver(cliente, estudiante, 9999).status_code == 404
    db.get(Cuestionario, examen_id).mostrar_respuestas = "nunca"
    db.commit()
    respuesta = ver(cliente, estudiante, examen_id)
    assert respuesta.status_code == 403 and "muestra las respuestas" in respuesta.json()["detail"]


def test_solo_cuentan_las_preguntas_presentadas(cliente, registrar, crear_cuestionario, db):
    _, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    intento_id = entregar(cliente, estudiante, examen_id, {"0": "b", "1": "a"})
    intento = db.get(Intento, intento_id)
    ids = [p["id"] for p in db.get(Cuestionario, examen_id).preguntas_json]
    intento.orden = {"parcial": True, "preguntas": [0, 1]}  # una selección impresa de solo dos preguntas
    db.commit()
    estado = temas_debiles.estado_de_preguntas(db.get(Cuestionario, examen_id).preguntas_json, [intento])
    assert set(estado) == {ids[0], ids[1]}
    assert estado[ids[0]]["acertada"] is False and estado[ids[1]]["acertada"] is True
