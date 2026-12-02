"""4.9 Banco de preguntas: listar las preguntas del docente y combinarlas en un examen nuevo."""
from database import Cuestionario
from identificadores import normalizar_preguntas


def pregunta(texto, correcta="a", **extra):
    return {"pregunta": texto, "opciones": ["a", "b"], "respuesta_correcta": correcta,
            "justificacion_pedagogica": "j", "puntuacion": 1, **extra}


def banco(cliente, encabezados):
    respuesta = cliente.get("/api/banco", headers=encabezados)
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()


def crear(db, docente_id, nombre, preguntas, **campos):
    c = Cuestionario(nombre_examen=nombre, nombre_documento=campos.pop("documento", "doc.pdf"), usuario_id=docente_id,
                     publicado=campos.pop("publicado", False), compartido_comunidad=False,
                     preguntas_json=normalizar_preguntas(preguntas), **campos)
    db.add(c)
    db.commit()
    return c


def test_lista_las_preguntas_del_docente_y_agrupa_las_repetidas(cliente, registrar, db):
    docente, usuario = registrar("docente", "docente")
    otro, usuario_otro = registrar("otro", "docente")
    crear(db, usuario["id"], "Parcial 1", [pregunta("¿Qué es una clase?"), pregunta("¿Qué es un objeto?")])
    crear(db, usuario["id"], "Parcial 1 (Copia)", [pregunta("¿Que es una  CLASE?", valoracion={"util": True})])
    crear(db, usuario_otro["id"], "Ajeno", [pregunta("Pregunta ajena")])

    datos = banco(cliente, docente)
    textos = sorted(p["pregunta"] for p in datos["preguntas"])
    assert len(textos) == 2 and "Pregunta ajena" not in textos
    clase = next(p for p in datos["preguntas"] if "clase" in p["pregunta"].lower())
    # Se representa con la copia útil y menciona el otro examen
    assert clase["examen"]["nombre"] == "Parcial 1 (Copia)" and clase["valoracion"]["util"] is True
    assert [e["nombre"] for e in clase["tambien_en"]] == ["Parcial 1"]
    assert len(datos["examenes"]) == 2
    assert cliente.get("/api/banco", headers=registrar("ana")[0]).status_code == 403


def test_aciertos_y_reportes_salen_de_los_intentos(cliente, clase_con_examen, registrar):
    datos = clase_con_examen
    luis, _ = registrar("luis")
    cliente.post("/api/clases/unirse", headers=luis, json={"codigo": datos["clase"]["codigo"]})
    url = f"/api/cuestionarios/{datos['examen_id']}/intentos"
    intento = cliente.post(url, headers=datos["estudiante"], json={"respuestas": {"0": "a", "1": "a"}}).json()["intento"]
    cliente.post(url, headers=luis, json={"respuestas": {"0": "b"}})  # p2 sin responder
    cliente.post(f"/api/intentos/{intento['id']}/reportes", headers=datos["estudiante"],
                 json={"pregunta": 1, "motivo": "ambigua"})

    preguntas = {p["pregunta"]: p for p in banco(cliente, datos["docente"])["preguntas"]}
    assert preguntas["p1"]["respuestas"] == 2 and preguntas["p1"]["aciertos"] == 0.5
    assert preguntas["p2"]["respuestas"] == 1 and preguntas["p2"]["aciertos"] == 0
    assert preguntas["p2"]["reportes"] == 1 and preguntas["p1"]["reportes"] == 0


def test_crear_examen_con_preguntas_de_varios_examenes(cliente, registrar, db):
    docente, usuario = registrar("docente", "docente")
    a = crear(db, usuario["id"], "Unidad 1", [pregunta("Uno", valoracion={"util": True}), pregunta("Dos")],
              materia="Física", complejidad="basico", documento="u1.pdf")
    b = crear(db, usuario["id"], "Unidad 2", [pregunta("Tres", tipo="verdadero_falso")],
              materia="Física", complejidad="avanzado", documento="u2.pdf", publicado=True)
    referencias = [
        {"cuestionario_id": b.id, "pregunta_id": b.preguntas_json[0]["id"]},
        {"cuestionario_id": a.id, "pregunta_id": a.preguntas_json[0]["id"]},
        {"cuestionario_id": a.id, "pregunta_id": a.preguntas_json[0]["id"]},  # repetida: se omite
    ]
    respuesta = cliente.post("/api/banco/examen", headers=docente, json={"nombre_examen": "  Final  ", "preguntas": referencias})
    assert respuesta.status_code == 200, respuesta.text
    assert respuesta.json()["num_preguntas"] == 2

    nuevo = db.get(Cuestionario, respuesta.json()["id"])
    assert nuevo.nombre_examen == "Final" and not nuevo.publicado and nuevo.usuario_id == usuario["id"]
    assert nuevo.materia == "Física" and nuevo.complejidad is None  # complejidades distintas
    assert nuevo.nombre_documento == "Varios documentos (2)"
    tres, uno = nuevo.preguntas_json
    assert tres["pregunta"] == "Tres" and tres["tipo"] == "verdadero_falso" and uno["pregunta"] == "Uno"
    assert uno["origen"] == "banco" and "valoracion" not in uno
    assert uno["banco_de"] == {"cuestionario_id": a.id, "pregunta_id": a.preguntas_json[0]["id"]}
    assert uno["id"] != a.preguntas_json[0]["id"] and uno["id_correcta"]

    # Las copias no cuentan dos veces en la calidad del generador
    estadisticas = cliente.get("/api/estadisticas/generador", headers=docente).json()
    assert estadisticas["total"]["generadas"] == 3 and estadisticas["total"]["utiles"] == 1


def test_no_se_usan_preguntas_ajenas_ni_inexistentes(cliente, registrar, db):
    docente, usuario = registrar("docente", "docente")
    _, otro = registrar("otro", "docente")
    ajeno = crear(db, otro["id"], "Ajeno", [pregunta("x")])
    propio = crear(db, usuario["id"], "Propio", [pregunta("y")])
    for referencia in ({"cuestionario_id": ajeno.id, "pregunta_id": ajeno.preguntas_json[0]["id"]},
                       {"cuestionario_id": propio.id, "pregunta_id": "pr_noexiste"}):
        respuesta = cliente.post("/api/banco/examen", headers=docente, json={"nombre_examen": "X", "preguntas": [referencia]})
        assert respuesta.status_code == 404
    assert cliente.post("/api/banco/examen", headers=docente, json={"nombre_examen": "X", "preguntas": []}).status_code == 422
    assert db.query(Cuestionario).count() == 2
