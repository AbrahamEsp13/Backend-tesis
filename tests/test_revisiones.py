"""6.8 Pedir revisión de una calificación: pedirla, aceptarla (opción y respuesta corta), rechazarla, avisos y permisos."""
import datetime

from database import Cuestionario, Intento, Notificacion, SolicitudRevision, TarjetaRepaso

ARGUMENTO = "Mi respuesta también es válida según la página 3 del material."


def entregar(cliente, datos, respuestas, estudiante=None):
    respuesta = cliente.post(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=estudiante or datos["estudiante"],
                             json={"respuestas": respuestas})
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()["intento"]["id"]


def pedir(cliente, estudiante, intento_id, indice, argumento=ARGUMENTO):
    return cliente.post(f"/api/intentos/{intento_id}/revisiones/{indice}", headers=estudiante, json={"argumento": argumento})


def solicitudes_docente(cliente, datos):
    return cliente.get(f"/api/cuestionarios/{datos['examen_id']}/revisiones", headers=datos["docente"]).json()


def test_aceptar_una_de_opcion_recalcula_la_calificacion(cliente, clase_con_examen, db):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})  # p1 bien (1 pt), p2 mal (3 pts) -> 2.5
    respuesta = pedir(cliente, estudiante, intento_id, 1)
    assert respuesta.status_code == 200, respuesta.text
    solicitud = respuesta.json()["solicitud"]
    assert solicitud["estado"] == "pendiente" and solicitud["puntaje_anterior"] == 0 and solicitud["calificacion_anterior"] == 2.5

    # El docente la ve con la pregunta, lo que respondió y la clave; y le llegó el aviso
    aviso = cliente.get("/api/notificaciones", headers=docente).json()["data"][0]
    assert aviso["tipo"] == "revision_pedida" and aviso["estudiante"] == "ana"
    datos = solicitudes_docente(cliente, clase_con_examen)
    assert datos["pendientes"] == 1
    vista = datos["solicitudes"][0]
    assert (vista["estudiante"], vista["indice"], vista["respuesta_estudiante"], vista["pregunta"]["respuesta_correcta"]) == ("ana", 1, "a", "b")
    assert vista["argumento"] == ARGUMENTO and vista["pregunta"]["puntos"] == 3
    # Abrirlas marca leído el aviso (el de la entrega sigue aparte)
    avisos = cliente.get("/api/notificaciones", headers=docente).json()["data"]
    assert [(a["tipo"], a["leida"]) for a in avisos] == [("revision_pedida", True), ("entregas", False)]

    respuesta = cliente.put(f"/api/revisiones/{vista['id']}", headers=docente, json={"decision": "aceptar", "puntaje": 1, "respuesta": "Tienes razón."})
    assert respuesta.status_code == 200, respuesta.text
    assert respuesta.json()["calificacion"] == 10.0
    assert respuesta.json()["solicitud"]["estado"] == "aceptada" and respuesta.json()["solicitud"]["calificacion_nueva"] == 10.0

    # El intento la refleja (y el ajuste viaja al navegador)
    revision = cliente.get(f"/api/intentos/{intento_id}", headers=estudiante).json()
    assert revision["intento"]["calificacion"] == 10.0 and revision["intento"]["ajustes"] == {"1": {"puntaje": 1.0}}
    # Aviso al estudiante; se marca leído al ver sus solicitudes
    aviso = cliente.get("/api/notificaciones", headers=estudiante).json()["data"][0]
    assert aviso["tipo"] == "revision_resuelta" and aviso["revision"] == {"estado": "aceptada", "intento_id": intento_id}
    propias = cliente.get(f"/api/intentos/{intento_id}/revisiones", headers=estudiante).json()
    assert propias["solicitudes"]["1"]["respuesta_docente"] == "Tienes razón."
    assert cliente.get("/api/notificaciones", headers=estudiante).json()["no_leidas"] == 0

    # Ya resuelta: no se puede volver a responder, cambiar ni retirar
    assert cliente.put(f"/api/revisiones/{vista['id']}", headers=docente, json={"decision": "rechazar", "respuesta": "x"}).status_code == 409
    assert pedir(cliente, estudiante, intento_id, 1).status_code == 409
    assert cliente.delete(f"/api/intentos/{intento_id}/revisiones/1", headers=estudiante).status_code == 409


def test_el_ajuste_cuenta_en_el_repaso_y_sobrevive_a_otra_correccion(cliente, clase_con_examen, db):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "b", "1": "a"})  # falla las dos
    solicitud_id = pedir(cliente, estudiante, intento_id, 1).json()["solicitud"]["id"]
    cliente.put(f"/api/revisiones/{solicitud_id}", headers=docente, json={"decision": "aceptar", "puntaje": 1})
    cliente.get("/api/repaso/resumen", headers=estudiante)
    db.expire_all()
    assert db.query(TarjetaRepaso).count() == 1  # solo la pregunta 1; la 2 ya no es un error

    assert db.get(Intento, intento_id).calificacion == 7.5  # 3 de 4 puntos

    # Si el docente corrige después otra cosa del intento (una respuesta corta), el ajuste se conserva
    from calificacion import calificar
    assert calificar([{"opciones": ["a"], "respuesta_correcta": "a", "puntuacion": 1}], {"0": "b"}, ajustes={"0": {"puntaje": 0.5}})["calificacion"] == 5.0


def test_aceptar_una_respuesta_corta_con_medio_punto(cliente, registrar, crear_cuestionario, db):
    docente, usuario_docente = registrar("docente", "docente")
    estudiante, usuario_estudiante = registrar("ana", "estudiante")
    examen_id = crear_cuestionario(usuario_docente["id"], preguntas=[
        {"pregunta": "Define clase", "tipo": "respuesta_corta", "respuesta_correcta": "Una plantilla de objetos",
         "justificacion_pedagogica": "j", "puntuacion": 2},
    ])
    clase = cliente.post("/api/clases", headers=docente, json={"nombre": "3A"}).json()["clase"]
    cliente.post(f"/api/clases/{clase['id']}/cuestionarios/{examen_id}", headers=docente)
    cliente.post("/api/clases/unirse", headers=estudiante, json={"codigo": clase["codigo"]})
    intento = Intento(cuestionario_id=examen_id, estudiante_id=usuario_estudiante["id"], respuestas={"0": "un molde"}, puntos_obtenidos=0,
                      puntos_totales=2, calificacion=0, fecha=datetime.datetime(2026, 1, 1),
                      respuestas_cortas={"0": {"texto": "un molde", "puntaje": 0, "comentario": "Incompleta", "estado": "ia"}})
    db.add(intento)
    db.commit()
    assert pedir(cliente, estudiante, intento.id, 0).status_code == 200
    vista = cliente.get(f"/api/cuestionarios/{examen_id}/revisiones", headers=docente).json()["solicitudes"][0]
    assert vista["respuesta_estudiante"] == "un molde" and vista["comentario_ia"] == "Incompleta"
    respuesta = cliente.put(f"/api/revisiones/{vista['id']}", headers=docente, json={"decision": "aceptar", "puntaje": 0.5, "respuesta": "Le falta precisión."})
    assert respuesta.json()["calificacion"] == 5.0
    db.expire_all()
    corta = db.get(Intento, intento.id).respuestas_cortas["0"]
    assert corta["puntaje"] == 0.5 and corta["estado"] == "docente" and corta["comentario"] == "Le falta precisión."


def test_rechazar_exige_explicacion(cliente, clase_con_examen):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    solicitud_id = pedir(cliente, estudiante, intento_id, 1).json()["solicitud"]["id"]
    assert cliente.put(f"/api/revisiones/{solicitud_id}", headers=docente, json={"decision": "rechazar"}).status_code == 400
    respuesta = cliente.put(f"/api/revisiones/{solicitud_id}", headers=docente, json={"decision": "rechazar", "respuesta": "La clave es b: ver pág. 3."})
    assert respuesta.status_code == 200 and respuesta.json()["calificacion"] == 2.5
    assert respuesta.json()["solicitud"]["estado"] == "rechazada"
    aviso = cliente.get("/api/notificaciones", headers=estudiante).json()["data"][0]
    assert aviso["revision"]["estado"] == "rechazada"


def test_reglas_al_pedir(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    assert pedir(cliente, estudiante, intento_id, 0).status_code == 400            # ya tiene el puntaje completo
    assert pedir(cliente, estudiante, intento_id, 1, "corto").status_code == 400   # argumento muy corto
    assert pedir(cliente, estudiante, intento_id, 9).status_code == 404
    # Mientras está pendiente puede cambiar el argumento o retirarla
    assert pedir(cliente, estudiante, intento_id, 1).status_code == 200
    assert pedir(cliente, estudiante, intento_id, 1, "Otro argumento con suficiente detalle.").json()["solicitud"]["argumento"].startswith("Otro")
    assert db.query(SolicitudRevision).count() == 1
    assert cliente.delete(f"/api/intentos/{intento_id}/revisiones/1", headers=estudiante).status_code == 200
    db.expire_all()
    assert db.query(SolicitudRevision).count() == 0
    # Sin respuestas visibles no se puede pedir
    db.get(Cuestionario, clase_con_examen["examen_id"]).mostrar_respuestas = "nunca"
    db.commit()
    assert pedir(cliente, estudiante, intento_id, 1).status_code == 403


def test_permisos(cliente, clase_con_examen, registrar):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    solicitud_id = pedir(cliente, estudiante, intento_id, 1).json()["solicitud"]["id"]
    otro_docente, _ = registrar("otro", "docente")
    otro, _ = registrar("beto", "estudiante")
    assert pedir(cliente, otro, intento_id, 1).status_code == 404
    assert cliente.get(f"/api/intentos/{intento_id}/revisiones", headers=otro).status_code == 404
    assert cliente.get(f"/api/cuestionarios/{clase_con_examen['examen_id']}/revisiones", headers=otro_docente).status_code == 404
    assert cliente.put(f"/api/revisiones/{solicitud_id}", headers=otro_docente, json={"decision": "aceptar"}).status_code == 404
    assert cliente.put(f"/api/revisiones/{solicitud_id}", headers=estudiante, json={"decision": "aceptar"}).status_code == 403
    # El docente del examen sí ve las del intento (en su revisión)
    assert cliente.get(f"/api/intentos/{intento_id}/revisiones", headers=docente).json()["solicitudes"]["1"]["id"] == solicitud_id


def test_inicio_del_docente_y_borrado(cliente, clase_con_examen, db):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "b", "1": "a"})
    pedir(cliente, estudiante, intento_id, 0)
    pedir(cliente, estudiante, intento_id, 1)
    revisiones = cliente.get("/api/docente/resumen", headers=docente).json()["revisiones"]
    assert revisiones == [{"cuestionario_id": clase_con_examen["examen_id"], "nombre_examen": "Examen", "pendientes": 2}]
    assert cliente.delete(f"/api/cuestionarios/{clase_con_examen['examen_id']}", headers=docente).status_code == 200
    db.expire_all()
    assert db.query(SolicitudRevision).count() == 0 and db.query(Notificacion).count() == 0
