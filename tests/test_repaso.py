"""6.2 Tarjetas de repaso con repetición espaciada: creación, ciclo 1-3-7, reinicio, visibilidad y permisos."""
import datetime

import repaso
from database import Cuestionario, Intento, TarjetaRepaso


# ---------- Lógica ----------

def test_a_los_dias_usa_la_medianoche_local(monkeypatch):
    monkeypatch.setenv("ZONA_HORARIA", "America/Mexico_City")  # UTC-6 (sin horario de verano)
    # 10 de marzo, 23:30 en México = 11 de marzo, 05:30 UTC
    desde = datetime.datetime(2026, 3, 11, 5, 30)
    assert repaso.dia_local(desde) == datetime.date(2026, 3, 10)
    assert repaso.a_los_dias(desde, 1) == datetime.datetime(2026, 3, 11, 6, 0)  # medianoche local del 11
    assert repaso.a_los_dias(desde, 7) == datetime.datetime(2026, 3, 17, 6, 0)


def test_ciclo_de_la_tarjeta():
    ahora = datetime.datetime(2026, 3, 11, 18, 0)
    tarjeta = TarjetaRepaso(etapa=0, proxima=ahora)
    repaso.aplicar_resultado(tarjeta, True, ahora)
    assert tarjeta.etapa == 1 and tarjeta.proxima == repaso.a_los_dias(ahora, 3)
    repaso.aplicar_resultado(tarjeta, True, ahora)
    assert tarjeta.etapa == 2 and tarjeta.proxima == repaso.a_los_dias(ahora, 7)
    repaso.aplicar_resultado(tarjeta, False, ahora)
    assert tarjeta.etapa == 0 and tarjeta.proxima == repaso.a_los_dias(ahora, 1) and tarjeta.fecha_dominada is None
    for _ in range(3):
        repaso.aplicar_resultado(tarjeta, True, ahora)
    assert tarjeta.fecha_dominada == ahora


# ---------- Endpoints ----------

def entregar(cliente, datos, respuestas, dias_atras=0, db=None):
    respuesta = cliente.post(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=datos["estudiante"],
                             json={"respuestas": respuestas})
    assert respuesta.status_code == 200, respuesta.text
    intento_id = respuesta.json()["intento"]["id"]
    if dias_atras:
        intento = db.get(Intento, intento_id)
        intento.fecha = intento.fecha - datetime.timedelta(days=dias_atras)
        db.commit()
    return intento_id


def vencer_todas(db):
    """Como si ya hubieran pasado los días: todas las tarjetas tocan hoy."""
    db.expire_all()
    for tarjeta in db.query(TarjetaRepaso):
        tarjeta.proxima = datetime.datetime(2000, 1, 1)
    db.commit()


def test_las_falladas_vuelven_al_dia_siguiente(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})  # falla la 2
    # Hoy no toca: vuelve mañana
    resumen = cliente.get("/api/repaso/resumen", headers=estudiante).json()
    assert (resumen["pendientes"], resumen["proximas"], resumen["dominadas"]) == (0, 1, 0)
    assert resumen["siguiente"] is not None
    assert resumen["siguiente_dia"] == repaso.dia_local(datetime.datetime.fromisoformat(resumen["siguiente"])).isoformat()
    assert cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"] == []
    assert db.query(TarjetaRepaso).count() == 1  # consultar de nuevo no duplica

    vencer_todas(db)
    datos = cliente.get("/api/repaso", headers=estudiante).json()
    assert datos["pendientes"] == 1 and datos["intervalos"] == [1, 3, 7]
    tarjeta = datos["tarjetas"][0]
    assert tarjeta["examen"] == "Examen" and tarjeta["etapa"] == 0
    # La pregunta con su clave y retroalimentación (sin datos internos)
    assert tarjeta["pregunta"] == {"pregunta": "p2", "opciones": ["a", "b"], "respuesta_correcta": "b", "justificacion_pedagogica": "j2"}


def test_repasar_avanza_y_no_se_repite_el_mismo_dia(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    entregar(cliente, clase_con_examen, {"0": "b", "1": "a"})  # falla las dos
    cliente.get("/api/repaso/resumen", headers=estudiante)  # las tarjetas se crean al consultar
    vencer_todas(db)
    tarjetas = cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"]
    assert len(tarjetas) == 2

    bien = cliente.post(f"/api/repaso/{tarjetas[0]['id']}", headers=estudiante, json={"resultado": "bien"}).json()["tarjeta"]
    assert bien["etapa"] == 1 and bien["dias"] == 3 and not bien["dominada"]
    mal = cliente.post(f"/api/repaso/{tarjetas[1]['id']}", headers=estudiante, json={"resultado": "mal"}).json()["tarjeta"]
    assert mal["etapa"] == 0 and mal["dias"] == 1
    # Ya repasada: no se puede repasar otra vez hasta que vuelva a tocar
    assert cliente.post(f"/api/repaso/{tarjetas[0]['id']}", headers=estudiante, json={"resultado": "bien"}).status_code == 409
    assert cliente.get("/api/repaso/resumen", headers=estudiante).json()["pendientes"] == 0

    # Los repasos de los 3 y 7 días: dominada
    for etapa in (2, 3):
        vencer_todas(db)
        respuesta = cliente.post(f"/api/repaso/{tarjetas[0]['id']}", headers=estudiante, json={"resultado": "bien"}).json()["tarjeta"]
        assert respuesta["etapa"] == etapa
    assert respuesta["dominada"] and respuesta["dias"] is None
    vencer_todas(db)
    resumen = cliente.get("/api/repaso/resumen", headers=estudiante).json()
    assert resumen["dominadas"] == 1 and resumen["pendientes"] == 1  # la otra sigue en su ciclo


def test_fallarla_otra_vez_reinicia_la_tarjeta(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    entregar(cliente, clase_con_examen, {"0": "a", "1": "a"}, dias_atras=10, db=db)
    vencer_todas(db)
    tarjeta = cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"][0]
    for _ in range(3):
        vencer_todas(db)
        cliente.post(f"/api/repaso/{tarjeta['id']}", headers=estudiante, json={"resultado": "bien"})
    assert cliente.get("/api/repaso/resumen", headers=estudiante).json()["dominadas"] == 1

    entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})  # la vuelve a fallar hoy
    resumen = cliente.get("/api/repaso/resumen", headers=estudiante).json()
    assert resumen["dominadas"] == 0 and resumen["proximas"] == 1
    assert db.query(TarjetaRepaso).count() == 1


def test_solo_examenes_con_respuestas_visibles(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.mostrar_respuestas = "nunca"
    db.commit()
    entregar(cliente, clase_con_examen, {}, dias_atras=2, db=db)
    assert cliente.get("/api/repaso/resumen", headers=estudiante).json()["proximas"] == 0
    assert db.query(TarjetaRepaso).count() == 0

    # Cuando las muestra, aparecen (también las de intentos anteriores)
    cuestionario.mostrar_respuestas = "al_entregar"
    db.commit()
    assert cliente.get("/api/repaso/resumen", headers=estudiante).json()["pendientes"] == 2
    # Y si las vuelve a ocultar, dejan de salir
    cuestionario.mostrar_respuestas = "nunca"
    db.commit()
    assert cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"] == []


def test_pregunta_borrada_y_examen_borrado(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    entregar(cliente, clase_con_examen, {}, dias_atras=2, db=db)
    assert len(cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"]) == 2
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.preguntas_json = cuestionario.preguntas_json[:1]
    db.commit()
    tarjetas = cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"]
    assert [t["pregunta"]["pregunta"] for t in tarjetas] == ["p1"]
    db.expire_all()
    assert db.query(TarjetaRepaso).count() == 1

    assert cliente.delete(f"/api/cuestionarios/{clase_con_examen['examen_id']}", headers=clase_con_examen["docente"]).status_code == 200
    db.expire_all()
    assert db.query(TarjetaRepaso).count() == 0


def test_permisos(cliente, registrar, clase_con_examen, db):
    entregar(cliente, clase_con_examen, {}, dias_atras=2, db=db)
    tarjeta = cliente.get("/api/repaso", headers=clase_con_examen["estudiante"]).json()["tarjetas"][0]
    otro, _ = registrar("beto", "estudiante")
    assert cliente.post(f"/api/repaso/{tarjeta['id']}", headers=otro, json={"resultado": "bien"}).status_code == 404
    assert cliente.get("/api/repaso", headers=clase_con_examen["docente"]).status_code == 403
    assert cliente.post(f"/api/repaso/{tarjeta['id']}", headers=clase_con_examen["estudiante"], json={"resultado": "quizas"}).status_code == 422
