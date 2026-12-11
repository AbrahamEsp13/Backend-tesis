"""6.12 Rachas de práctica e insignias discretas."""
import datetime

import logros
from database import DiaRepaso, Practica, TarjetaRepaso, ahora_utc
from tests.conftest import PASSWORD
from tests.test_temas_debiles import entregar, preparar

D = datetime.date


# ---------- Rachas ----------

def test_racha_actual_y_mejor():
    hoy = D(2026, 3, 20)
    dias = {D(2026, 3, 1), D(2026, 3, 2), D(2026, 3, 3), D(2026, 3, 4),   # 4 seguidos
            D(2026, 3, 18), D(2026, 3, 19), D(2026, 3, 20)}                 # 3 hasta hoy
    racha = logros.rachas(dias, hoy)
    assert (racha["actual"], racha["mejor"], racha["practico_hoy"]) == (3, 4, True)
    assert racha["hitos"][3] == D(2026, 3, 3) and racha["hitos"][4] == D(2026, 3, 4)


def test_la_racha_sigue_viva_hasta_la_medianoche():
    dias = {D(2026, 3, 18), D(2026, 3, 19)}
    assert logros.rachas(dias, D(2026, 3, 20))["actual"] == 2           # hoy todavía puede practicar
    assert logros.rachas(dias, D(2026, 3, 20))["practico_hoy"] is False
    assert logros.rachas(dias, D(2026, 3, 21))["actual"] == 0           # se saltó un día
    assert logros.rachas(set(), D(2026, 3, 21)) == {"actual": 0, "mejor": 0, "practico_hoy": False, "hitos": {}}


# ---------- Endpoint ----------

def ver(cliente, encabezados):
    respuesta = cliente.get("/api/logros", headers=encabezados)
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()


def test_sin_actividad(cliente, registrar):
    ana, _ = registrar("ana")
    datos = ver(cliente, ana)
    assert datos["racha"] == {"actual": 0, "mejor": 0, "practico_hoy": False}
    assert datos["insignias"] == []
    assert {s["tipo"]: s["faltan"] for s in datos["siguientes"]} == {"racha": 3, "dominadas": 1, "practicas": 1}


def test_solo_estudiantes(cliente, registrar):
    docente, _ = registrar("docente", "docente")
    assert cliente.get("/api/logros", headers=docente).status_code == 403


def test_repasar_cuenta_para_la_racha(cliente, clase_con_examen, db):
    from tests.test_repaso import entregar as entregar_examen, vencer_todas
    d = clase_con_examen
    entregar_examen(cliente, d, {"0": "a", "1": "a"})  # falla la 2
    cliente.get("/api/repaso/resumen", headers=d["estudiante"])
    vencer_todas(db)
    tarjeta = cliente.get("/api/repaso", headers=d["estudiante"]).json()["tarjetas"][0]
    respuesta = cliente.post(f"/api/repaso/{tarjeta['id']}", headers=d["estudiante"], json={"resultado": "bien"}).json()
    assert respuesta["racha"] == {"actual": 1, "mejor": 1, "practico_hoy": True}
    assert db.query(DiaRepaso).count() == 1

    # Dos días antes también repasó: la racha es de 3 y gana la primera insignia de constancia
    estudiante_id = d["usuario_estudiante"]["id"]
    dia = db.query(DiaRepaso).one().dia
    db.add_all([DiaRepaso(estudiante_id=estudiante_id, dia=dia - datetime.timedelta(days=n)) for n in (1, 2)])
    db.commit()
    datos = ver(cliente, d["estudiante"])
    assert datos["racha"]["actual"] == 3
    racha = next(i for i in datos["insignias"] if i["id"] == "racha-3")
    assert racha["titulo"] == "3 días seguidos practicando" and racha["fecha"] == dia.isoformat()
    assert next(s for s in datos["siguientes"] if s["tipo"] == "racha")["faltan"] == 4  # para 7


def test_insignias_de_dominadas_y_practicas(cliente, clase_con_examen, db):
    d = clase_con_examen
    estudiante_id = d["usuario_estudiante"]["id"]
    ahora = ahora_utc()
    for i in range(10):
        db.add(TarjetaRepaso(estudiante_id=estudiante_id, cuestionario_id=999, pregunta_id=f"q{i}", intento_id=1,
                             fecha_fallo=ahora, etapa=3, proxima=ahora, fecha_dominada=ahora - datetime.timedelta(days=10 - i)))
    db.add(Practica(estudiante_id=estudiante_id, intento_id=1, cuestionario_id=999, preguntas_json=[], preguntas_origen=[],
                    fecha_terminada=ahora))
    db.commit()
    datos = ver(cliente, d["estudiante"])
    ids = {i["id"] for i in datos["insignias"]}
    assert {"dominadas-1", "dominadas-10", "practicas-1"} <= ids
    assert "dominadas-25" not in ids
    decima = next(i for i in datos["insignias"] if i["id"] == "dominadas-10")
    assert decima["titulo"] == "10 preguntas dominadas"
    assert next(s for s in datos["siguientes"] if s["tipo"] == "dominadas")["faltan"] == 15
    # El día de la práctica cuenta para la racha
    assert datos["racha"]["actual"] == 1


def test_tema_superado(cliente, registrar, crear_cuestionario, db):
    """Falló preguntas de la página 2 y de las 4-5; en un intento posterior acierta las de la página 2."""
    _, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    entregar(cliente, estudiante, examen_id, {"0": "b", "1": "b", "2": "b", "3": "a", "4": "a", "5": "a"}, db=db, horas_atras=48)
    cliente.get("/api/repaso/resumen", headers=estudiante)  # crea las tarjetas de lo que falló
    assert [i for i in ver(cliente, estudiante)["insignias"] if i["tipo"] == "tema"] == []

    entregar(cliente, estudiante, examen_id, {"0": "a", "1": "a", "2": "b", "3": "a", "4": "a", "5": "a"})
    temas = [i for i in ver(cliente, estudiante)["insignias"] if i["tipo"] == "tema"]
    assert [t["titulo"] for t in temas] == ["Superaste la página 2"]
    assert temas[0]["examen_id"] == examen_id and "«Examen»" in temas[0]["detalle"]

    # Dominar en el repaso la de las páginas 4-5 también cuenta, aunque en el examen siga mal
    db.expire_all()
    tarjeta = db.query(TarjetaRepaso).order_by(TarjetaRepaso.id).all()[2]  # p3 (págs. 4-5); p1 y p2 se crearon antes
    tarjeta.fecha_dominada = ahora_utc()
    db.commit()
    titulos = sorted(i["titulo"] for i in ver(cliente, estudiante)["insignias"] if i["tipo"] == "tema")
    assert titulos == ["Superaste la página 2", "Superaste las páginas 4-5"]


def test_lo_que_siempre_tuvo_bien_no_es_insignia(cliente, registrar, crear_cuestionario):
    _, estudiante, examen_id = preparar(cliente, registrar, crear_cuestionario)
    entregar(cliente, estudiante, examen_id, {"0": "a", "1": "a", "2": "a", "3": "a", "4": "a", "5": "a"})
    assert ver(cliente, estudiante)["insignias"] == []


def test_se_borran_con_la_cuenta(cliente, registrar, db):
    ana, usuario = registrar("ana")
    db.add(DiaRepaso(estudiante_id=usuario["id"], dia=D(2026, 3, 1)))
    db.commit()
    respuesta = cliente.request("DELETE", f"/api/usuarios/{usuario['id']}", headers=ana, json={"password": PASSWORD})
    assert respuesta.status_code == 200
    assert db.query(DiaRepaso).count() == 0
