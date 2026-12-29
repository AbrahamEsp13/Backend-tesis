"""6.12 Rachas de práctica e insignias discretas del estudiante.

Sin puntos, sin niveles y sin compararse con nadie: solo lo que el estudiante logró, para él.

- Días de práctica: los días (locales, ZONA_HORARIA) en que repasó tarjetas (6.2, tabla `dias_repaso`) o
  terminó una práctica adaptativa (su `fecha_terminada`).
- Racha actual: días seguidos con práctica que terminan hoy o ayer (si hoy todavía no practica, la racha
  sigue viva hasta la medianoche: el aviso le dice que practique hoy para no perderla). Mejor racha: la más
  larga que ha tenido.
- Insignias (se calculan al consultarlas, nada se guarda):
  - Constancia: 3, 7, 14 y 30 días seguidos practicando (según su mejor racha).
  - Preguntas dominadas en el repaso: 1, 10, 25 y 50.
  - Prácticas terminadas: 1, 5 y 10.
  - Temas superados: en un examen cuyas respuestas ya se muestran, un grupo del mapa de temas (6.4, por
    tema de la guía o por páginas) donde falló alguna pregunta y hoy todas están bien: las acertó en su
    último intento o las dominó en el repaso.
- Cada insignia lleva la fecha en que se ganó cuando se sabe, y las de cantidad dicen cuánto falta para
  la siguiente.
- Privado del estudiante; los días se borran con la cuenta.
"""
import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

import configuracion
from auth import usuario_actual
from database import Cuestionario, DiaRepaso, Intento, Practica, TarjetaRepaso, Usuario, ahora_utc, get_db

router = APIRouter(prefix="/api/logros", tags=["logros"])

METAS_RACHA = (3, 7, 14, 30)
METAS_DOMINADAS = (1, 10, 25, 50)
METAS_PRACTICAS = (1, 5, 10)
MAX_TEMAS = 30  # insignias de temas que se devuelven (las más recientes)


# ---------- Días y rachas ----------

def registrar_dia(db: Session, estudiante_id: int, ahora: datetime.datetime | None = None):
    """Anota que hoy repasó (una vez por día). No hace commit."""
    from repaso import dia_local  # aquí: repaso importa este módulo
    dia = dia_local(ahora or ahora_utc())
    existe = db.query(DiaRepaso.id).filter(DiaRepaso.estudiante_id == estudiante_id, DiaRepaso.dia == dia).first()
    if not existe:
        db.add(DiaRepaso(estudiante_id=estudiante_id, dia=dia))


def dias_de_practica(estudiante_id: int, db: Session) -> set[datetime.date]:
    from repaso import dia_local
    dias = {fila.dia for fila in db.query(DiaRepaso.dia).filter(DiaRepaso.estudiante_id == estudiante_id)}
    dias |= {dia_local(fila.fecha_terminada) for fila in db.query(Practica.fecha_terminada).filter(
        Practica.estudiante_id == estudiante_id, Practica.fecha_terminada.isnot(None))}
    # Repasos anteriores a esta función: al menos el último de cada tarjeta
    dias |= {dia_local(fila.fecha_repaso) for fila in db.query(TarjetaRepaso.fecha_repaso).filter(
        TarjetaRepaso.estudiante_id == estudiante_id, TarjetaRepaso.fecha_repaso.isnot(None))}
    return dias


def rachas(dias: set[datetime.date], hoy: datetime.date) -> dict:
    """{actual, mejor, practico_hoy, hitos} a partir de los días con práctica. hitos: {largo: día en que lo alcanzó}."""
    un_dia = datetime.timedelta(days=1)
    actual = 0
    dia = hoy if hoy in dias else hoy - un_dia
    while dia in dias:
        actual += 1
        dia -= un_dia
    mejor, seguidos, anterior = 0, 0, None
    hitos: dict[int, datetime.date] = {}  # primera vez que llegó a cada largo de racha
    for dia in sorted(dias):
        seguidos = seguidos + 1 if anterior is not None and dia - anterior == un_dia else 1
        anterior = dia
        hitos.setdefault(seguidos, dia)
        mejor = max(mejor, seguidos)
    return {"actual": actual, "mejor": mejor, "practico_hoy": hoy in dias, "hitos": hitos}


# ---------- Temas superados ----------

def temas_superados(estudiante_id: int, db: Session, ahora: datetime.datetime) -> list[dict]:
    """[{examen_id, examen, tema, fecha}] de los grupos del mapa de temas que superó."""
    import temas_debiles
    from main import preguntas_con_ids  # aquí: main importa este módulo

    tarjetas = db.query(TarjetaRepaso).filter(TarjetaRepaso.estudiante_id == estudiante_id).all()
    por_examen: dict[int, dict[str, TarjetaRepaso]] = {}
    for t in tarjetas:
        por_examen.setdefault(t.cuestionario_id, {})[t.pregunta_id] = t
    if not por_examen:
        return []  # sin tarjetas no falló nada en un examen con respuestas visibles
    cuestionarios = db.query(Cuestionario).filter(Cuestionario.id.in_(por_examen)).all()
    resultado = []
    for cuestionario in cuestionarios:
        if not configuracion.respuestas_visibles(cuestionario, ahora):
            continue
        intentos = db.query(Intento).filter(Intento.cuestionario_id == cuestionario.id, Intento.estudiante_id == estudiante_id).all()
        if not intentos:
            continue
        propias = por_examen[cuestionario.id]
        estado = temas_debiles.estado_de_preguntas(preguntas_con_ids(cuestionario, db), intentos)
        temas = temas_debiles.temas_de_la_guia(cuestionario)
        # Una pregunta dominada en el repaso cuenta como bien aunque en el último intento la haya fallado
        al_dia = {pid: {**d, "acertada": d["acertada"] or (pid in propias and propias[pid].fecha_dominada is not None)}
                  for pid, d in estado.items()}
        bien = {g["titulo"] for g in temas_debiles.agrupar(al_dia, temas) if g["nivel"] == "bien"}
        # Solo los grupos donde falló algo (tienen tarjeta): los que siempre tuvo bien no son un logro nuevo
        con_tarjeta = {pid: d for pid, d in estado.items() if pid in propias}
        for grupo in temas_debiles.agrupar(con_tarjeta, temas):
            if grupo["titulo"] not in bien or grupo["tipo"] == "sin_fuente":
                continue
            # Se ganó cuando quedó bien la última de sus preguntas: su último intento o el día que la dominó
            fechas = []
            for pid, d in con_tarjeta.items():
                if temas_debiles.agrupar({pid: d}, temas)[0]["titulo"] != grupo["titulo"]:
                    continue
                tarjeta = propias[pid]
                intento = next((i for i in intentos if i.id == d["intento_id"]), None)
                fechas.append(tarjeta.fecha_dominada if tarjeta.fecha_dominada else (intento.fecha if intento else None))
            fecha = max((f for f in fechas if f is not None), default=None)
            resultado.append({
                "examen_id": cuestionario.id,
                "examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
                "tema": grupo["titulo"],
                "tipo": grupo["tipo"],
                "fecha": fecha,
            })
    resultado.sort(key=lambda t: t["fecha"] or datetime.datetime.min, reverse=True)
    return resultado[:MAX_TEMAS]


# ---------- Insignias ----------

def _metas(nombre: str, icono: str, valor: int, metas: tuple[int, ...], titulo, detalle, fechas: dict[int, object]) -> tuple[list, dict | None]:
    """Las insignias ganadas de una serie y la siguiente meta ({faltan, meta, titulo}) o None."""
    ganadas = [
        {"id": f"{nombre}-{meta}", "tipo": nombre, "icono": icono, "titulo": titulo(meta), "detalle": detalle(meta),
         "fecha": fechas.get(meta)}
        for meta in metas if valor >= meta
    ]
    siguiente = next((m for m in metas if valor < m), None)
    return ganadas, ({"tipo": nombre, "icono": icono, "meta": siguiente, "actual": valor, "faltan": siguiente - valor,
                      "titulo": titulo(siguiente)} if siguiente else None)


def logros(estudiante_id: int, db: Session, ahora: datetime.datetime | None = None) -> dict:
    from repaso import dia_local, sincronizar
    ahora = ahora or ahora_utc()
    sincronizar(estudiante_id, db, ahora)  # las tarjetas al día, como las ve en el repaso
    hoy = dia_local(ahora)
    racha = rachas(dias_de_practica(estudiante_id, db), hoy)

    fechas_dominadas = sorted(f.fecha_dominada for f in db.query(TarjetaRepaso.fecha_dominada).filter(
        TarjetaRepaso.estudiante_id == estudiante_id, TarjetaRepaso.fecha_dominada.isnot(None)))
    fechas_practicas = sorted(f.fecha_terminada for f in db.query(Practica.fecha_terminada).filter(
        Practica.estudiante_id == estudiante_id, Practica.fecha_terminada.isnot(None)))

    def plural(n, uno, varios):
        return uno if n == 1 else varios

    series = [
        _metas("racha", "local_fire_department", racha["mejor"], METAS_RACHA,
               lambda m: f"{m} días seguidos practicando",
               lambda m: f"Repasaste o practicaste {m} días sin saltarte ninguno.",
               {m: racha["hitos"].get(m) for m in METAS_RACHA}),
        _metas("dominadas", "verified", len(fechas_dominadas), METAS_DOMINADAS,
               lambda m: "Tu primera pregunta dominada" if m == 1 else f"{m} preguntas dominadas",
               lambda m: f"{plural(m, 'Una pregunta que fallaste ya', f'{m} preguntas que fallaste ya')} "
                         f"{plural(m, 'la respondes', 'las respondes')} bien en los tres repasos.",
               {m: fechas_dominadas[m - 1] for m in METAS_DOMINADAS if len(fechas_dominadas) >= m}),
        _metas("practicas", "fitness_center", len(fechas_practicas), METAS_PRACTICAS,
               lambda m: "Tu primera práctica terminada" if m == 1 else f"{m} prácticas terminadas",
               lambda m: f"Terminaste {plural(m, 'una práctica', f'{m} prácticas')} con preguntas nuevas sobre lo que fallaste.",
               {m: fechas_practicas[m - 1] for m in METAS_PRACTICAS if len(fechas_practicas) >= m}),
    ]
    insignias = [i for ganadas, _ in series for i in ganadas]
    siguientes = [s for _, s in series if s]
    for tema in temas_superados(estudiante_id, db, ahora):
        if tema["tipo"] == "tema":
            titulo = f"Superaste «{tema['tema']}»"
        else:  # "Página 3" / "Páginas 3-4"
            titulo = f"Superaste {'las' if tema['tema'].startswith('Páginas') else 'la'} {tema['tema'][0].lower()}{tema['tema'][1:]}"
        insignias.append({
            "id": f"tema-{tema['examen_id']}-{tema['tema']}", "tipo": "tema", "icono": "workspace_premium",
            "titulo": titulo, "detalle": f"En «{tema['examen']}»: lo que fallaste ahí ya lo tienes bien.",
            "fecha": tema["fecha"], "examen_id": tema["examen_id"],
        })
    return {
        "racha": {"actual": racha["actual"], "mejor": racha["mejor"], "practico_hoy": racha["practico_hoy"]},
        "insignias": insignias,
        "siguientes": siguientes,
    }


def racha_de(estudiante_id: int, db: Session, ahora: datetime.datetime) -> dict:
    """Solo la racha (sin insignias): para el repaso, después de cada tarjeta."""
    from repaso import dia_local
    racha = rachas(dias_de_practica(estudiante_id, db), dia_local(ahora))
    return {"actual": racha["actual"], "mejor": racha["mejor"], "practico_hoy": racha["practico_hoy"]}


def borrar_dias(db: Session, estudiante_id: int):
    db.query(DiaRepaso).filter(DiaRepaso.estudiante_id == estudiante_id).delete(synchronize_session=False)


@router.get("")
def ver_logros(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Estudiante: su racha de práctica y sus insignias."""
    if usuario.rol != "estudiante":
        raise HTTPException(status_code=403, detail="Las rachas e insignias son solo para estudiantes.")
    return logros(usuario.id, db)
