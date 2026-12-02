"""4.9 Banco de preguntas: combinar preguntas de varios exámenes (y por tanto de varios PDFs) en uno nuevo.

- GET /api/banco devuelve todas las preguntas de los exámenes del docente, con lo que ayuda a elegir:
  la valoración de 2.7 (útil / no útil y el motivo), el porcentaje de aciertos en los intentos de los
  estudiantes, cuántas veces la reportaron (2.5) y si tiene cita al documento (2.1). Los filtros y el
  orden se aplican en el navegador (son pocas preguntas por docente y así la búsqueda es inmediata).
- Las preguntas repetidas (mismo texto sin acentos ni mayúsculas, p. ej. un examen y su copia) se
  muestran una vez, con la lista de exámenes donde aparecen; sus intentos y reportes se suman. Se
  representa con la mejor copia: útil antes que sin valorar, sin valorar antes que no útil; luego la
  que tiene más respuestas.
- POST /api/banco/examen crea un borrador (sin publicar) con las preguntas elegidas, en ese orden.
  Cada pregunta es una copia: ids nuevos, sin valoración (es de la pregunta original y contaría dos
  veces en la calidad del generador), con `origen: "banco"` y `banco_de` (de qué examen y pregunta
  salió). Las preguntas del banco no cuentan en las estadísticas del generador (valoraciones.py).
"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth import docente_actual
from comunidad import normalizar
from database import Cuestionario, Intento, Reporte, Usuario, get_db
from identificadores import normalizar_preguntas

router = APIRouter(prefix="/api/banco", tags=["banco"])

MAXIMO_PREGUNTAS = 100
CAMPOS_PROPIOS = ("id", "ids_opciones", "id_correcta", "valoracion", "banco_de")


class Referencia(BaseModel):
    cuestionario_id: int
    pregunta_id: str = Field(min_length=1, max_length=40)


class NuevoExamen(BaseModel):
    nombre_examen: str = Field(min_length=1, max_length=150)
    materia: str | None = Field(default=None, max_length=100)
    preguntas: list[Referencia] = Field(min_length=1, max_length=MAXIMO_PREGUNTAS)


# ---------- Resultados por pregunta ----------

def resultados_por_pregunta(cuestionario: Cuestionario, intentos: list[Intento]) -> dict[str, dict]:
    """
    { id de pregunta: {"respuestas", "puntos"} } con los intentos entregados.
    Opción múltiple y verdadero/falso: la opción elegida dice a qué pregunta pertenece (los ids de
    opción son únicos en el examen) y vale 1 si es la correcta. Respuesta corta: su puntaje (0, ½, 1).
    Las preguntas sin responder no cuentan.
    """
    pregunta_de_opcion: dict[str, dict] = {}
    for pregunta in cuestionario.preguntas_json or []:
        for id_opcion in pregunta.get("ids_opciones") or []:
            pregunta_de_opcion[id_opcion] = pregunta
    resultado: dict[str, dict] = {}
    for intento in intentos:
        for valor in (intento.respuestas or {}).values():
            pregunta = pregunta_de_opcion.get(valor) if isinstance(valor, str) else None
            if pregunta is None or not pregunta.get("id"):
                continue
            datos = resultado.setdefault(pregunta["id"], {"respuestas": 0, "puntos": 0.0})
            datos["respuestas"] += 1
            datos["puntos"] += 1 if valor == pregunta.get("id_correcta") else 0
        for corta in (intento.respuestas_cortas or {}).values():
            if not isinstance(corta, dict) or not corta.get("pregunta_id") or corta.get("estado") == "vacia":
                continue
            datos = resultado.setdefault(corta["pregunta_id"], {"respuestas": 0, "puntos": 0.0})
            datos["respuestas"] += 1
            datos["puntos"] += float(corta.get("puntaje") or 0)
    return resultado


def _prioridad(item: dict) -> tuple:
    util = (item.get("valoracion") or {}).get("util")
    return (0 if util is True else 1 if util is None else 2, -item["respuestas"])


def _fuente(pregunta: dict) -> dict | None:
    fuente = pregunta.get("fuente")
    if not isinstance(fuente, dict):
        return None
    return {"pagina": fuente.get("pagina"), "pagina_fin": fuente.get("pagina_fin"),
            "cita": fuente.get("cita"), "literal": bool(fuente.get("literal"))}


def preguntas_del_banco(docente_id: int, db: Session) -> dict:
    cuestionarios = db.query(Cuestionario).filter(Cuestionario.usuario_id == docente_id) \
        .order_by(Cuestionario.id.desc()).all()
    ids = [c.id for c in cuestionarios]
    intentos_por_examen: dict[int, list[Intento]] = {}
    reportes_por_pregunta: dict[tuple[int, str], int] = {}
    if ids:
        for intento in db.query(Intento).filter(Intento.cuestionario_id.in_(ids)):
            intentos_por_examen.setdefault(intento.cuestionario_id, []).append(intento)
        for reporte in db.query(Reporte.cuestionario_id, Reporte.pregunta_id).filter(Reporte.cuestionario_id.in_(ids)):
            if reporte.pregunta_id:
                clave = (reporte.cuestionario_id, reporte.pregunta_id)
                reportes_por_pregunta[clave] = reportes_por_pregunta.get(clave, 0) + 1

    grupos: dict[str, list[dict]] = {}
    for c in cuestionarios:
        resultados = resultados_por_pregunta(c, intentos_por_examen.get(c.id, []))
        examen = {"id": c.id, "nombre": c.nombre_examen or c.nombre_documento or "Examen"}
        for pregunta in c.preguntas_json or []:
            if not isinstance(pregunta, dict) or not pregunta.get("id") or not (pregunta.get("pregunta") or "").strip():
                continue
            datos = resultados.get(pregunta["id"], {"respuestas": 0, "puntos": 0.0})
            item = {
                "cuestionario_id": c.id,
                "pregunta_id": pregunta["id"],
                "tipo": pregunta.get("tipo") or "opcion_multiple",
                "pregunta": pregunta.get("pregunta"),
                "opciones": pregunta.get("opciones") or [],
                "respuesta_correcta": pregunta.get("respuesta_correcta"),
                "justificacion_pedagogica": pregunta.get("justificacion_pedagogica"),
                "puntuacion": pregunta.get("puntuacion") or 1,
                "fuente": _fuente(pregunta),
                "valoracion": {k: pregunta["valoracion"].get(k) for k in ("util", "motivo")} if isinstance(pregunta.get("valoracion"), dict) else None,
                "origen": pregunta.get("origen") or "generada",
                "examen": examen,
                "materia": c.materia,
                "documento": c.nombre_documento,
                "complejidad": c.complejidad,
                "fecha": c.fecha_creacion,
                "respuestas": datos["respuestas"],
                "puntos": datos["puntos"],
                "reportes": reportes_por_pregunta.get((c.id, pregunta["id"]), 0),
            }
            grupos.setdefault(normalizar(pregunta.get("pregunta")), []).append(item)

    resultado = []
    for apariciones in grupos.values():
        mejor = min(apariciones, key=_prioridad)
        respuestas = sum(a["respuestas"] for a in apariciones)
        puntos = sum(a.pop("puntos") for a in apariciones)
        mejor.update({
            "respuestas": respuestas,
            "aciertos": round(puntos / respuestas, 3) if respuestas else None,  # 0 a 1
            "reportes": sum(a["reportes"] for a in apariciones),
            # Los otros exámenes donde está la misma pregunta
            "tambien_en": [a["examen"] for a in apariciones if a is not mejor],
        })
        resultado.append(mejor)
    # Del examen más reciente al más antiguo y, dentro de cada uno, en su orden
    return {
        "preguntas": resultado,
        "examenes": [{"id": c.id, "nombre": c.nombre_examen or c.nombre_documento or "Examen", "materia": c.materia,
                      "documento": c.nombre_documento} for c in cuestionarios],
    }


# ---------- Crear el examen ----------

def copia_para_banco(pregunta: dict, cuestionario_id: int) -> dict:
    copia = {k: v for k, v in pregunta.items() if k not in CAMPOS_PROPIOS}
    copia["origen"] = "banco"
    copia["banco_de"] = {"cuestionario_id": cuestionario_id, "pregunta_id": pregunta.get("id")}
    return copia


def _comun(valores: list):
    distintos = {v for v in valores if v}
    return distintos.pop() if len(distintos) == 1 else None


@router.get("")
def listar(usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    return preguntas_del_banco(usuario.id, db)


@router.post("/examen")
def crear_examen(datos: NuevoExamen, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    nombre = " ".join(datos.nombre_examen.split())
    if not nombre:
        raise HTTPException(status_code=400, detail="El examen necesita un nombre.")
    ids = {r.cuestionario_id for r in datos.preguntas}
    examenes = {c.id: c for c in db.query(Cuestionario).filter(Cuestionario.id.in_(ids), Cuestionario.usuario_id == usuario.id)}

    preguntas, origenes, vistas = [], [], set()
    for referencia in datos.preguntas:
        cuestionario = examenes.get(referencia.cuestionario_id)
        pregunta = next((p for p in (cuestionario.preguntas_json or []) if isinstance(p, dict) and p.get("id") == referencia.pregunta_id), None) if cuestionario else None
        if pregunta is None:
            raise HTTPException(status_code=404, detail="Una de las preguntas elegidas ya no existe (¿se editó o borró su examen?). Actualiza el banco y vuelve a elegir.")
        clave = normalizar(pregunta.get("pregunta"))
        if clave in vistas:
            continue  # la misma pregunta elegida dos veces
        vistas.add(clave)
        preguntas.append(copia_para_banco(pregunta, cuestionario.id))
        origenes.append(cuestionario)

    documentos = [c.nombre_documento for c in origenes]
    documento = _comun(documentos) or f"Varios documentos ({len({d for d in documentos if d})})"
    nuevo = Cuestionario(
        nombre_examen=nombre,
        nombre_documento=documento,
        materia=(datos.materia or "").strip() or _comun([c.materia for c in origenes]),
        complejidad=_comun([c.complejidad for c in origenes]),  # mezcla de complejidades: sin dato
        preguntas_json=normalizar_preguntas(preguntas),
        usuario_id=usuario.id,
        publicado=False,
        compartido_comunidad=False,
    )
    db.add(nuevo)
    db.commit()
    db.refresh(nuevo)
    return {"id": nuevo.id, "num_preguntas": len(preguntas), "mensaje": "Examen creado con el banco de preguntas"}
