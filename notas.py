"""6.7 Notas personales en las preguntas de la revisión.

- En la revisión de un intento, el estudiante escribe una nota en cualquier pregunta para estudiar después.
- Una nota por estudiante y pregunta (por su id estable, 4.6): la misma aparece en todos sus intentos de ese
  examen, aunque el docente reordene las preguntas. Guardarla vacía la borra.
- Privada: solo el estudiante que hizo el intento; el docente no la ve.
- "Mis notas" junta todas, con la pregunta como la vio en su último intento. Las de preguntas que el docente
  borró se eliminan al consultarlas.
- Se borran con el examen o la cuenta.
"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import versiones
from auth import usuario_actual
from database import Cuestionario, Intento, NotaPregunta, Usuario, ahora_utc, get_db

router = APIRouter(tags=["notas"])

MAX_CARACTERES = 2000


class TextoNota(BaseModel):
    texto: str = Field(default="", max_length=MAX_CARACTERES)


def _nota_a_dict(nota: NotaPregunta) -> dict:
    return {"texto": nota.texto, "fecha": nota.fecha_actualizada or nota.fecha}


def _preguntas_del_intento(cuestionario: Cuestionario, intento: Intento, db: Session) -> list:
    from main import preguntas_con_ids  # aquí: main importa este módulo
    return versiones.preguntas_efectivas(preguntas_con_ids(cuestionario, db), intento.orden)


def _intento_propio(intento_id: int, usuario: Usuario, db: Session) -> tuple[Intento, Cuestionario]:
    intento = db.query(Intento).filter(Intento.id == intento_id).first()
    cuestionario = intento and db.query(Cuestionario).filter(Cuestionario.id == intento.cuestionario_id).first()
    if intento is None or cuestionario is None or intento.estudiante_id != usuario.id:
        raise HTTPException(status_code=404, detail="Intento no encontrado.")
    return intento, cuestionario


def borrar_notas(db: Session, *, cuestionario_ids: list[int] | None = None, estudiante_id: int | None = None):
    consulta = db.query(NotaPregunta)
    if cuestionario_ids is not None:
        consulta = consulta.filter(NotaPregunta.cuestionario_id.in_(cuestionario_ids))
    if estudiante_id is not None:
        consulta = consulta.filter(NotaPregunta.estudiante_id == estudiante_id)
    consulta.delete(synchronize_session=False)


def notas_de(estudiante_id: int, cuestionario_id: int, db: Session) -> dict[str, NotaPregunta]:
    """{ id de pregunta: nota } del estudiante en un examen (para la revisión y el repaso)."""
    return {n.pregunta_id: n for n in db.query(NotaPregunta).filter(
        NotaPregunta.estudiante_id == estudiante_id, NotaPregunta.cuestionario_id == cuestionario_id)}


# ---------- Endpoints ----------

@router.get("/api/intentos/{intento_id}/notas")
def notas_del_intento(intento_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Las notas del estudiante en las preguntas del intento: { "<índice>": { texto, fecha } }."""
    intento, cuestionario = _intento_propio(intento_id, usuario, db)
    notas = notas_de(usuario.id, cuestionario.id, db)
    preguntas = _preguntas_del_intento(cuestionario, intento, db)
    return {"notas": {str(i): _nota_a_dict(notas[p["id"]]) for i, p in enumerate(preguntas) if p.get("id") in notas},
            "max_caracteres": MAX_CARACTERES}


@router.put("/api/intentos/{intento_id}/notas/{indice}")
def guardar_nota(intento_id: int, indice: int, datos: TextoNota, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Guarda la nota de una pregunta del intento; vacía, la borra. Devuelve { nota: { texto, fecha } | null }."""
    intento, cuestionario = _intento_propio(intento_id, usuario, db)
    preguntas = _preguntas_del_intento(cuestionario, intento, db)
    if not 0 <= indice < len(preguntas) or not preguntas[indice].get("id"):
        raise HTTPException(status_code=404, detail="Pregunta no encontrada.")
    pregunta_id = preguntas[indice]["id"]
    nota = db.query(NotaPregunta).filter(NotaPregunta.estudiante_id == usuario.id, NotaPregunta.cuestionario_id == cuestionario.id,
                                         NotaPregunta.pregunta_id == pregunta_id).first()
    texto = datos.texto.strip()
    if not texto:
        if nota is not None:
            db.delete(nota)
            db.commit()
        return {"nota": None}
    ahora = ahora_utc()
    if nota is None:
        nota = NotaPregunta(estudiante_id=usuario.id, cuestionario_id=cuestionario.id, pregunta_id=pregunta_id,
                            texto=texto, fecha=ahora, fecha_actualizada=ahora)
        db.add(nota)
    else:
        nota.texto, nota.fecha_actualizada = texto, ahora
    db.commit()
    return {"nota": _nota_a_dict(nota)}


@router.get("/api/notas")
def mis_notas(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """
    Estudiante: todas sus notas, agrupadas por examen (el más reciente primero), cada una con la pregunta como la
    vio en su último intento y ese intento (para abrir la revisión).
    """
    if usuario.rol != "estudiante":
        raise HTTPException(status_code=403, detail="Las notas son solo para estudiantes.")
    notas = db.query(NotaPregunta).filter(NotaPregunta.estudiante_id == usuario.id).all()
    ids = {n.cuestionario_id for n in notas}
    cuestionarios = {c.id: c for c in db.query(Cuestionario).filter(Cuestionario.id.in_(ids))} if ids else {}
    ultimos = {}
    for intento in db.query(Intento).filter(Intento.estudiante_id == usuario.id, Intento.cuestionario_id.in_(ids)).all() if ids else []:
        previo = ultimos.get(intento.cuestionario_id)
        if previo is None or (intento.fecha, intento.id) > (previo.fecha, previo.id):
            ultimos[intento.cuestionario_id] = intento
    examenes, huerfanas = {}, []
    for nota in notas:
        cuestionario, intento = cuestionarios.get(nota.cuestionario_id), ultimos.get(nota.cuestionario_id)
        preguntas = _preguntas_del_intento(cuestionario, intento, db) if cuestionario and intento else []
        indice = next((i for i, p in enumerate(preguntas) if p.get("id") == nota.pregunta_id), None)
        if indice is None:  # el docente borró la pregunta (o ya no hay intento)
            huerfanas.append(nota)
            continue
        examen = examenes.setdefault(cuestionario.id, {
            "id": cuestionario.id, "nombre_examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
            "materia": cuestionario.materia, "intento_id": intento.id, "notas": [], "_fecha": None})
        fecha = nota.fecha_actualizada or nota.fecha
        examen["notas"].append({"indice": indice, "numero": indice + 1, "pregunta": preguntas[indice].get("pregunta", ""), **_nota_a_dict(nota)})
        examen["_fecha"] = max(examen["_fecha"] or fecha, fecha)
    for nota in huerfanas:
        db.delete(nota)
    if huerfanas:
        db.commit()
    resultado = sorted(examenes.values(), key=lambda e: e["_fecha"], reverse=True)
    for examen in resultado:
        del examen["_fecha"]
        examen["notas"].sort(key=lambda n: n["indice"])
    return {"examenes": resultado}
