"""4.4 Comunidad útil: exámenes que los docentes comparten para que otros los clonen.

- Al compartir, el docente indica la materia, el nivel educativo y una descripción breve.
- La lista se busca (sin distinguir acentos ni mayúsculas) y se filtra por materia, nivel y
  complejidad; se ordena por recientes, mejor valorados o más clonados.
- Cada docente puede valorar con 1 a 5 estrellas los exámenes de otros (uno por examen).
- Cada clonación hecha por otro docente suma uno a `veces_clonado` del original; la copia guarda
  `clonado_de`. El contador no baja si la copia se borra: mide cuántas veces se aprovechó.
- La vista previa muestra las preguntas con la clave (solo docentes), sin las valoraciones
  internas del autor (2.7).
"""
import datetime
import unicodedata
from collections import Counter
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

import valoraciones
from auth import cuestionario_propio, docente_actual
from database import Cuestionario, Usuario, ValoracionComunidad, ahora_utc, get_db

router = APIRouter(tags=["comunidad"])

NIVELES_EDUCATIVOS = ("primaria", "secundaria", "bachillerato", "universidad", "posgrado", "otro")
NivelEducativo = Literal["primaria", "secundaria", "bachillerato", "universidad", "posgrado", "otro"]
Orden = Literal["recientes", "valorados", "clonados"]
MAX_DESCRIPCION = 300
MAX_MATERIA = 80


class Compartir(BaseModel):
    # Todos opcionales: sin cuerpo se comparte con lo que el examen ya tiene
    materia: str | None = Field(default=None, max_length=MAX_MATERIA)
    nivel_educativo: NivelEducativo | None = None
    descripcion: str | None = Field(default=None, max_length=MAX_DESCRIPCION)


class Estrellas(BaseModel):
    estrellas: int | None = Field(default=None, ge=1, le=5)  # None quita la valoración


def normalizar(texto: str | None) -> str:
    """Minúsculas, sin acentos y con espacios simples: 'Matemáticas ' == 'matematicas'."""
    if not texto:
        return ""
    sin_acentos = "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")
    return " ".join(sin_acentos.lower().split())


def _limpio(texto: str | None) -> str | None:
    texto = " ".join((texto or "").split())
    return texto or None


def _tipos(preguntas: list) -> dict:
    conteo = Counter((p.get("tipo") or "opcion_multiple") for p in preguntas or [] if isinstance(p, dict))
    return dict(conteo)


def _resumen_valoraciones(ids: list[int], docente_id: int, db: Session) -> dict[int, dict]:
    """{cuestionario_id: {promedio, total, mia}} para los ids dados."""
    resumen = {i: {"promedio": None, "total": 0, "mia": None} for i in ids}
    if not ids:
        return resumen
    filas = (
        db.query(ValoracionComunidad.cuestionario_id, func.avg(ValoracionComunidad.estrellas), func.count(ValoracionComunidad.id))
        .filter(ValoracionComunidad.cuestionario_id.in_(ids))
        .group_by(ValoracionComunidad.cuestionario_id)
    )
    for cuestionario_id, promedio, total in filas:
        resumen[cuestionario_id]["promedio"] = round(float(promedio), 1)
        resumen[cuestionario_id]["total"] = total
    for fila in db.query(ValoracionComunidad.cuestionario_id, ValoracionComunidad.estrellas).filter(
        ValoracionComunidad.cuestionario_id.in_(ids), ValoracionComunidad.docente_id == docente_id
    ):
        resumen[fila.cuestionario_id]["mia"] = fila.estrellas
    return resumen


def _tarjeta(c: Cuestionario, autor: str | None, docente_id: int, valoracion: dict) -> dict:
    preguntas = c.preguntas_json or []
    return {
        "id": c.id,
        "nombre_examen": c.nombre_examen or c.nombre_documento or "Examen sin título",
        "materia": c.materia,
        "nivel_educativo": c.nivel_educativo,
        "complejidad": c.complejidad,
        "descripcion": c.descripcion_comunidad,
        "nombre_documento": c.nombre_documento,
        "autor": autor or "Docente",
        "es_propio": c.usuario_id == docente_id,
        "num_preguntas": len(preguntas),
        "tipos": _tipos(preguntas),
        "valoracion": valoracion,
        "veces_clonado": c.veces_clonado or 0,
        "fecha_compartido": c.fecha_compartido or c.fecha_creacion,
    }


def _materias(filas) -> list[str]:
    """Materias distintas (sin importar acentos ni mayúsculas), con la escritura más usada."""
    escrituras: dict[str, Counter] = {}
    for c, _ in filas:
        clave = normalizar(c.materia)
        if clave:
            escrituras.setdefault(clave, Counter())[" ".join(c.materia.split())] += 1
    return sorted((conteo.most_common(1)[0][0] for conteo in escrituras.values()), key=normalizar)


def _coincide(c: Cuestionario, autor: str | None, termino: str) -> bool:
    texto = normalizar(" ".join(filter(None, [c.nombre_examen, c.materia, c.descripcion_comunidad, c.nombre_documento, autor])))
    return all(palabra in texto for palabra in termino.split())


def _compartido(cuestionario_id: int, db: Session) -> Cuestionario:
    cuestionario = db.get(Cuestionario, cuestionario_id)
    if not cuestionario or not cuestionario.compartido_comunidad:
        raise HTTPException(status_code=404, detail="Este examen no está en la comunidad.")
    return cuestionario


@router.get("/api/comunidad/cuestionarios")
def listar(
    q: str = Query(default="", max_length=100),
    materia: str = Query(default="", max_length=MAX_MATERIA),
    nivel: NivelEducativo | None = None,
    complejidad: Literal["basico", "equilibrado", "avanzado"] | None = None,
    orden: Orden = "recientes",
    usuario: Usuario = Depends(docente_actual),
    db: Session = Depends(get_db),
):
    """Exámenes compartidos, filtrados y ordenados. `materias` lista todas las materias para el filtro."""
    filas = (
        db.query(Cuestionario, Usuario.nombre)
        .outerjoin(Usuario, Cuestionario.usuario_id == Usuario.id)
        .filter(Cuestionario.compartido_comunidad == True)  # noqa: E712
        .all()
    )
    materias = _materias(filas)

    termino, materia_buscada = normalizar(q), normalizar(materia)
    elegidas = [
        (c, autor) for c, autor in filas
        if (not termino or _coincide(c, autor, termino))
        and (not materia_buscada or normalizar(c.materia) == materia_buscada)
        and (not nivel or c.nivel_educativo == nivel)
        and (not complejidad or c.complejidad == complejidad)
    ]
    resumen = _resumen_valoraciones([c.id for c, _ in elegidas], usuario.id, db)
    tarjetas = [_tarjeta(c, autor, usuario.id, resumen[c.id]) for c, autor in elegidas]

    # Recientes primero; en los otros órdenes, la recencia desempata
    tarjetas.sort(key=lambda t: (t["fecha_compartido"] or datetime.datetime.min, t["id"]), reverse=True)
    if orden == "valorados":
        # Promedio y, a igual promedio, más valoraciones; los que no tienen valoración van al final
        tarjetas.sort(key=lambda t: (t["valoracion"]["promedio"] or 0, t["valoracion"]["total"]), reverse=True)
    elif orden == "clonados":
        tarjetas.sort(key=lambda t: t["veces_clonado"], reverse=True)

    return {"data": tarjetas, "materias": materias, "total_compartidos": len(filas)}


@router.get("/api/comunidad/cuestionarios/{cuestionario_id}")
def vista_previa(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Las preguntas completas (con clave) para decidir si vale la pena clonarlo."""
    cuestionario = _compartido(cuestionario_id, db)
    autor = db.get(Usuario, cuestionario.usuario_id)
    resumen = _resumen_valoraciones([cuestionario.id], usuario.id, db)[cuestionario.id]
    return {
        **_tarjeta(cuestionario, autor.nombre if autor else None, usuario.id, resumen),
        "preguntas": valoraciones.sin_valoraciones(cuestionario.preguntas_json or []),
    }


@router.put("/api/comunidad/cuestionarios/{cuestionario_id}/valoracion")
def valorar(cuestionario_id: int, datos: Estrellas, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = _compartido(cuestionario_id, db)
    if cuestionario.usuario_id == usuario.id:
        raise HTTPException(status_code=400, detail="No puedes valorar tus propios exámenes.")
    actual = db.query(ValoracionComunidad).filter_by(cuestionario_id=cuestionario.id, docente_id=usuario.id).first()
    if datos.estrellas is None:
        if actual:
            db.delete(actual)
    elif actual:
        actual.estrellas = datos.estrellas
        actual.fecha = ahora_utc()
    else:
        db.add(ValoracionComunidad(cuestionario_id=cuestionario.id, docente_id=usuario.id, estrellas=datos.estrellas))
    db.commit()
    return {"valoracion": _resumen_valoraciones([cuestionario.id], usuario.id, db)[cuestionario.id]}


@router.put("/api/cuestionarios/{cuestionario_id}/compartir")
def compartir(cuestionario_id: int, datos: Compartir | None = None, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Comparte el examen (o actualiza sus datos si ya estaba compartido)."""
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    if datos is not None:
        if "materia" in datos.model_fields_set:
            cuestionario.materia = _limpio(datos.materia)
        if "nivel_educativo" in datos.model_fields_set:
            cuestionario.nivel_educativo = datos.nivel_educativo
        if "descripcion" in datos.model_fields_set:
            cuestionario.descripcion_comunidad = _limpio(datos.descripcion)
    cuestionario.compartido_comunidad = True
    # Se conserva la primera fecha: retirarlo y volver a compartirlo no lo sube en "recientes"
    if cuestionario.fecha_compartido is None:
        cuestionario.fecha_compartido = ahora_utc()
    db.commit()
    return {"mensaje": "Examen compartido en la comunidad.", "cuestionario": _datos_compartidos(cuestionario)}


@router.delete("/api/cuestionarios/{cuestionario_id}/compartir")
def dejar_de_compartir(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Lo retira de la comunidad. Las copias ya hechas y las valoraciones se conservan."""
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    cuestionario.compartido_comunidad = False
    db.commit()
    return {"mensaje": "El examen ya no está en la comunidad.", "cuestionario": _datos_compartidos(cuestionario)}


def _datos_compartidos(c: Cuestionario) -> dict:
    return {
        "id": c.id, "compartido_comunidad": bool(c.compartido_comunidad), "materia": c.materia,
        "nivel_educativo": c.nivel_educativo, "descripcion_comunidad": c.descripcion_comunidad,
        "fecha_compartido": c.fecha_compartido,
    }


@router.post("/api/cuestionarios/{cuestionario_id}/clonar")
def clonar(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Copia un examen de la comunidad (o uno propio) al historial del docente, como borrador privado."""
    original = db.get(Cuestionario, cuestionario_id)
    if not original:
        raise HTTPException(status_code=404, detail="Cuestionario base no encontrado")
    propio = original.usuario_id == usuario.id
    # Solo se pueden clonar exámenes compartidos en la comunidad (o los propios), no los privados de otros
    if not original.compartido_comunidad and not propio:
        raise HTTPException(status_code=403, detail="Este cuestionario no está compartido en la comunidad.")

    copia = Cuestionario(
        nombre_examen=f"{original.nombre_examen or original.nombre_documento or 'Examen'} (Copia)",
        nombre_documento=original.nombre_documento,
        materia=original.materia,
        nivel_educativo=original.nivel_educativo,
        complejidad=original.complejidad,
        # La valoración de cada pregunta (2.7) es de quien la hizo
        preguntas_json=valoraciones.sin_valoraciones(original.preguntas_json),
        usuario_id=usuario.id,
        publicado=False,             # nace como borrador privado
        compartido_comunidad=False,  # no se vuelve a compartir solo
        clonado_de=original.id,
    )
    if not propio:
        original.veces_clonado = (original.veces_clonado or 0) + 1
    db.add(copia)
    db.commit()
    db.refresh(copia)
    return {"status": "success", "mensaje": "Examen clonado exitosamente", "id": copia.id}


def borrar_valoraciones(db: Session, cuestionario_ids: list[int] | None = None, docente_id: int | None = None):
    """Al borrar exámenes (sus valoraciones recibidas) o una cuenta (las que dio)."""
    if cuestionario_ids:
        db.query(ValoracionComunidad).filter(ValoracionComunidad.cuestionario_id.in_(cuestionario_ids)).delete(synchronize_session=False)
    if docente_id is not None:
        db.query(ValoracionComunidad).filter(ValoracionComunidad.docente_id == docente_id).delete(synchronize_session=False)
