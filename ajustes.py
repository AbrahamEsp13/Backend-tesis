"""6.10 Ajustes por alumno que asigna el docente: tiempo extra, letra grande y lectura en voz alta.

- Un registro por docente y estudiante: valen en todos los exámenes de ese docente (el docente los
  asigna desde el detalle de una de sus clases, solo a estudiantes que están en ella).
- Tiempo extra: un porcentaje sobre el tiempo límite (4.1). Se copia en el InicioIntento al empezar,
  así el reloj del servidor (fin del intento, entrega automática y "fuera de tiempo") lo respeta aunque
  el docente cambie el ajuste después. Si el docente lo sube mientras el estudiante responde, también
  se alarga el intento en curso; si lo baja, el intento en curso no se acorta. No mueve la fecha límite.
- Letra grande y lectura en voz alta: solo cambian cómo ve el examen el estudiante. La voz es la del
  navegador (speechSynthesis), sin gastar IA.
- Sin ningún ajuste no se guarda fila. Se borran con la cuenta del docente o del estudiante.
"""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from auth import docente_actual
from clases import clase_propia
from database import AjusteEstudiante, ClaseEstudiante, Cuestionario, InicioIntento, Usuario, ahora_utc, get_db

router = APIRouter(tags=["ajustes"])

OPCIONES_TIEMPO_EXTRA = (0, 25, 50, 100)
SIN_AJUSTES = {"tiempo_extra": 0, "letra_grande": False, "lectura_voz": False}


class Ajustes(BaseModel):
    tiempo_extra: Literal[0, 25, 50, 100] = 0
    letra_grande: bool = False
    lectura_voz: bool = False


def a_dict(ajuste: AjusteEstudiante | None) -> dict:
    if ajuste is None:
        return dict(SIN_AJUSTES)
    return {
        "tiempo_extra": ajuste.tiempo_extra or 0,
        "letra_grande": bool(ajuste.letra_grande),
        "lectura_voz": bool(ajuste.lectura_voz),
    }


def ajustes_de(docente_id: int, estudiante_id: int, db: Session) -> dict:
    ajuste = db.query(AjusteEstudiante).filter(
        AjusteEstudiante.docente_id == docente_id, AjusteEstudiante.estudiante_id == estudiante_id
    ).first()
    return a_dict(ajuste)


def ajustes_de_estudiantes(docente_id: int, estudiante_ids: list[int], db: Session) -> dict[int, dict]:
    """{ id del estudiante: ajustes } para los que se pidan (sin ajustes = valores por omisión)."""
    if not estudiante_ids:
        return {}
    filas = db.query(AjusteEstudiante).filter(
        AjusteEstudiante.docente_id == docente_id, AjusteEstudiante.estudiante_id.in_(estudiante_ids)
    ).all()
    por_id = {f.estudiante_id: a_dict(f) for f in filas}
    return {i: por_id.get(i, dict(SIN_AJUSTES)) for i in estudiante_ids}


def minutos_con_extra(minutos: int | None, tiempo_extra: int | None) -> float | None:
    if not minutos:
        return None
    return minutos * (100 + (tiempo_extra or 0)) / 100


def borrar_ajustes(db: Session, *, docente_id: int | None = None, estudiante_id: int | None = None):
    consulta = db.query(AjusteEstudiante)
    if docente_id is not None:
        consulta = consulta.filter(AjusteEstudiante.docente_id == docente_id)
    if estudiante_id is not None:
        consulta = consulta.filter(AjusteEstudiante.estudiante_id == estudiante_id)
    consulta.delete(synchronize_session=False)


@router.put("/api/clases/{clase_id}/estudiantes/{estudiante_id}/ajustes")
def guardar_ajustes(clase_id: int, estudiante_id: int, datos: Ajustes,
                    usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Docente: fija los ajustes de un estudiante de su clase (para todos sus exámenes)."""
    clase = clase_propia(clase_id, usuario, db)
    en_clase = db.query(ClaseEstudiante.id).filter(
        ClaseEstudiante.clase_id == clase.id, ClaseEstudiante.estudiante_id == estudiante_id
    ).first()
    if not en_clase:
        raise HTTPException(status_code=404, detail="Este estudiante no está en la clase.")

    ajuste = db.query(AjusteEstudiante).filter(
        AjusteEstudiante.docente_id == usuario.id, AjusteEstudiante.estudiante_id == estudiante_id
    ).first()
    nuevos = datos.model_dump()
    if nuevos == SIN_AJUSTES:
        if ajuste is not None:
            db.delete(ajuste)
    else:
        if ajuste is None:
            ajuste = AjusteEstudiante(docente_id=usuario.id, estudiante_id=estudiante_id)
            db.add(ajuste)
        ajuste.tiempo_extra = datos.tiempo_extra
        ajuste.letra_grande = datos.letra_grande
        ajuste.lectura_voz = datos.lectura_voz
        ajuste.fecha_actualizada = ahora_utc()

    # Más tiempo también para el intento que esté respondiendo ahora (nunca se acorta uno en curso)
    examenes = db.query(Cuestionario.id).filter(Cuestionario.usuario_id == usuario.id)
    for inicio in db.query(InicioIntento).filter(
        InicioIntento.estudiante_id == estudiante_id,
        InicioIntento.entregado == False,  # noqa: E712
        InicioIntento.cuestionario_id.in_(examenes),
    ):
        if (inicio.tiempo_extra or 0) < datos.tiempo_extra:
            inicio.tiempo_extra = datos.tiempo_extra
    db.commit()
    return {"ajustes": nuevos}
