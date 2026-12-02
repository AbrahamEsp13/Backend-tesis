"""2.6 Versiones A/B impresas: el mismo examen en papel con otro orden de preguntas y opciones y, si el
docente lo pide, con las preguntas equivalentes (variantes.py).

- La versión A es siempre el examen original: las hojas impresas antes de crear versiones siguen valiendo.
- Las demás (B, C, D) se guardan en `Cuestionario.versiones_impresas` = {"configuracion": {...},
  "ordenes": {"B": orden, ...}, "fecha"}. Cada orden tiene la misma forma que el de un intento en línea
  (versiones.py): así la calificación, las estadísticas y la revisión funcionan igual.
- Se guardan (no se calculan con una semilla) para que reimprimir dé las mismas versiones y la foto de una
  hoja impresa hace semanas se califique con su versión. Crear versiones nuevas reemplaza las anteriores.
- La hoja de respuestas lleva una fila "Versión" con el círculo de su letra ya relleno; el lector la reconoce
  (lectura_hojas.py) y hojas.py califica con esa versión.
"""
import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import versiones
from auth import cuestionario_propio, docente_actual
from database import Cuestionario, Usuario, get_db

router = APIRouter(prefix="/api/cuestionarios/{cuestionario_id}/versiones-impresas", tags=["versiones impresas"])


class SolicitudVersiones(BaseModel):
    cantidad: int = Field(ge=1, le=len(versiones.LETRAS_IMPRESAS))  # 1 = solo el original (quita las versiones)
    barajar_preguntas: bool = True
    barajar_opciones: bool = True
    equivalentes: bool = False


def ordenes_de(cuestionario: Cuestionario) -> dict:
    guardadas = cuestionario.versiones_impresas or {}
    ordenes = guardadas.get("ordenes") if isinstance(guardadas, dict) else None
    return ordenes if isinstance(ordenes, dict) else {}


def letras_de(cuestionario: Cuestionario) -> list[str]:
    return ["A"] + [letra for letra in versiones.LETRAS_IMPRESAS[1:] if letra in ordenes_de(cuestionario)]


def orden_de_version(cuestionario: Cuestionario, letra: str) -> dict | None:
    """El orden de la versión (None para A, el original). KeyError si el examen no tiene esa versión."""
    if letra == "A":
        return None
    ordenes = ordenes_de(cuestionario)
    if letra not in ordenes:
        raise KeyError(letra)
    return ordenes[letra]


def preguntas_de_version(cuestionario: Cuestionario, preguntas: list, letra: str) -> list:
    """Las preguntas como se imprimen en esa versión: en su orden, con la clave y su `indice_original`."""
    return versiones.preguntas_en_orden(preguntas, orden_de_version(cuestionario, letra), con_clave=True)


def estado(cuestionario: Cuestionario, preguntas: list) -> dict:
    guardadas = cuestionario.versiones_impresas if isinstance(cuestionario.versiones_impresas, dict) else {}
    return {
        "configuracion": guardadas.get("configuracion"),
        "fecha": guardadas.get("fecha"),
        "versiones": [{"letra": letra, "preguntas_json": preguntas_de_version(cuestionario, preguntas, letra)}
                      for letra in letras_de(cuestionario)],
    }


@router.get("")
def obtener(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    from main import preguntas_con_ids  # aquí: main importa este módulo
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    return estado(cuestionario, preguntas_con_ids(cuestionario, db))


@router.put("")
def crear(cuestionario_id: int, datos: SolicitudVersiones, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    from main import preguntas_con_ids
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    preguntas = preguntas_con_ids(cuestionario, db)
    if datos.cantidad == 1:
        cuestionario.versiones_impresas = None
    else:
        con_equivalentes = datos.equivalentes and any(versiones.variantes_validas(p) for p in preguntas)
        if not (datos.barajar_preguntas or datos.barajar_opciones or con_equivalentes):
            detalle = ("El examen no tiene preguntas equivalentes vigentes: genéralas en Configurar o elige cambiar el orden."
                       if datos.equivalentes else "Elige qué cambia entre versiones: el orden de las preguntas, el de las opciones o ambos.")
            raise HTTPException(status_code=400, detail=detalle)
        cuestionario.versiones_impresas = {
            "configuracion": datos.model_dump(),
            "ordenes": versiones.generar_versiones_impresas(preguntas, datos.cantidad, datos.barajar_preguntas,
                                                            datos.barajar_opciones, con_equivalentes),
            "fecha": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
    db.commit()
    return estado(cuestionario, preguntas)
