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
- 5.7: el docente puede imprimir solo algunas preguntas y en otro orden (`seleccion`: ids de pregunta en el
  orden impreso). Entonces la A es esa selección (`orden_a`, un orden `parcial`), las demás versiones barajan
  solo esas preguntas y la foto se lee y se califica con ellas (las que no se imprimieron no cuentan).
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
    # 5.7: ids de las preguntas a imprimir, en su orden; None = todas en el orden del examen
    seleccion: list[str] | None = Field(default=None, max_length=500)


def ordenes_de(cuestionario: Cuestionario) -> dict:
    guardadas = cuestionario.versiones_impresas or {}
    ordenes = guardadas.get("ordenes") if isinstance(guardadas, dict) else None
    return ordenes if isinstance(ordenes, dict) else {}


def _guardadas(cuestionario: Cuestionario) -> dict:
    return cuestionario.versiones_impresas if isinstance(cuestionario.versiones_impresas, dict) else {}


def letras_de(cuestionario: Cuestionario) -> list[str]:
    return ["A"] + [letra for letra in versiones.LETRAS_IMPRESAS[1:] if letra in ordenes_de(cuestionario)]


def orden_de_version(cuestionario: Cuestionario, letra: str) -> dict | None:
    """El orden de la versión (en la A, None = el original, o la selección). KeyError si no existe."""
    if letra == "A":
        orden_a = _guardadas(cuestionario).get("orden_a")
        return orden_a if isinstance(orden_a, dict) else None
    ordenes = ordenes_de(cuestionario)
    if letra not in ordenes:
        raise KeyError(letra)
    return ordenes[letra]


def preguntas_de_version(cuestionario: Cuestionario, preguntas: list, letra: str) -> list:
    """Las preguntas como se imprimen en esa versión: en su orden, con la clave y su `indice_original`."""
    return versiones.preguntas_en_orden(preguntas, orden_de_version(cuestionario, letra), con_clave=True)


def indices_de_seleccion(preguntas: list, seleccion: list[str] | None) -> list[int] | None:
    """
    Índices de las preguntas elegidas en el orden pedido. None si son todas en el orden del examen.
    HTTPException si la lista está vacía, repite o trae ids que no son del examen.
    """
    if seleccion is None:
        return None
    posiciones = {p.get("id"): i for i, p in enumerate(preguntas) if p.get("id")}
    if not seleccion:
        raise HTTPException(status_code=400, detail="Elige al menos una pregunta para imprimir.")
    if len(set(seleccion)) != len(seleccion):
        raise HTTPException(status_code=400, detail="La selección repite una pregunta.")
    faltantes = [i for i in seleccion if i not in posiciones]
    if faltantes:
        raise HTTPException(status_code=400, detail="Una de las preguntas elegidas ya no está en el examen. Vuelve a abrir Imprimir.")
    indices = [posiciones[i] for i in seleccion]
    return None if indices == list(range(len(preguntas))) else indices


def estado(cuestionario: Cuestionario, preguntas: list) -> dict:
    guardadas = _guardadas(cuestionario)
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
    seleccion = indices_de_seleccion(preguntas, datos.seleccion)
    configuracion = {**datos.model_dump(), "seleccion": [preguntas[i]["id"] for i in seleccion] if seleccion is not None else None}
    if datos.cantidad == 1:
        # Sin versiones: solo se guarda la selección, si la hay
        cuestionario.versiones_impresas = None if seleccion is None else {
            "configuracion": configuracion,
            "ordenes": {},
            "orden_a": versiones.orden_de_seleccion(preguntas, seleccion),
            "fecha": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
    else:
        elegidas = [preguntas[i] for i in seleccion] if seleccion is not None else preguntas
        con_equivalentes = datos.equivalentes and any(versiones.variantes_validas(p) for p in elegidas)
        if not (datos.barajar_preguntas or datos.barajar_opciones or con_equivalentes):
            detalle = ("El examen no tiene preguntas equivalentes vigentes: genéralas en Configurar o elige cambiar el orden."
                       if datos.equivalentes else "Elige qué cambia entre versiones: el orden de las preguntas, el de las opciones o ambos.")
            raise HTTPException(status_code=400, detail=detalle)
        cuestionario.versiones_impresas = {
            "configuracion": configuracion,
            "ordenes": versiones.generar_versiones_impresas(preguntas, datos.cantidad, datos.barajar_preguntas,
                                                            datos.barajar_opciones, con_equivalentes, seleccion=seleccion),
            "orden_a": versiones.orden_de_seleccion(preguntas, seleccion),
            "fecha": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
    db.commit()
    return estado(cuestionario, preguntas)
