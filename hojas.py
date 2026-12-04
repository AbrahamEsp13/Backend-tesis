"""4.10 Calificar con foto: endpoints.

Flujo del docente (desde Resultados de un examen):
  1. GET  .../hojas/estudiantes  -> los estudiantes inscritos en las clases a las que está asignado.
  2. POST .../hojas/leer         -> sube la foto; devuelve lo leído y una imagen de control. No guarda nada.
  3. Revisa y corrige lo leído, elige al estudiante.
  4. POST .../hojas/registrar    -> crea el intento (marcado `en_papel`) calificado con la clave actual.

5.13: la hoja trae el número de lista que rellenó el alumno; el frontend elige solo al estudiante con ese
número en la clase (el docente lo confirma). Con la hoja impresa antes de 5.13 no hay número.

Solo estudiantes con cuenta e inscritos (el intento aparece en sus resultados, con retroalimentación).
Un intento en papel cuenta como un intento más (también para los intentos máximos en línea).
"""
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

import clases
import versiones
import versiones_impresas
from auth import docente_actual, cuestionario_propio
from calificacion import calificar, es_respuesta_corta
from generacion import redondear_puntaje
from database import Clase, ClaseCuestionario, ClaseEstudiante, Intento, Usuario, get_db
from lectura_hojas import HojaIlegible, disposicion, leer_hoja

router = APIRouter(prefix="/api/cuestionarios/{cuestionario_id}/hojas", tags=["hojas"])

MAX_FOTO = 15 * 1024 * 1024  # 15 MB


class Registro(BaseModel):
    estudiante_id: int
    # 2.6: versión impresa de la hoja; las claves de abajo son las posiciones de ESA versión (en la A, las originales)
    version: str = "A"
    # { "<número de pregunta en la hoja - 1>": índice de la opción en la hoja, o None si la dejó en blanco }
    respuestas: dict[str, int | None] = Field(default_factory=dict)
    # 4.2: respuestas cortas (escritas en el cuadernillo) calificadas por el docente: 0, 0.5 o 1
    cortas: dict[str, float] = Field(default_factory=dict)


def opciones_por_pregunta(preguntas: list) -> list[int]:
    return [len(p.get("opciones") or []) for p in preguntas]


@router.get("/estudiantes")
def estudiantes(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    filas = db.query(Usuario.id, Usuario.nombre, Usuario.correo, Clase.nombre, ClaseEstudiante.numero_lista) \
        .join(ClaseEstudiante, ClaseEstudiante.estudiante_id == Usuario.id) \
        .join(Clase, Clase.id == ClaseEstudiante.clase_id) \
        .join(ClaseCuestionario, ClaseCuestionario.clase_id == Clase.id) \
        .filter(ClaseCuestionario.cuestionario_id == cuestionario.id) \
        .order_by(Usuario.nombre).all()
    en_papel = dict(db.query(Intento.estudiante_id, func.count(Intento.id)).filter(
        Intento.cuestionario_id == cuestionario.id, Intento.en_papel == True  # noqa: E712
    ).group_by(Intento.estudiante_id).all())
    por_id: dict[int, dict] = {}
    for estudiante_id, nombre, correo, clase, numero in filas:
        registro = por_id.setdefault(estudiante_id, {
            "id": estudiante_id, "nombre": nombre, "correo": correo, "clases": [], "numeros": [],
            "intentos_en_papel": en_papel.get(estudiante_id, 0),
        })
        if clase not in registro["clases"]:
            registro["clases"].append(clase)
            registro["numeros"].append({"clase": clase, "numero": numero})  # 5.13: su número de lista en esa clase
    return {
        "estudiantes": list(por_id.values()),
        "versiones": versiones_impresas.letras_de(cuestionario),  # 2.6
        # 5.7: con la selección impresa, si la hay (la A)
        "se_puede_leer": disposicion(opciones_por_pregunta(
            versiones_impresas.preguntas_de_version(cuestionario, cuestionario.preguntas_json or [], "A"))) is not None,
    }


# "def": el procesamiento de la imagen ocupa la CPU un momento; FastAPI lo corre en otro hilo.
@router.post("/leer")
def leer(cuestionario_id: int, foto: UploadFile = File(...), version: str | None = Form(None),
         usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    from main import preguntas_con_ids  # aquí: main importa este módulo
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    contenido = foto.file.read(MAX_FOTO + 1)
    if len(contenido) > MAX_FOTO:
        raise HTTPException(status_code=413, detail="La foto supera los 15 MB.")
    preguntas = preguntas_con_ids(cuestionario, db)
    # 2.6: las preguntas como se imprimieron en cada versión (la A es el original)
    por_version = {letra: versiones_impresas.preguntas_de_version(cuestionario, preguntas, letra)
                   for letra in versiones_impresas.letras_de(cuestionario)}
    if version is not None and version not in por_version:
        raise HTTPException(status_code=400, detail=f"Este examen no tiene la versión {version}.")
    try:
        resultado = leer_hoja(contenido, opciones_por_pregunta(por_version["A"]),
                              versiones={letra: opciones_por_pregunta(ps) for letra, ps in por_version.items()}, version=version)
    except HojaIlegible as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        print(f"ERROR al leer la hoja: {e}")
        raise HTTPException(status_code=422, detail="No se pudo procesar la foto. Intenta con otra.")

    impresas = por_version[resultado["version"]]
    # `pregunta` es la posición en la hoja (en la A, el índice original); `indice_original`, la del examen
    lectura = [
        {**r, "pregunta": i, "indice_original": impresas[i]["indice_original"],
         "opcion": impresas[i]["opciones"][r["indice"]] if r["indice"] is not None else None}
        for i, r in enumerate(resultado["lectura"])
    ]
    revisar = sum(r["estado"] != "ok" for r in lectura)
    print(f"INFO hoja leída: versión {resultado['version']}, {len(lectura)} preguntas, {revisar} por revisar")
    return {
        "lectura": lectura, "vista": resultado["vista"], "por_revisar": revisar,
        "version": resultado["version"],
        # True si la versión no se leyó de la hoja (sin marca, borrosa o la eligió el docente)
        "version_sin_leer": len(por_version) > 1 and resultado["version_leida"] != resultado["version"],
        # 5.13: {numero, estado, rellenos} o None si la hoja es de antes (sin número de lista)
        "numero_lista": resultado["numero_lista"],
        "preguntas_json": impresas,
    }


@router.post("/registrar")
def registrar(cuestionario_id: int, datos: Registro, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    from main import intento_a_dict, preguntas_con_ids  # aquí: main importa este módulo
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    estudiante = db.query(Usuario).filter(Usuario.id == datos.estudiante_id, Usuario.rol == "estudiante").first()
    if estudiante is None or not clases.estudiante_puede_ver(estudiante.id, cuestionario.id, db):
        raise HTTPException(status_code=400, detail="Ese estudiante no está inscrito en una clase con este examen.")

    preguntas = preguntas_con_ids(cuestionario, db)
    try:
        orden = versiones_impresas.orden_de_version(cuestionario, datos.version)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"Este examen no tiene la versión {datos.version}.")
    # 2.6: posiciones de la hoja -> índices originales; las opciones, por id (con su orden y sus equivalentes)
    impresas = versiones.preguntas_en_orden(preguntas, orden, con_clave=True)
    respuestas = {}
    for clave, indice in datos.respuestas.items():
        if indice is None or not clave.isdigit() or int(clave) >= len(impresas):
            continue
        ids = impresas[int(clave)].get("ids_opciones") or []
        if not 0 <= indice < len(ids):
            raise HTTPException(status_code=400, detail=f"La pregunta {int(clave) + 1} no tiene la opción {indice + 1}.")
        respuestas[str(impresas[int(clave)]["indice_original"])] = ids[indice]
    cortas = {
        str(pregunta["indice_original"]): {"texto": "", "puntaje": redondear_puntaje(datos.cortas.get(str(posicion), 0)), "comentario": "",
                                           "estado": "docente", "pregunta_id": pregunta.get("id")}
        for posicion, pregunta in enumerate(impresas) if es_respuesta_corta(pregunta)
    }
    presentadas = versiones.presentadas(orden, preguntas)  # 5.7: solo las impresas, si fue una selección
    preguntas = versiones.preguntas_efectivas(preguntas, orden)  # con sus preguntas equivalentes
    resultado = calificar(preguntas, respuestas, cortas, presentadas)
    intento = Intento(
        cuestionario_id=cuestionario.id,
        estudiante_id=estudiante.id,
        respuestas=respuestas,
        puntos_obtenidos=resultado["puntos_obtenidos"],
        puntos_totales=resultado["puntos_totales"],
        calificacion=resultado["calificacion"],
        tiempo_segundos=None,
        seguridad={},
        respuestas_cortas=cortas,
        en_papel=True,
        orden=orden,  # la revisión la muestra como se imprimió
    )
    db.add(intento)
    db.commit()
    db.refresh(intento)
    return {"intento": intento_a_dict(intento, preguntas), "nombre_estudiante": estudiante.nombre}
