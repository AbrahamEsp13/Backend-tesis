import os
import re
import sys
import time
import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Form, Request
from fastapi.middleware.cors import CORSMiddleware
import bcrypt
from typing import Literal
from pydantic import BaseModel, Field
from sqlalchemy import func

load_dotenv()

# Los mensajes del servidor llevan acentos: si la consola no es UTF-8 (p. ej. logs redirigidos
# a un archivo en Windows), un print no debe tumbar la petición.
for flujo in (sys.stdout, sys.stderr):
    if hasattr(flujo, "reconfigure"):
        flujo.reconfigure(errors="replace")

# --- IMPORTACIONES DE BASE DE DATOS ---
from sqlalchemy.orm import Session
from database import Cuestionario, Usuario, Intento, InicioIntento, ahora_utc, get_db

# --- CALIFICACIÓN EN EL SERVIDOR ---
from calificacion import calificar, ocultar_respuestas
import identificadores
from identificadores import normalizar_preguntas, respuestas_a_ids, respuestas_para_mostrar

# --- CLASES (grupos) ---
import clases
import ajustes
import push
import logros
import documentos
import posicion
import limites
import reportes
import valoraciones
import resumen_docente
import practicas
import tutor
import repaso
import guia
import temas_debiles
import notas
import revisiones
import configuracion
import regeneracion
import formatos
import hojas
import versiones
import recuperacion
import respuestas_cortas
import comunidad
import notificaciones
import banco
import variantes
import versiones_impresas

# --- AUTENTICACIÓN (JWT) ---
from auth import crear_token, usuario_actual, docente_actual, exigir_mismo_usuario, cuestionario_propio

# --- RAG: recuperación (rag.py) y generación (generacion.py) ---
from rag import construir_contexto, DocumentoSinTexto, RangoInvalido, TemaNoEncontrado, MAX_TEMA
from generacion import generar_preguntas, agregar_fuentes, RespuestaInvalida, COMPLEJIDAD_PREDETERMINADA, tipos_validos

Complejidad = Literal["basico", "equilibrado", "avanzado"]

# Modelos para recibir datos desde React
class RegistroUsuario(BaseModel):
    nombre: str
    correo: str
    password: str
    rol: Literal["docente", "estudiante"]

class LoginUsuario(BaseModel):
    correo: str
    password: str

class ActualizarCuestionario(BaseModel):
    preguntas_json: list

class Publicacion(BaseModel):
    # None: solo publica. Una lista: además deja el examen asignado exactamente a esas clases.
    clases: list[int] | None = Field(default=None, max_length=200)

class CambioPassword(BaseModel):
    password_actual: str
    password_nueva: str = Field(min_length=8, max_length=128)  # = MIN_PASSWORD

class ConfirmarPassword(BaseModel):
    password: str

class EntregaIntento(BaseModel):
    # { "<índice de pregunta>": "<id de la opción elegida>" } (se acepta el texto de la opción por compatibilidad)
    respuestas: dict[str, str]
    tiempo_segundos: int | None = Field(default=None, ge=0)
    # Opcional, no cambia la calificación: { "<índice>": true = seguro, false = adivinando }
    seguridad: dict[str, bool] = Field(default_factory=dict)
    # Inicio registrado con POST .../inicio (4.1): el servidor mide el tiempo desde ahí
    inicio_id: int | None = None

class Preferencias(BaseModel):
    complejidad_preferida: Complejidad

class PerfilUpdate(BaseModel):
    nombre: str
    biografia: str | None = None
    institucion: str | None = None
    especialidad: str | None = None
    foto_perfil: str | None = None

import avisos_correo
from contextlib import asynccontextmanager

@asynccontextmanager
async def ciclo_de_vida(_app):
    # 4.8: tarea periódica de los avisos por correo (AVISOS_CORREO_MINUTOS=0 la desactiva)
    avisos_correo.iniciar_tarea_periodica()
    yield
    avisos_correo.detener_tarea_periodica()

app = FastAPI(title="API Backend Tesis E-Learning", version="1.0", lifespan=ciclo_de_vida)

# Orígenes del frontend que pueden llamar a la API, separados por comas en CORS_ORIGINS
# (p. ej. "https://quizai.vercel.app,http://localhost:5173"). Sin la variable, solo desarrollo local.
ORIGENES_PERMITIDOS = [
    origen.strip().rstrip("/")
    for origen in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origen.strip()
]

# La autenticación va en el encabezado Authorization (no en cookies): no hacen falta credenciales.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGENES_PERMITIDOS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(clases.router)
app.include_router(ajustes.router)
app.include_router(push.router)
app.include_router(logros.router)
app.include_router(documentos.router)
app.include_router(reportes.router)
app.include_router(valoraciones.router)
app.include_router(resumen_docente.router)
app.include_router(practicas.router)
app.include_router(tutor.router)
app.include_router(repaso.router)
app.include_router(guia.router)
app.include_router(temas_debiles.router)
app.include_router(notas.router)
app.include_router(revisiones.router)
app.include_router(configuracion.router)
app.include_router(regeneracion.router)
app.include_router(formatos.router)
app.include_router(hojas.router)
app.include_router(recuperacion.router)
app.include_router(respuestas_cortas.router)
app.include_router(comunidad.router)
app.include_router(notificaciones.router)
app.include_router(banco.router)
app.include_router(variantes.router)
app.include_router(versiones_impresas.router)

# 4.6: ids estables en las opciones de los exámenes y en las respuestas de los intentos antiguos.
# Es idempotente; si falla, la app arranca igual (los datos sin ids se siguen calificando por texto).
def migrar_identificadores():
    from database import SessionLocal
    db = SessionLocal()
    try:
        cambios = identificadores.migrar(db)
        cambios["reportes"] = reportes.completar_ids(db)
        if any(cambios.values()):
            print(f"[migracion] Ids de opciones y preguntas: {cambios['cuestionarios']} cuestionarios, "
                  f"{cambios['intentos']} intentos, {cambios['reportes']} reportes")
    except Exception as e:
        db.rollback()
        print(f"AVISO: no se pudieron migrar los ids de opciones: {e}")
    finally:
        db.close()

migrar_identificadores()

CREDITOS_DIARIOS = 5

def regenerar_creditos(usuario: Usuario, db: Session):
    """Evaluación perezosa: si el último uso fue antes de hoy, restablece los créditos del día."""
    hoy = datetime.date.today()
    if usuario.fecha_ultimo_uso is None or usuario.fecha_ultimo_uso < hoy:
        usuario.creditos_disponibles = CREDITOS_DIARIOS
        usuario.regeneraciones_usadas = 0
        usuario.fecha_ultimo_uso = hoy
        db.commit()

def usuario_a_dict(usuario: Usuario) -> dict:
    """Datos del usuario que se envían al frontend (nunca incluye password_hash)."""
    return {
        "id": usuario.id,
        "nombre": usuario.nombre,
        "correo": usuario.correo,
        "rol": usuario.rol,
        "creditos_disponibles": usuario.creditos_disponibles,
        "regeneraciones_restantes": regeneracion.regeneraciones_restantes(usuario),
        "foto_perfil": usuario.foto_perfil,
        "biografia": usuario.biografia,
        "institucion": usuario.institucion,
        "especialidad": usuario.especialidad,
        "complejidad_preferida": usuario.complejidad_preferida or COMPLEJIDAD_PREDETERMINADA,
        "correo_notificaciones": usuario.correo_notificaciones is not False,  # 4.8 (None = sí)
    }


# Es "def" y no "async def": FastAPI lo ejecuta en un hilo aparte, así la lectura del PDF,
# los embeddings y la llamada a Gemini (que tardan segundos) no bloquean al resto de usuarios.
def dentro_del_rango(preguntas: list[dict], inicio: int, fin: int, paginas: set[int] | None = None) -> list[dict]:
    """
    Documentos largos 1.3: descarta las preguntas cuya fuente cae fuera de las páginas elegidas.
    El contexto ya sale solo de ese rango; esto es una red de seguridad. Las preguntas sin fuente se quedan
    (no se sabe de dónde salieron, pero solo pudieron salir del contexto).
    Con `paginas` (documento analizado: capítulos o rango) basta con que la fuente EMPIECE en una de ellas:
    los fragmentos de todo el documento pueden terminar en la página siguiente.
    """
    if paginas is not None:
        validas = [p for p in preguntas if "fuente" not in p or p["fuente"].get("pagina") in paginas]
    else:
        validas = [p for p in preguntas if "fuente" not in p
                   or inicio <= p["fuente"].get("pagina", inicio) and p["fuente"].get("pagina_fin", fin) <= fin]
    if len(validas) < len(preguntas):
        print(f"AVISO rango: {len(preguntas) - len(validas)} preguntas descartadas por citar páginas fuera de {inicio} a {fin}")
    return validas


@app.post("/api/generar-cuestionario")
def generar_cuestionario(
    # El PDF, o el id de un documento ya analizado (fase 3, POST /api/documentos): uno de los dos
    archivo: UploadFile | None = File(None),
    documento_id: str | None = Form(None, max_length=64),
    # Fase 3: índices de capítulos del documento analizado, separados por comas
    capitulos: str | None = Form(None, max_length=500),
    num_preguntas: int = Form(5, ge=1, le=15),
    nombre_examen: str = Form(...),
    materia: str = Form(...),
    complejidad: Complejidad = Form(COMPLEJIDAD_PREDETERMINADA),
    # 4.2: tipos de pregunta separados por comas: opcion_multiple, verdadero_falso, respuesta_corta
    tipos: str = Form("opcion_multiple"),
    # Documentos largos (fase 1): solo estas páginas del PDF, ambas incluidas. Cualquiera puede faltar.
    pagina_inicio: int | None = Form(None, ge=1, le=100000),
    pagina_fin: int | None = Form(None, ge=1, le=100000),
    # Fase 2: tema o enfoque (opcional). Sin él, preguntas de todo el documento o del rango.
    tema: str | None = Form(None, max_length=MAX_TEMA),
    usuario: Usuario = Depends(docente_actual),
    db: Session = Depends(get_db)
):
    if pagina_inicio and pagina_fin and pagina_fin < pagina_inicio:
        raise HTTPException(status_code=422, detail="La página final debe ser igual o mayor que la inicial.")
    if (archivo is None) == (not documento_id):
        raise HTTPException(status_code=422, detail="Sube un PDF o elige un documento ya analizado (uno de los dos).")
    if capitulos and not documento_id:
        raise HTTPException(status_code=422, detail="Los capítulos solo se pueden elegir de un documento analizado.")
    if capitulos and (pagina_inicio or pagina_fin):
        raise HTTPException(status_code=422, detail="Elige capítulos o un rango de páginas, no ambos.")

    # --- 1. CRÉDITOS (regeneración perezosa y saldo) ---
    regenerar_creditos(usuario, db)
    if usuario.creditos_disponibles <= 0:
        raise HTTPException(
            status_code=403,
            detail="Has agotado tus créditos de IA. Por favor, espera a la medianoche para que tu saldo se regenere automáticamente."
        )

    # --- 2 y 3. DOCUMENTO Y RECUPERACIÓN (fragmentos por cobertura o por tema) ---
    paginas_elegidas, titulos_capitulos = None, []
    try:
        if documento_id:
            documento = documentos.documento_de(db, documento_id, usuario, listo=True)
            nombre_documento = documento.nombre_archivo
            paginas_elegidas, titulos_capitulos = documentos.paginas_de_seleccion(documento, capitulos, pagina_inicio, pagina_fin)
            recuperado = documentos.contexto_de_documento(db, documento, paginas_elegidas, tema)
        else:
            contenido = documentos.leer_pdf_subido(archivo)  # en memoria, sin archivos temporales
            nombre_documento = archivo.filename
            recuperado = construir_contexto(contenido, pagina_inicio, pagina_fin, tema)
    except HTTPException:
        raise
    except (RangoInvalido, TemaNoEncontrado) as e:
        raise HTTPException(status_code=422, detail=str(e))
    except DocumentoSinTexto as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"ERROR al leer el PDF: {e}")
        raise HTTPException(status_code=400, detail="No se pudo leer el PDF. Verifica que no esté dañado o protegido.")
    print(f"INFO RAG: {recuperado['fragmentos_usados']} de {recuperado['fragmentos_totales']} fragmentos ({recuperado.get('seleccion')}, "
          f"{recuperado.get('fragmentos_ruido', 0)} de ruido descartados; páginas {recuperado['pagina_inicio']} a "
          f"{recuperado['pagina_fin']} de {recuperado['paginas_totales']})")

    # --- 4. GENERACIÓN (Gemini) Y VALIDACIÓN ---
    try:
        preguntas = generar_preguntas(recuperado["contexto"], num_preguntas, complejidad,
                                      tipos=tipos_validos(tipos.split(",")), tema=recuperado.get("tema"))
        preguntas = normalizar_preguntas(agregar_fuentes(preguntas, recuperado.get("fragmentos", [])))
        preguntas = dentro_del_rango(preguntas, recuperado["pagina_inicio"], recuperado["pagina_fin"], paginas_elegidas)
        if not preguntas:
            raise RespuestaInvalida("La IA no generó preguntas sobre las páginas elegidas. Intenta de nuevo.")
        print(f"INFO fuentes: {sum('fuente' in p for p in preguntas)} de {len(preguntas)} preguntas con cita al documento")
    except RespuestaInvalida as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        print(f"ERROR al generar con la IA: {e}")
        raise HTTPException(status_code=502, detail="El servicio de IA no respondió correctamente. Intenta de nuevo en unos minutos.")

    # --- 5. GUARDADO (con reintentos: Neon puede estar "dormido") ---
    max_reintentos = 3
    for intento in range(max_reintentos):
        try:
            nuevo_registro = Cuestionario(
                nombre_examen=nombre_examen,
                nombre_documento=nombre_documento,
                materia=materia,
                preguntas_json=preguntas,
                usuario_id=usuario.id,
                compartido_comunidad=False,
                complejidad=complejidad,
            )
            db.add(nuevo_registro)
            db.commit()
            db.refresh(nuevo_registro)
            break
        except Exception as e:
            db.rollback()
            if intento < max_reintentos - 1:
                print("AVISO: Neon estaba dormido o cortó la conexión. Reintentando en 2 segundos...")
                time.sleep(2)
            else:
                print(f"ERROR crítico en base de datos tras {max_reintentos} intentos: {e}")
                raise HTTPException(status_code=500, detail="Error de conexión con la base de datos.")

    # --- 6. COBRO DEL CRÉDITO (solo si todo salió bien) ---
    usuario.creditos_disponibles -= 1
    usuario.fecha_ultimo_uso = datetime.date.today()
    db.commit()
    return {
        "status": "success",
        "mensaje": "Cuestionario generado correctamente",
        "creditos_disponibles": usuario.creditos_disponibles,
        "preguntas_generadas": len(preguntas),
        "fragmentos_totales": recuperado["fragmentos_totales"],
        "fragmentos_usados": recuperado["fragmentos_usados"],
        "pagina_inicio": recuperado["pagina_inicio"],
        "pagina_fin": recuperado["pagina_fin"],
        "paginas_totales": recuperado["paginas_totales"],
        "tema": recuperado.get("tema"),
        "capitulos": titulos_capitulos,
    }


@app.get("/api/usuarios/{usuario_id}/creditos")
def obtener_creditos(usuario_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Saldo de créditos del día (ya regenerado si cambió la fecha). Solo los propios."""
    exigir_mismo_usuario(usuario_id, usuario)
    regenerar_creditos(usuario, db)
    return {"creditos_disponibles": usuario.creditos_disponibles}

@app.put("/api/usuarios/{usuario_id}/perfil")
def actualizar_perfil(usuario_id: int, datos: PerfilUpdate, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    exigir_mismo_usuario(usuario_id, usuario)

    usuario.nombre = datos.nombre
    usuario.biografia = datos.biografia
    usuario.institucion = datos.institucion
    usuario.especialidad = datos.especialidad
    
    # Solo actualizamos la foto si el frontend envió una nueva
    if datos.foto_perfil:
        usuario.foto_perfil = datos.foto_perfil
        
    db.commit()
    db.refresh(usuario)
    
    # Retornamos el usuario actualizado para que React actualice la sesión
    return {
        "status": "success",
        "usuario": usuario_a_dict(usuario)
    }

MIN_PASSWORD = 8
CORREO_VALIDO = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
CREDENCIALES_INVALIDAS = "Correo o contraseña incorrectos."
HASH_FICTICIO = bcrypt.hashpw(b"contrasena-ficticia", bcrypt.gensalt())

def normalizar_correo(correo: str) -> str:
    return correo.strip().lower()

def buscar_por_correo(correo_normalizado: str, db: Session) -> Usuario | None:
    """Sin distinguir mayúsculas (las cuentas antiguas pudieron guardarse con mayúsculas)."""
    return db.query(Usuario).filter(func.lower(Usuario.correo) == correo_normalizado).first()

def verificar_password(password: str, usuario: Usuario) -> bool:
    return bcrypt.checkpw(password.encode('utf-8'), usuario.password_hash.encode('utf-8'))

def encriptar_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

@app.put("/api/usuarios/{usuario_id}/password")
def cambiar_password(usuario_id: int, datos: CambioPassword, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    exigir_mismo_usuario(usuario_id, usuario)
    if not verificar_password(datos.password_actual, usuario):
        raise HTTPException(status_code=400, detail="La contraseña actual no es correcta.")
    if datos.password_nueva == datos.password_actual:
        raise HTTPException(status_code=400, detail="La nueva contraseña debe ser distinta de la actual.")
    usuario.password_hash = encriptar_password(datos.password_nueva)
    db.commit()
    return {"mensaje": "Contraseña actualizada correctamente."}

@app.delete("/api/usuarios/{usuario_id}")
def eliminar_cuenta(usuario_id: int, datos: ConfirmarPassword, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """
    Borra la cuenta y sus datos, previa confirmación con la contraseña.
    Docente: sus cuestionarios (con sus intentos y asignaciones) y sus clases.
    Estudiante: sus intentos y sus membresías en clases.
    Las copias que otros docentes clonaron de la comunidad son de ellos y se conservan.
    """
    exigir_mismo_usuario(usuario_id, usuario)
    if not verificar_password(datos.password, usuario):
        raise HTTPException(status_code=400, detail="La contraseña no es correcta.")
    try:
        if usuario.rol == "docente":
            ids = [fila.id for fila in db.query(Cuestionario.id).filter(Cuestionario.usuario_id == usuario.id)]
            if ids:
                db.query(Intento).filter(Intento.cuestionario_id.in_(ids)).delete(synchronize_session=False)
                reportes.borrar_reportes(db, cuestionario_ids=ids)
                practicas.borrar_practicas(db, cuestionario_ids=ids)
                tutor.borrar_conversaciones(db, cuestionario_ids=ids)
                repaso.borrar_tarjetas(db, cuestionario_ids=ids)
                notas.borrar_notas(db, cuestionario_ids=ids)
                revisiones.borrar_solicitudes(db, cuestionario_ids=ids)
                configuracion.borrar_inicios(db, cuestionario_ids=ids)
                clases.borrar_asignaciones_de_cuestionarios(ids, db)
                comunidad.borrar_valoraciones(db, cuestionario_ids=ids)
                notificaciones.borrar_notificaciones(db, cuestionario_ids=ids)
                db.query(Cuestionario).filter(Cuestionario.id.in_(ids)).delete(synchronize_session=False)
            clases.borrar_clases_de_docente(usuario.id, db)
            ajustes.borrar_ajustes(db, docente_id=usuario.id)
            formatos.borrar_formatos(db, usuario.id)
            comunidad.borrar_valoraciones(db, docente_id=usuario.id)
        else:
            db.query(Intento).filter(Intento.estudiante_id == usuario.id).delete(synchronize_session=False)
            reportes.borrar_reportes(db, estudiante_id=usuario.id)
            practicas.borrar_practicas(db, estudiante_id=usuario.id)
            tutor.borrar_conversaciones(db, estudiante_id=usuario.id)
            repaso.borrar_tarjetas(db, estudiante_id=usuario.id)
            logros.borrar_dias(db, usuario.id)  # 6.12
            notas.borrar_notas(db, estudiante_id=usuario.id)
            revisiones.borrar_solicitudes(db, estudiante_id=usuario.id)
            configuracion.borrar_inicios(db, estudiante_id=usuario.id)
            clases.borrar_membresias_de_estudiante(usuario.id, db)
            ajustes.borrar_ajustes(db, estudiante_id=usuario.id)
        recuperacion.borrar_restablecimientos(db, usuario.id)
        notificaciones.borrar_notificaciones(db, usuario_id=usuario.id)
        push.borrar_suscripciones(db, usuario.id)  # 6.11
        documentos.borrar_de_usuario(db, usuario.id)  # documentos largos, fase 3
        db.delete(usuario)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"ERROR al eliminar la cuenta {usuario_id}: {e}")
        raise HTTPException(status_code=500, detail="No se pudo eliminar la cuenta. Intenta de nuevo.")
    return {"mensaje": "Cuenta eliminada."}

@app.put("/api/usuarios/{usuario_id}/preferencias")
def guardar_preferencias(usuario_id: int, datos: Preferencias, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Docente: complejidad predeterminada del generador IA."""
    exigir_mismo_usuario(usuario_id, usuario)
    usuario.complejidad_preferida = datos.complejidad_preferida
    db.commit()
    return {"complejidad_preferida": usuario.complejidad_preferida}

@app.get("/api/cuestionarios")
def obtener_historial(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Docente: sus cuestionarios. Estudiante: los publicados en sus clases. (El rol sale del token.)"""
    try:
        if usuario.rol == 'estudiante':
            # El estudiante no recibe la clave ni la justificación: la corrección llega al entregar
            configuracion.entregar_vencidos(db, estudiante_id=usuario.id)
            ahora = ahora_utc()
            visibles = clases.cuestionarios_visibles(usuario.id, db)
            # 6.10: los ajustes que le asignó cada docente (p. ej. tiempo extra para mostrar su tiempo real)
            mis_ajustes = {d: ajustes.ajustes_de(d, usuario.id, db) for d in {c.usuario_id for c, _ in visibles}}
            historial = [
                {**cuestionario_para_estudiante(c), "clases": nombres_clases,
                 # Intentos, cierre y si puede iniciar (4.1)
                 "mi_estado": configuracion.estado_estudiante(c, usuario.id, db, ahora),
                 "mis_ajustes": mis_ajustes[c.usuario_id]}
                for c, nombres_clases in visibles
            ]
        else:
            historial = db.query(Cuestionario).filter(Cuestionario.usuario_id == usuario.id).order_by(Cuestionario.id.desc()).all()
        return {"data": historial}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error al obtener el historial.")

@app.get("/api/cuestionarios/{cuestionario_id}/clases")
def clases_del_cuestionario(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Ids de las clases a las que está asignado el cuestionario (para el diálogo de publicar)."""
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    return {"clases": clases.ids_clases_de_cuestionario(cuestionario.id, db)}

@app.put("/api/cuestionarios/{cuestionario_id}/publicar")
def publicar_cuestionario(cuestionario_id: int, datos: Publicacion | None = None, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Publica el cuestionario y, si se envían `clases`, lo asigna a ellas en la misma operación."""
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    if datos is not None and datos.clases is not None:
        clases.sincronizar_asignaciones(cuestionario, datos.clases, usuario, db)
    cuestionario.publicado = True
    db.commit()
    notificaciones.examen_disponible(db, cuestionario)  # 4.8: aviso a los estudiantes de sus clases
    return {"mensaje": "Cuestionario publicado exitosamente", "clases": clases.ids_clases_de_cuestionario(cuestionario.id, db)}

@app.put("/api/cuestionarios/{cuestionario_id}/despublicar")
def despublicar_cuestionario(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    cuestionario.publicado = False
    db.commit()
    return {"mensaje": "Cuestionario ocultado exitosamente"}

@app.delete("/api/cuestionarios/{cuestionario_id}")
def eliminar_cuestionario(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    db.query(Intento).filter(Intento.cuestionario_id == cuestionario.id).delete()
    reportes.borrar_reportes(db, cuestionario_ids=[cuestionario.id])
    practicas.borrar_practicas(db, cuestionario_ids=[cuestionario.id])
    tutor.borrar_conversaciones(db, cuestionario_ids=[cuestionario.id])
    repaso.borrar_tarjetas(db, cuestionario_ids=[cuestionario.id])
    notas.borrar_notas(db, cuestionario_ids=[cuestionario.id])
    revisiones.borrar_solicitudes(db, cuestionario_ids=[cuestionario.id])
    configuracion.borrar_inicios(db, cuestionario_ids=[cuestionario.id])
    clases.borrar_asignaciones_de_cuestionarios([cuestionario.id], db)
    comunidad.borrar_valoraciones(db, cuestionario_ids=[cuestionario.id])
    notificaciones.borrar_notificaciones(db, cuestionario_ids=[cuestionario.id])
    db.delete(cuestionario)
    db.commit()
    return {"mensaje": "Cuestionario eliminado exitosamente"}

@app.put("/api/cuestionarios/{id}")
def actualizar_cuestionario(id: int, datos: ActualizarCuestionario, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = cuestionario_propio(id, usuario, db)
    # 2.6: las versiones equivalentes se conservan aunque el editor no las envíe (se quitan con su endpoint)
    anteriores = {p.get("id"): p["variantes"] for p in cuestionario.preguntas_json or []
                  if isinstance(p, dict) and p.get("id") and p.get("variantes")}
    nuevas = [p if not isinstance(p, dict) or "variantes" in p or p.get("id") not in anteriores
              else {**p, "variantes": anteriores[p["id"]]} for p in datos.preguntas_json]
    # Conserva los ids de las opciones y recalcula id_correcta (4.6)
    cuestionario.preguntas_json = normalizar_preguntas(nuevas)
    # Los reportes siguen a su pregunta (por id); los de preguntas borradas o regeneradas se eliminan
    reportes.sincronizar_reportes(db, cuestionario)
    db.commit()
    # Se devuelven las preguntas con sus ids: el editor las adopta para que un segundo guardado no los cambie
    return {"mensaje": "Cuestionario actualizado correctamente", "preguntas_json": cuestionario.preguntas_json}


# ==========================================================
# INTENTOS DE LOS ESTUDIANTES (calificados en el servidor)
# ==========================================================

def cuestionario_para_estudiante(cuestionario: Cuestionario) -> dict:
    return {
        "id": cuestionario.id,
        "nombre_examen": cuestionario.nombre_examen,
        "nombre_documento": cuestionario.nombre_documento,
        "materia": cuestionario.materia,
        "publicado": cuestionario.publicado,
        "fecha_creacion": cuestionario.fecha_creacion,
        "preguntas_json": ocultar_respuestas(cuestionario.preguntas_json or []),
        "configuracion": configuracion.configuracion_a_dict(cuestionario),
    }

def ocultar_variantes(preguntas: list) -> list:
    """Las versiones equivalentes que no le tocaron no son para el estudiante (2.6)."""
    return [{k: v for k, v in p.items() if k != "variantes"} for p in preguntas or []]

def preguntas_con_ids(cuestionario: Cuestionario, db: Session) -> list:
    """Las preguntas del examen; si alguna no tiene ids (datos antiguos), se los asigna y guarda."""
    preguntas = cuestionario.preguntas_json or []
    if not identificadores.tiene_ids(preguntas):
        cuestionario.preguntas_json = preguntas = normalizar_preguntas(preguntas)
        db.commit()
    return preguntas

def intento_a_dict(intento: Intento, preguntas: list, con_correccion: bool = True) -> dict:
    """
    Las respuestas se guardan como ids de opción; aquí se traducen al índice y al texto ACTUALES de
    cada pregunta (el frontend compara textos). Así, editar una opción o borrar una pregunta después
    de las entregas no descuadra los intentos anteriores.
    con_correccion=False (respuestas ocultas, 4.1): de las respuestas cortas solo va lo que escribió.
    """
    respuestas, seguridad = respuestas_para_mostrar(preguntas, intento.respuestas, intento.seguridad, intento.respuestas_cortas)
    cortas = identificadores.cortas_actuales(preguntas, intento.respuestas_cortas)
    ajustes = identificadores.cortas_actuales(preguntas, intento.ajustes)  # 6.8: revisiones aceptadas
    return {
        "id": intento.id,
        "cuestionario_id": intento.cuestionario_id,
        "estudiante_id": intento.estudiante_id,
        "respuestas": respuestas,
        "puntos_obtenidos": intento.puntos_obtenidos,
        "puntos_totales": intento.puntos_totales,
        "calificacion": intento.calificacion,
        "tiempo_segundos": intento.tiempo_segundos,
        "fecha": intento.fecha,
        "seguridad": seguridad,
        "fuera_de_tiempo": bool(intento.fuera_de_tiempo),
        "entrega_automatica": bool(intento.entrega_automatica),
        "en_papel": bool(intento.en_papel),
        # 4.2: { "<índice>": {texto, puntaje, comentario, estado} } de las respuestas cortas
        "respuestas_cortas": cortas if con_correccion else respuestas_cortas.sin_correccion(cortas),
        # 6.8: { "<índice>": {puntaje} } de las revisiones que aceptó el docente (las preguntas de opción)
        "ajustes": {k: {"puntaje": v.get("puntaje")} for k, v in ajustes.items()} if con_correccion else {},
        # 2.6: orden en que vio preguntas y opciones (None = el original), ajustado a las preguntas actuales
        "orden": versiones.normalizar_orden(intento.orden, preguntas) if intento.orden else None,
    }

@app.post("/api/cuestionarios/{cuestionario_id}/intentos")
def entregar_intento(cuestionario_id: int, datos: EntregaIntento, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """El estudiante entrega sus respuestas; el servidor califica, guarda el intento y devuelve la corrección."""
    if usuario.rol != "estudiante":
        raise HTTPException(status_code=403, detail="Solo los estudiantes pueden entregar evaluaciones.")
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == cuestionario_id).first()
    if cuestionario is None or not cuestionario.publicado or not clases.estudiante_puede_ver(usuario.id, cuestionario.id, db):
        raise HTTPException(status_code=404, detail="Esta evaluación ya no está disponible.")

    # Inicio registrado (4.1): obligatorio con tiempo límite o intentos máximos
    ahora = ahora_utc()
    inicio = None
    if datos.inicio_id is not None:
        inicio = db.query(InicioIntento).filter(InicioIntento.id == datos.inicio_id).first()
        if inicio is None or inicio.estudiante_id != usuario.id or inicio.cuestionario_id != cuestionario.id:
            raise HTTPException(status_code=400, detail="No se encontró el inicio de esta evaluación. Vuelve a iniciarla.")
        if inicio.entregado:
            raise HTTPException(status_code=409, detail="Este intento ya se entregó.")
    elif configuracion.requiere_inicio(cuestionario):
        raise HTTPException(status_code=400, detail="Esta evaluación tiene tiempo o intentos limitados: vuelve a iniciarla.")
    tiempo_servidor, fuera_de_tiempo = configuracion.evaluar_entrega(cuestionario, inicio, ahora)

    # 2.6: con las versiones equivalentes que le tocaron en este intento (las mismas posiciones e ids)
    preguntas = versiones.preguntas_efectivas(preguntas_con_ids(cuestionario, db), inicio.orden if inicio else None)
    # Solo se guardan respuestas a preguntas que existen, como ids de opción
    respuestas = respuestas_a_ids(preguntas, datos.respuestas)
    # La seguridad solo cuenta en preguntas respondidas
    seguridad = {k: v for k, v in datos.seguridad.items() if k in respuestas}
    # 4.2: las respuestas cortas se califican con la IA (una sola llamada por entrega)
    cortas = respuestas_cortas.corregir(preguntas, respuestas)
    resultado = calificar(preguntas, respuestas, cortas)

    intento = Intento(
        cuestionario_id=cuestionario.id,
        estudiante_id=usuario.id,
        respuestas=respuestas,
        puntos_obtenidos=resultado["puntos_obtenidos"],
        puntos_totales=resultado["puntos_totales"],
        calificacion=resultado["calificacion"],
        # Medido en el servidor cuando hay inicio; si no, el que informa el navegador
        tiempo_segundos=tiempo_servidor if tiempo_servidor is not None else datos.tiempo_segundos,
        seguridad=seguridad,
        respuestas_cortas=cortas,
        inicio_id=inicio.id if inicio else None,
        orden=inicio.orden if inicio else None,  # 2.6: la revisión lo muestra en el orden en que lo vio
        fuera_de_tiempo=fuera_de_tiempo,
    )
    if inicio is not None:
        inicio.entregado = True
    notificaciones.entrega_nueva(db, cuestionario, usuario.id)  # 4.8: aviso al docente
    try:
        db.add(intento)
        db.commit()
        db.refresh(intento)
    except Exception as e:
        db.rollback()
        print(f"ERROR al guardar el intento: {e}")
        raise HTTPException(status_code=500, detail="No se pudo guardar tu evaluación. Intenta entregarla de nuevo.")
    notificaciones.marcar_leidas_examen(db, usuario.id, cuestionario.id, notificaciones.TIPOS_ESTUDIANTE)

    visibles = configuracion.respuestas_visibles(cuestionario, ahora)
    return {
        "intento": intento_a_dict(intento, preguntas, con_correccion=visibles),
        # Si el docente no muestra las respuestas (todavía), solo va la calificación
        "respuestas_visibles": visibles,
        "respuestas_correctas": resultado["respuestas_correctas"] if visibles else None,
        "justificaciones": resultado["justificaciones"] if visibles else None,
        "fuentes": resultado["fuentes"] if visibles else None,
        "configuracion": configuracion.configuracion_a_dict(cuestionario),
    }

# Va antes de /api/intentos/{intento_id} para que "mios" no se interprete como un id.
@app.get("/api/intentos/mios")
def mis_intentos(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Estudiante: sus intentos (más reciente primero), con el nombre y la materia del examen."""
    if usuario.rol != "estudiante":
        raise HTTPException(status_code=403, detail="Esta sección es solo para estudiantes.")
    configuracion.entregar_vencidos(db, estudiante_id=usuario.id)
    filas = db.query(Intento, Cuestionario) \
        .join(Cuestionario, Cuestionario.id == Intento.cuestionario_id) \
        .filter(Intento.estudiante_id == usuario.id) \
        .order_by(Intento.fecha.desc(), Intento.id.desc()).all()
    return {"data": [
        {**intento_a_dict(intento, cuestionario.preguntas_json or [],
                          con_correccion=configuracion.respuestas_visibles(cuestionario, ahora_utc())),
         "nombre_examen": cuestionario.nombre_examen or cuestionario.nombre_documento, "materia": cuestionario.materia}
        for intento, cuestionario in filas
    ]}

@app.get("/api/intentos/{intento_id}")
def revisar_intento(intento_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """
    Revisión de un intento ya entregado: respuestas elegidas, clave y retroalimentación.
    Lo pueden ver el estudiante que lo hizo y el docente dueño del examen.
    """
    intento = db.query(Intento).filter(Intento.id == intento_id).first()
    cuestionario = intento and db.query(Cuestionario).filter(Cuestionario.id == intento.cuestionario_id).first()
    if intento is None or cuestionario is None:
        raise HTTPException(status_code=404, detail="Intento no encontrado.")
    if usuario.id not in (intento.estudiante_id, cuestionario.usuario_id):
        raise HTTPException(status_code=403, detail="No puedes ver este intento.")
    es_docente = usuario.id == cuestionario.usuario_id
    visibles = es_docente or configuracion.respuestas_visibles(cuestionario, ahora_utc())
    # 2.6: las preguntas como las vio el estudiante (con sus versiones equivalentes)
    preguntas = versiones.preguntas_efectivas(cuestionario.preguntas_json or [], intento.orden)
    if es_docente:
        preguntas_mostradas = [{k: v for k, v in p.items() if k != "variantes"} for p in preguntas]
    elif visibles:
        preguntas_mostradas = valoraciones.sin_valoraciones(ocultar_variantes(preguntas))
    else:
        preguntas_mostradas = ocultar_respuestas(preguntas)
    return {
        "intento": intento_a_dict(intento, preguntas, con_correccion=visibles),
        "examen": {
            "id": cuestionario.id,
            "nombre_examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
            "materia": cuestionario.materia,
            # La valoración del docente (calidad del generador) no es para el estudiante; la clave,
            # solo si el docente muestra las respuestas (4.1)
            "preguntas_json": preguntas_mostradas,
            "configuracion": configuracion.configuracion_a_dict(cuestionario),
        },
        "respuestas_visibles": visibles,
        # Preguntas de este examen que el estudiante del intento ya reportó
        "preguntas_reportadas": reportes.preguntas_reportadas(intento.estudiante_id, cuestionario.id, db),
        # 6.13: su posición anónima en el grupo (solo el estudiante; None si el docente no la activó)
        "posicion": None if es_docente else posicion.posicion(cuestionario, intento.estudiante_id, db, ahora_utc()),
    }

@app.get("/api/cuestionarios/{cuestionario_id}/intentos")
def listar_intentos(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """
    Docente: todos los intentos de uno de sus cuestionarios, con el nombre del estudiante.
    `clases` son las clases a las que está asignado; cada intento trae `clase_ids`, las de esas
    clases en las que el estudiante está inscrito hoy (para filtrar por clase).
    """
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    configuracion.entregar_vencidos(db, cuestionario_ids=[cuestionario.id])
    # 4.8: al ver los resultados, el aviso de entregas nuevas de este examen ya cumplió
    notificaciones.marcar_leidas_examen(db, usuario.id, cuestionario.id, ("entregas",))  # las de revisiones, al abrirlas (6.8)
    filas = db.query(Intento, Usuario.nombre, Usuario.correo) \
        .join(Usuario, Intento.estudiante_id == Usuario.id) \
        .filter(Intento.cuestionario_id == cuestionario.id) \
        .order_by(Intento.fecha.desc(), Intento.id.desc()).all()
    clases_asignadas, clases_por_estudiante = clases.clases_de_cuestionario(cuestionario.id, db)
    return {
        "data": [
            {
                **intento_a_dict(intento, cuestionario.preguntas_json or []),
                "nombre_estudiante": nombre,
                "correo_estudiante": correo,
                "clase_ids": clases_por_estudiante.get(intento.estudiante_id, []),
            }
            for intento, nombre, correo in filas
        ],
        "clases": clases_asignadas,
        "reportes": reportes.reportes_de_cuestionario(cuestionario.id, db),
        # Prácticas adaptativas terminadas por estudiante: el docente solo ve el conteo
        "practicas": practicas.practicas_terminadas_por_estudiante(cuestionario.id, db),
    }


# ==========================================
# RUTAS DE AUTENTICACIÓN (LOGIN Y REGISTRO)
# ==========================================

@app.get("/api/salud")
def salud():
    """Responde en cuanto el servidor está encendido (sin tocar la base). El frontend lo llama al abrir
    el inicio de sesión para "despertar" el servidor del hosting mientras el usuario escribe."""
    return {"ok": True}

@app.post("/api/auth/register")
def registrar_usuario(datos: RegistroUsuario, request: Request, db: Session = Depends(get_db)):
    # Cada intento cuenta (también los rechazados: así no sirve para averiguar qué correos existen)
    por_ip = [(limites.REGISTRO_IP, limites.ip_cliente(request))]
    limites.exigir(db, por_ip)
    limites.anotar(db, por_ip)
    nombre = datos.nombre.strip()
    correo = normalizar_correo(datos.correo)
    if not nombre:
        raise HTTPException(status_code=400, detail="Escribe tu nombre.")
    if not CORREO_VALIDO.fullmatch(correo):
        raise HTTPException(status_code=400, detail="Escribe un correo electrónico válido.")
    if len(datos.password) < MIN_PASSWORD:
        raise HTTPException(status_code=400, detail=f"La contraseña debe tener al menos {MIN_PASSWORD} caracteres.")
    if buscar_por_correo(correo, db):
        raise HTTPException(status_code=400, detail="El correo ya está registrado")

    nuevo_usuario = Usuario(
        nombre=nombre,
        correo=correo,
        password_hash=encriptar_password(datos.password),
        rol=datos.rol
    )
    db.add(nuevo_usuario)
    db.commit()
    db.refresh(nuevo_usuario)
    
    return {"mensaje": "Usuario registrado exitosamente", "rol": nuevo_usuario.rol}

@app.post("/api/auth/login")
def iniciar_sesion(datos: LoginUsuario, request: Request, db: Session = Depends(get_db)):
    correo = normalizar_correo(datos.correo)
    ip = limites.ip_cliente(request)
    # Límite de intentos fallidos: por cuenta en esta IP, por cuenta y por IP. Se revisa antes de
    # comprobar la contraseña y vale igual para correos que no existen (no revela cuáles hay).
    fallos = [(limites.LOGIN_CUENTA_IP, f"{correo}|{ip}"), (limites.LOGIN_CUENTA, correo), (limites.LOGIN_IP, ip)]
    limites.exigir(db, fallos)
    usuario = buscar_por_correo(correo, db)
    # Mismo mensaje (y un bcrypt de igual costo) exista o no el correo: así la respuesta
    # no revela qué correos están registrados.
    if usuario is None:
        bcrypt.checkpw(datos.password.encode('utf-8'), HASH_FICTICIO)
        limites.anotar(db, fallos)
        raise HTTPException(status_code=401, detail=CREDENCIALES_INVALIDAS)
    if not verificar_password(datos.password, usuario):
        limites.anotar(db, fallos)
        raise HTTPException(status_code=401, detail=CREDENCIALES_INVALIDAS)
    limites.limpiar(db, limites.LOGIN_CUENTA_IP, f"{correo}|{ip}")

    regenerar_creditos(usuario, db)
    return {
        "mensaje": "Login exitoso",
        "token": crear_token(usuario),
        "usuario": usuario_a_dict(usuario)
    }