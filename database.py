import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text, Column, Integer, String, JSON, DateTime, Boolean, Date, Float, Text, UniqueConstraint, Index, LargeBinary
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime

# 1. Cargar la URL de tu archivo .env
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("No se encontró DATABASE_URL en el archivo .env")

# SQLAlchemy 2.1+ usa 'psycopg' (v3) por defecto para 'postgresql://'.
# Forzamos 'psycopg2', que es el driver instalado en requirements.txt.
for prefijo in ("postgresql://", "postgres://"):
    if DATABASE_URL.startswith(prefijo):
        DATABASE_URL = "postgresql+psycopg2://" + DATABASE_URL[len(prefijo):]
        break

# 2. Configurar el motor de conexión
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def ahora_utc() -> datetime.datetime:
    """Fecha y hora UTC sin zona (como guardaba datetime.utcnow, que está obsoleto)."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

def get_db():
    """Dependencia de FastAPI: una sesión de BD por petición."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# 3. Definir la Tabla Entidad-Relación
class Cuestionario(Base):
    __tablename__ = "cuestionarios_v3" 

    id = Column(Integer, primary_key=True, index=True)
    nombre_examen = Column(String) 
    nombre_documento = Column(String, index=True)
    materia = Column(String)                               
    compartido_comunidad = Column(Boolean, default=False)  
    preguntas_json = Column(JSON, nullable=False) 
    publicado = Column(Boolean, default=False) 
    fecha_creacion = Column(DateTime, default=ahora_utc)
    usuario_id = Column(Integer, index=True)
    complejidad = Column(String, nullable=True)  # 'basico' | 'equilibrado' | 'avanzado' (con la que se generó)
    # Configuración del examen (4.1); None = sin límite
    fecha_limite = Column(DateTime, nullable=True)        # UTC sin zona: después no se puede iniciar
    tiempo_limite = Column(Integer, nullable=True)        # minutos desde que el estudiante inicia
    intentos_maximos = Column(Integer, nullable=True)     # se consume uno al iniciar
    mostrar_respuestas = Column(String, nullable=True)    # 'al_entregar' (None) | 'despues_del_cierre' | 'nunca'
    barajar_preguntas = Column(Boolean, nullable=True)    # 2.6: otro orden de preguntas en cada intento
    barajar_opciones = Column(Boolean, nullable=True)     # 2.6: otro orden de opciones en cada intento
    preguntas_equivalentes = Column(Boolean, nullable=True)  # 2.6: original o versión equivalente al azar
    versiones_impresas = Column(JSON, nullable=True)      # 2.6: versiones B, C, D en papel (versiones_impresas.py)
    # Comunidad (4.4, comunidad.py)
    nivel_educativo = Column(String, nullable=True)       # 'primaria' | 'secundaria' | 'bachillerato' | 'universidad' | 'posgrado' | 'otro'
    descripcion_comunidad = Column(String, nullable=True)
    fecha_compartido = Column(DateTime, nullable=True)    # la primera vez que se compartió
    veces_clonado = Column(Integer, nullable=True)        # clonaciones hechas por otros docentes
    clonado_de = Column(Integer, nullable=True)           # en una copia: id del examen original
    # 6.3 Guía de estudio (guia.py): si los estudiantes la ven y la guía generada (con la firma de sus fragmentos)
    guia_estudio = Column(Boolean, nullable=True)
    posicion_grupo = Column(Boolean, nullable=True)       # 6.13: el estudiante ve su posición anónima en el grupo
    guia_json = Column(JSON, nullable=True)

class Usuario(Base):
    __tablename__ = "usuarios"

    id = Column(Integer, primary_key=True, index=True)
    nombre = Column(String, index=True)
    correo = Column(String, unique=True, index=True) 
    password_hash = Column(String) 
    rol = Column(String) # 'docente' o 'estudiante'
    fecha_registro = Column(DateTime, default=ahora_utc)
    creditos_disponibles = Column(Integer, default=5)
    fecha_ultimo_uso = Column(Date, default=datetime.date.today)

    foto_perfil = Column(String, nullable=True)
    biografia = Column(String, nullable=True)
    institucion = Column(String, nullable=True)
    especialidad = Column(String, nullable=True)
    complejidad_preferida = Column(String, nullable=True)  # preferencia del generador IA (docentes)
    regeneraciones_usadas = Column(Integer, nullable=True)  # preguntas regeneradas hoy (4.3); se reinicia con los créditos
    version_sesion = Column(Integer, nullable=True)  # 4.7: va en el token; al restablecer la contraseña sube y cierra las sesiones
    correo_notificaciones = Column(Boolean, nullable=True)  # 4.8: avisos por correo (None = sí)

class Intento(Base):
    """Una entrega de un estudiante. Cada reintento es un registro nuevo."""
    __tablename__ = "intentos"

    id = Column(Integer, primary_key=True, index=True)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    estudiante_id = Column(Integer, index=True, nullable=False)
    respuestas = Column(JSON, nullable=False)          # { "<índice>": "<opción elegida>" }
    puntos_obtenidos = Column(Float, nullable=False)
    puntos_totales = Column(Float, nullable=False)
    calificacion = Column(Float, nullable=False)       # sobre 10
    tiempo_segundos = Column(Integer, nullable=True)
    fecha = Column(DateTime, default=ahora_utc)
    # Seguridad que marcó el estudiante (opcional): { "<índice>": true = seguro, false = adivinando }
    seguridad = Column(JSON, nullable=True)
    inicio_id = Column(Integer, nullable=True)            # InicioIntento del que sale (None en intentos antiguos)
    fuera_de_tiempo = Column(Boolean, nullable=True)      # se entregó después del tiempo o de la fecha límite
    entrega_automatica = Column(Boolean, nullable=True)   # la entregó el servidor con el borrador al vencer el tiempo
    en_papel = Column(Boolean, nullable=True)             # hoja de respuestas impresa, calificada con foto (4.10)
    orden = Column(JSON, nullable=True)                   # orden en que vio preguntas y opciones (2.6, versiones.py)
    respuestas_cortas = Column(JSON, nullable=True)       # 4.2: calificación de las respuestas cortas (respuestas_cortas.py)
    ajustes = Column(JSON, nullable=True)                 # 6.8: { "<índice>": {puntaje, pregunta_id, solicitud_id} } que aceptó el docente

class InicioIntento(Base):
    """
    El estudiante pulsó "Iniciar" (4.1). El servidor mide el tiempo desde aquí, no el navegador.
    Si recarga la página antes de entregar, se reutiliza el mismo inicio (el reloj no se reinicia).
    """
    __tablename__ = "inicios_intento"

    id = Column(Integer, primary_key=True)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    estudiante_id = Column(Integer, index=True, nullable=False)
    fecha_inicio = Column(DateTime, default=ahora_utc, nullable=False)
    entregado = Column(Boolean, default=False, nullable=False)
    # Respuestas en curso, guardadas solas mientras responde: se recuperan al retomar
    borrador_respuestas = Column(JSON, nullable=True)   # { "<índice>": "<id de opción>" }
    borrador_seguridad = Column(JSON, nullable=True)
    fecha_borrador = Column(DateTime, nullable=True)
    orden = Column(JSON, nullable=True)                   # orden de este intento (2.6); None = el original
    tiempo_extra = Column(Integer, nullable=True)         # 6.10: % extra sobre el tiempo límite (ajuste del alumno)

class Reporte(Base):
    """Un estudiante marca una pregunta como problemática (una vez por pregunta y examen)."""
    __tablename__ = "reportes"
    __table_args__ = (UniqueConstraint("estudiante_id", "cuestionario_id", "pregunta"),)

    id = Column(Integer, primary_key=True)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    estudiante_id = Column(Integer, index=True, nullable=False)
    intento_id = Column(Integer, nullable=False)
    pregunta = Column(Integer, nullable=False)          # índice en preguntas_json
    texto_pregunta = Column(String, nullable=False)     # como estaba al reportarla
    pregunta_id = Column(String, nullable=True)         # id estable de la pregunta: se reacomoda si cambia de posición
    motivo = Column(String, nullable=False)
    comentario = Column(String, nullable=True)
    fecha = Column(DateTime, default=ahora_utc)

class Practica(Base):
    """
    Práctica adaptativa (sin calificación): preguntas nuevas generadas con los fragmentos de las
    preguntas que el estudiante falló en un intento. El docente solo ve cuántas se realizaron.
    """
    __tablename__ = "practicas"

    id = Column(Integer, primary_key=True, index=True)
    estudiante_id = Column(Integer, index=True, nullable=False)
    intento_id = Column(Integer, index=True, nullable=False)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    preguntas_json = Column(JSON, nullable=False)       # con clave: se corrige al instante en el navegador
    preguntas_origen = Column(JSON, nullable=False)     # índices de las preguntas falladas del examen
    respuestas = Column(JSON, nullable=True)           # { "<índice>": "<opción>" } al terminarla
    aciertos = Column(Integer, nullable=True)
    fecha = Column(DateTime, default=ahora_utc)
    fecha_terminada = Column(DateTime, nullable=True)
    respuestas_cortas = Column(JSON, nullable=True)     # 4.2: { "<índice>": {texto, puntaje, comentario, estado} }

class ConversacionTutor(Base):
    """
    6.1 Tutor: chat corto del estudiante con la IA sobre una pregunta de un intento ya revisado.
    Una conversación por pregunta del intento. Privada del estudiante (el docente no la ve). Ver tutor.py.
    """
    __tablename__ = "conversaciones_tutor"

    id = Column(Integer, primary_key=True, index=True)
    estudiante_id = Column(Integer, index=True, nullable=False)
    intento_id = Column(Integer, index=True, nullable=False)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    pregunta = Column(String, nullable=False)          # id estable de la pregunta (o "i<índice>" si no tiene)
    mensajes = Column(JSON, nullable=False)            # [{rol: "estudiante" | "tutor", texto, fecha}]
    fecha = Column(DateTime, default=ahora_utc)
    fecha_actualizada = Column(DateTime, default=ahora_utc, index=True)


class TarjetaRepaso(Base):
    """
    6.2 Repaso espaciado: una pregunta que el estudiante falló vuelve a los 1, 3 y 7 días. Una tarjeta por
    estudiante y pregunta de un examen (aunque la haya fallado en varios intentos). Ver repaso.py.
    """
    __tablename__ = "tarjetas_repaso"

    id = Column(Integer, primary_key=True, index=True)
    estudiante_id = Column(Integer, index=True, nullable=False)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    pregunta_id = Column(String, nullable=False)       # id estable de la pregunta (4.6)
    intento_id = Column(Integer, nullable=False)       # el último intento en que la falló (de ahí su versión)
    fecha_fallo = Column(DateTime, nullable=False)     # fecha de ese intento
    etapa = Column(Integer, nullable=False, default=0)  # repasos acertados seguidos
    proxima = Column(DateTime, nullable=False)         # cuándo vuelve (UTC sin zona)
    fecha_dominada = Column(DateTime, nullable=True)   # la acertó en los tres repasos
    fecha_repaso = Column(DateTime, nullable=True)     # último repaso


class DocumentoAnalizado(Base):
    """
    Documentos largos, fase 3: un PDF ya leído (texto por fragmentos, páginas y capítulos), guardado unas
    horas para generar varias veces sin volver a subirlo ni procesarlo. Ver documentos.py.
    """
    __tablename__ = "documentos_analizados"

    id = Column(String, primary_key=True)                  # aleatorio: es lo que el frontend envía
    usuario_id = Column(Integer, index=True, nullable=False)
    hash_pdf = Column(String, index=True, nullable=False)  # sha256 del archivo: mismo PDF, mismo análisis
    nombre_archivo = Column(String, nullable=False)
    paginas_totales = Column(Integer, nullable=False)
    paginas_sin_texto = Column(Integer, nullable=False, default=0)
    capitulos = Column(JSON, nullable=False, default=list)  # [{titulo, nivel, pagina_inicio, pagina_fin}]
    origen_capitulos = Column(String, nullable=False, default="ninguno")  # marcadores | ia | ninguno
    fragmentos = Column(JSON, nullable=False, default=list)  # [{texto, pagina, pagina_fin, ruido?}] de todo el PDF
    # Fragmentos elegidos por cobertura (generar sin tema): { huella de los elegibles: [índices] }. Ver documentos.py
    selecciones = Column(JSON, nullable=True)
    # 4.3: el análisis corre en segundo plano. procesando | listo | error (None = listo: filas anteriores)
    estado = Column(String, nullable=True)
    error = Column(String, nullable=True)                    # mensaje para el docente si estado = error
    creado = Column(DateTime, nullable=False)
    expira = Column(DateTime, index=True, nullable=False)


class EmbeddingFragmento(Base):
    """Embedding de Gemini (float32) de un fragmento de un documento analizado: se calcula una sola vez."""
    __tablename__ = "embeddings_fragmentos"

    documento_id = Column(String, primary_key=True)
    indice = Column(Integer, primary_key=True)
    vector = Column(LargeBinary, nullable=False)


class EventoLimite(Base):
    """Un intento que cuenta para un límite (p. ej. un inicio de sesión fallido). Ver limites.py."""
    __tablename__ = "eventos_limite"
    __table_args__ = (Index("ix_eventos_limite_busqueda", "accion", "clave", "fecha"),)

    id = Column(Integer, primary_key=True)
    accion = Column(String, nullable=False)
    clave = Column(String, nullable=False)     # hash de la cuenta, el usuario o la IP (nunca en claro)
    fecha = Column(DateTime, nullable=False, index=True)


class DiaRepaso(Base):
    """
    6.12 Un día (local, ZONA_HORARIA) en que el estudiante repasó tarjetas. Las tarjetas solo guardan su
    último repaso: sin esto, la racha perdería los días anteriores. Ver logros.py.
    """
    __tablename__ = "dias_repaso"
    __table_args__ = (UniqueConstraint("estudiante_id", "dia"),)

    id = Column(Integer, primary_key=True, index=True)
    estudiante_id = Column(Integer, index=True, nullable=False)
    dia = Column(Date, nullable=False)


class AjusteEstudiante(Base):
    """
    6.10 Ajustes que un docente asigna a un estudiante: tiempo extra sobre el tiempo límite, letra grande
    y lectura en voz alta. Valen en todos los exámenes de ese docente. Ver ajustes.py.
    """
    __tablename__ = "ajustes_estudiantes"
    __table_args__ = (UniqueConstraint("docente_id", "estudiante_id"),)

    id = Column(Integer, primary_key=True, index=True)
    docente_id = Column(Integer, index=True, nullable=False)
    estudiante_id = Column(Integer, index=True, nullable=False)
    tiempo_extra = Column(Integer, nullable=False, default=0)       # % (0, 25, 50 o 100)
    letra_grande = Column(Boolean, nullable=False, default=False)
    lectura_voz = Column(Boolean, nullable=False, default=False)
    fecha_actualizada = Column(DateTime, default=ahora_utc)

class NotaPregunta(Base):
    """
    6.7 Nota personal del estudiante sobre una pregunta de un examen, para estudiar después. Una por estudiante
    y pregunta (la misma en todos sus intentos). Privada: el docente no la ve. Ver notas.py.
    """
    __tablename__ = "notas_preguntas"

    id = Column(Integer, primary_key=True, index=True)
    estudiante_id = Column(Integer, index=True, nullable=False)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    pregunta_id = Column(String, nullable=False)       # id estable de la pregunta (4.6)
    texto = Column(Text, nullable=False)
    fecha = Column(DateTime, default=ahora_utc)
    fecha_actualizada = Column(DateTime, default=ahora_utc)

    __table_args__ = (UniqueConstraint("estudiante_id", "cuestionario_id", "pregunta_id"),)


class SolicitudRevision(Base):
    """
    6.8 El estudiante pide al docente que revise la calificación de una pregunta de su intento y explica por
    qué su respuesta es válida. Una por intento y pregunta. El docente la acepta (ajusta el puntaje) o la
    rechaza. Ver revisiones.py.
    """
    __tablename__ = "solicitudes_revision"

    id = Column(Integer, primary_key=True, index=True)
    intento_id = Column(Integer, index=True, nullable=False)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    estudiante_id = Column(Integer, index=True, nullable=False)
    pregunta_id = Column(String, nullable=False)          # id estable de la pregunta (4.6)
    argumento = Column(Text, nullable=False)
    estado = Column(String, nullable=False, default="pendiente")  # 'pendiente' | 'aceptada' | 'rechazada'
    puntaje_anterior = Column(Float, nullable=True)       # fracción de 0 a 1 al pedirla
    puntaje_nuevo = Column(Float, nullable=True)          # la que dio el docente al aceptarla
    calificacion_anterior = Column(Float, nullable=True)  # del intento, antes y después de aceptarla
    calificacion_nueva = Column(Float, nullable=True)
    respuesta_docente = Column(Text, nullable=True)
    fecha = Column(DateTime, default=ahora_utc, nullable=False)
    fecha_resuelta = Column(DateTime, nullable=True)

    __table_args__ = (UniqueConstraint("intento_id", "pregunta_id"),)


class FormatoImpresion(Base):
    """Encabezado de hoja que el docente diseña para imprimir sus exámenes (4.5). Ver formatos.py."""
    __tablename__ = "formatos_impresion"

    id = Column(Integer, primary_key=True)
    docente_id = Column(Integer, index=True, nullable=False)
    nombre = Column(String, nullable=False)
    datos = Column(JSON, nullable=False)                 # escuela, líneas, campos, instrucciones, pie...
    logo_izquierdo = Column(String, nullable=True)       # data URL
    logo_derecho = Column(String, nullable=True)
    predeterminado = Column(Boolean, default=False, nullable=False)
    fecha_creacion = Column(DateTime, default=ahora_utc)
    fecha_actualizacion = Column(DateTime, default=ahora_utc)

class ValoracionComunidad(Base):
    """Estrellas (1 a 5) que un docente da a un examen de otro en la comunidad (4.4)."""
    __tablename__ = "valoraciones_comunidad"
    __table_args__ = (UniqueConstraint("cuestionario_id", "docente_id"),)

    id = Column(Integer, primary_key=True)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    docente_id = Column(Integer, index=True, nullable=False)
    estrellas = Column(Integer, nullable=False)
    fecha = Column(DateTime, default=ahora_utc)

class RestablecimientoPassword(Base):
    """Enlace para restablecer la contraseña (4.7). Solo se guarda el hash del token."""
    __tablename__ = "restablecimientos_password"

    id = Column(Integer, primary_key=True)
    usuario_id = Column(Integer, index=True, nullable=False)
    token_hash = Column(String, unique=True, index=True, nullable=False)
    expira = Column(DateTime, nullable=False)
    usado = Column(Boolean, default=False, nullable=False)
    fecha = Column(DateTime, default=ahora_utc)

class Notificacion(Base):
    """Aviso dentro de la app (4.8). Ver notificaciones.py."""
    __tablename__ = "notificaciones"

    id = Column(Integer, primary_key=True)
    usuario_id = Column(Integer, index=True, nullable=False)       # a quién se avisa
    tipo = Column(String, nullable=False)                          # 'nuevo_examen' | 'por_vencer' | 'entregas'
    cuestionario_id = Column(Integer, index=True, nullable=False)
    cantidad = Column(Integer, default=1, nullable=False)          # entregas agrupadas sin leer
    actor_id = Column(Integer, nullable=True)                      # último estudiante que entregó
    leida = Column(Boolean, default=False, nullable=False)
    fecha = Column(DateTime, default=ahora_utc, nullable=False)    # la última vez que cambió
    correo_enviado = Column(DateTime, nullable=True)               # cuándo se mandó por correo (avisos_correo.py)
    referencia_id = Column(Integer, nullable=True)                 # 6.8: la solicitud de revisión del aviso
    push_enviado = Column(DateTime, nullable=True)                 # 6.11: cuándo se mandó al celular (push.py)

class SuscripcionPush(Base):
    """6.11 Un navegador o celular que aceptó recibir avisos aunque QuizAI no esté abierto. Ver push.py."""
    __tablename__ = "suscripciones_push"

    id = Column(Integer, primary_key=True, index=True)
    usuario_id = Column(Integer, index=True, nullable=False)
    endpoint = Column(String, unique=True, nullable=False)        # dirección del servicio de avisos del navegador
    p256dh = Column(String, nullable=False)                        # claves para cifrar el aviso
    auth = Column(String, nullable=False)
    fecha = Column(DateTime, default=ahora_utc)

class Clase(Base):
    """Grupo de un docente. Los estudiantes se unen con el código de acceso."""
    __tablename__ = "clases"

    id = Column(Integer, primary_key=True, index=True)
    nombre = Column(String, nullable=False)
    descripcion = Column(String, nullable=True)
    codigo = Column(String, unique=True, index=True, nullable=False)
    docente_id = Column(Integer, index=True, nullable=False)
    fecha_creacion = Column(DateTime, default=ahora_utc)

class ClaseEstudiante(Base):
    """Membresía: el estudiante pertenece a la clase."""
    __tablename__ = "clase_estudiantes"
    __table_args__ = (UniqueConstraint("clase_id", "estudiante_id"),)

    id = Column(Integer, primary_key=True)
    clase_id = Column(Integer, index=True, nullable=False)
    estudiante_id = Column(Integer, index=True, nullable=False)
    fecha_union = Column(DateTime, default=ahora_utc)
    # 5.13: número de lista en la clase (1 a 99); lo rellena en la hoja de respuestas para que la foto lo reconozca
    numero_lista = Column(Integer, nullable=True)

class ClaseCuestionario(Base):
    """Asignación: el cuestionario está disponible para la clase (si además está publicado)."""
    __tablename__ = "clase_cuestionarios"
    __table_args__ = (UniqueConstraint("clase_id", "cuestionario_id"),)

    id = Column(Integer, primary_key=True)
    clase_id = Column(Integer, index=True, nullable=False)
    cuestionario_id = Column(Integer, index=True, nullable=False)
    fecha_asignacion = Column(DateTime, default=ahora_utc)

# Crear las tablas en Neon (si no existen)
Base.metadata.create_all(bind=engine)

# create_all no agrega columnas nuevas a tablas que ya existen: se agregan aquí.
# (Solo columnas opcionales; cada una se agrega una vez y después se omite.)
COLUMNAS_NUEVAS = {
    Usuario.__tablename__: {"complejidad_preferida": "VARCHAR", "regeneraciones_usadas": "INTEGER", "version_sesion": "INTEGER", "correo_notificaciones": "BOOLEAN"},
    Cuestionario.__tablename__: {
        "complejidad": "VARCHAR",
        "fecha_limite": "TIMESTAMP",
        "tiempo_limite": "INTEGER",
        "intentos_maximos": "INTEGER",
        "mostrar_respuestas": "VARCHAR",
        "barajar_preguntas": "BOOLEAN",
        "barajar_opciones": "BOOLEAN",
        "preguntas_equivalentes": "BOOLEAN",
        "versiones_impresas": "JSON",
        "nivel_educativo": "VARCHAR",
        "descripcion_comunidad": "VARCHAR",
        "fecha_compartido": "TIMESTAMP",
        "veces_clonado": "INTEGER",
        "clonado_de": "INTEGER",
        "guia_estudio": "BOOLEAN",
        "posicion_grupo": "BOOLEAN",
        "guia_json": "JSON",
    },
    Reporte.__tablename__: {"pregunta_id": "VARCHAR"},
    ClaseEstudiante.__tablename__: {"numero_lista": "INTEGER"},
    Notificacion.__tablename__: {"correo_enviado": "TIMESTAMP", "referencia_id": "INTEGER", "push_enviado": "TIMESTAMP"},
    Practica.__tablename__: {"respuestas_cortas": "JSON"},
    Intento.__tablename__: {"seguridad": "JSON", "inicio_id": "INTEGER", "fuera_de_tiempo": "BOOLEAN", "entrega_automatica": "BOOLEAN", "en_papel": "BOOLEAN", "orden": "JSON", "respuestas_cortas": "JSON", "ajustes": "JSON"},
    DocumentoAnalizado.__tablename__: {"estado": "VARCHAR", "error": "VARCHAR", "selecciones": "JSON"},
    InicioIntento.__tablename__: {"borrador_respuestas": "JSON", "borrador_seguridad": "JSON", "fecha_borrador": "TIMESTAMP", "orden": "JSON", "tiempo_extra": "INTEGER"},
}

def agregar_columnas_faltantes(motor=engine):
    """`motor` se puede cambiar en las pruebas para migrar otra base."""
    inspector = inspect(motor)
    with motor.begin() as conexion:
        for tabla, columnas in COLUMNAS_NUEVAS.items():
            if not inspector.has_table(tabla):
                continue  # create_all la crea completa
            existentes = {c["name"] for c in inspector.get_columns(tabla)}
            for nombre, tipo in columnas.items():
                if nombre not in existentes:
                    conexion.execute(text(f"ALTER TABLE {tabla} ADD COLUMN {nombre} {tipo}"))
                    # Sin emojis: en la consola de Windows (cp1252) el print fallaría y abortaría el arranque
                    print(f"[migracion] Columna agregada: {tabla}.{nombre}")

agregar_columnas_faltantes()