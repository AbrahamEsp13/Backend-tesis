# QuizAI: backend

API en FastAPI que genera evaluaciones de opción múltiple a partir de un PDF con RAG
(ChromaDB + Gemini), y gestiona usuarios, clases, publicación de exámenes y la
calificación de los intentos de los estudiantes.

El frontend está en el repositorio `Frontend-tesis`.

## Requisitos

- Python 3.12
- Una base de datos PostgreSQL (en producción se usa Neon)
- Una API key de Gemini

## Puesta en marcha

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --reload      # http://localhost:8000  (documentación: /docs)
```

Al arrancar se crean las tablas que falten y se agregan las columnas nuevas a las
tablas existentes (ver `agregar_columnas_faltantes` en `database.py`).

## Pruebas

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Las pruebas (`tests/`) usan una base SQLite temporal y simulan el RAG y Gemini, así que
no necesitan `.env`, conexión a Neon ni API key, y nunca modifican datos reales.
Cubren autenticación, CORS, cuenta, clases, intentos y calificación, generación
(complejidad, créditos, validación de la salida del modelo) y la migración de columnas.

## Variables de entorno (`.env`)

| Variable | Obligatoria | Descripción |
|---|---|---|
| `DATABASE_URL` | Sí | Cadena de conexión de PostgreSQL (`postgresql://...`). |
| `JWT_SECRET` | Sí | Clave para firmar los tokens, mínimo 32 caracteres. Generar con `python -c "import secrets; print(secrets.token_urlsafe(48))"`. |
| `GEMINI_API_KEY` | Sí | API key de Google Gemini. |
| `CORS_ORIGINS` | En producción | Orígenes del frontend permitidos, separados por comas (p. ej. `https://mi-app.vercel.app`). Sin ella solo se permite `http://localhost:5173`. |
| `FRONTEND_URL` | En producción | Dirección de la app para los enlaces de los correos (recuperar la contraseña, avisos) (p. ej. `https://mi-app.vercel.app`). Sin ella se usa el primer origen de `CORS_ORIGINS`. |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USUARIO`, `SMTP_PASSWORD` | Para enviar correos | Servidor de correo para "¿Olvidaste tu contraseña?" y los avisos (Gmail u Outlook con contraseña de aplicación, o el SMTP de Resend, SendGrid, Brevo...). Puerto 587 (STARTTLS) o 465 (SSL). Sin `SMTP_HOST`, los correos se escriben en la consola del servidor. |
| `CORREO_REMITENTE` | No | Remitente de los correos, p. ej. `QuizAI <cuenta@gmail.com>`. Por defecto, `SMTP_USUARIO`. |
| `AVISOS_CORREO_MINUTOS` | No | Cada cuántos minutos se mandan los avisos por correo (por omisión 5; `0` desactiva la tarea). |
| `ZONA_HORARIA` | No | Zona para las fechas de los correos (por omisión `America/Mexico_City`). |
| `CRON_TOKEN` | No | Si el hosting duerme el servidor, un cron externo puede llamar `POST /api/notificaciones/procesar` con el encabezado `X-Cron-Token: <CRON_TOKEN>` (16 caracteres o más). Sin la variable, ese endpoint no existe. |
| `VAPID_PUBLIC_KEY`, `VAPID_PRIVATE_KEY` | No | Avisos en el celular o la computadora aunque QuizAI no esté abierto (6.11). Se generan con `python generar_claves_push.py`. Sin ellas, la opción no aparece. Si se cambian, cada dispositivo debe volver a activar los avisos. |
| `VAPID_CONTACTO` | No | Contacto que se envía a los servicios de avisos (`mailto:...` o `https:...`). Por omisión, la dirección del frontend si es https. |
| `IP_CLIENTE` | No | Cómo se obtiene la IP del cliente para el límite de intentos. Por omisión, la última dirección de `X-Forwarded-For` (servidor detrás del proxy del hosting). Con `directo`, la de la conexión (servidor sin proxy). |

El archivo `.env` está en `.gitignore`: no se sube al repositorio.

## Estructura

| Archivo | Contenido |
|---|---|
| `main.py` | Aplicación FastAPI: autenticación, cuestionarios, generación, intentos, comunidad y cuenta. |
| `clases.py` | Endpoints de clases (`/api/clases`) y reglas de visibilidad para estudiantes. |
| `reportes.py` | Reportes de preguntas problemáticas hechos por los estudiantes. |
| `identificadores.py` | Ids estables de las opciones: calificación por id, traducción de intentos al texto actual y migración al arrancar. |
| `configuracion.py` | Configuración del examen (fecha y tiempo límite, intentos, respuestas visibles) e inicio de intentos medido en el servidor. |
| `regeneracion.py` | Regenerar una sola pregunta desde el editor con el fragmento de origen (cupo diario propio). |
| `formatos.py` | Formatos de impresión del docente (membrete con dos logos, datos de la escuela, campos del alumno). |
| `lectura_hojas.py` | Lectura de la hoja de respuestas en una foto (OpenCV): marcas, perspectiva y relleno de cada círculo. |
| `hojas.py` | Calificar con foto: estudiantes del examen, leer la foto y registrar el intento en papel. |
| `versiones.py` | Versiones del examen: orden de preguntas y opciones por intento, y qué versión equivalente le tocó. |
| `versiones_impresas.py` | Versiones A a D del examen impreso: se guardan para reimprimirlas y calificar cada hoja con la suya. |
| `variantes.py` | Preguntas equivalentes: la IA escribe una versión de cada pregunta (generar, regenerar, quitar). |
| `recuperacion.py`, `correo.py` | Recuperar la contraseña por correo (enlace de un solo uso, 30 min) y envío por SMTP. |
| `respuestas_cortas.py` | Respuestas cortas (4.2): calificación con IA al entregar y corrección del docente. |
| `practicas.py` | Práctica adaptativa: preguntas nuevas, sin calificación, con los fragmentos de lo que el estudiante falló (límite diario propio). |
| `resumen_docente.py` | Resumen para el inicio del docente: entregas recientes, pendientes y promedio por clase. |
| `notificaciones.py` | Notificaciones en la app: nueva evaluación, por cerrar y entregas nuevas. |
| `avisos_correo.py` | Avisos por correo: tarea periódica que manda las notificaciones sin leer (un correo por usuario). |
| `banco.py` | Banco de preguntas: las preguntas de todos los exámenes del docente y crear uno nuevo con ellas. |
| `valoraciones.py` | Calidad del generador: el docente valora cada pregunta generada; estadísticas por complejidad. |
| `limites.py` | Límite de intentos: inicios de sesión fallidos, registros, recuperaciones y códigos de clase equivocados (429 con `Retry-After`; claves guardadas como hash). |
| `auth.py` | Tokens JWT y dependencias `usuario_actual` / `docente_actual`. |
| `database.py` | Modelos de SQLAlchemy y migración de columnas al arrancar. |
| `documentos.py` | Documentos largos (fase 3): analizar el PDF una vez (páginas, capítulos de los marcadores o detectados por Gemini, fragmentos), guardarlo 24 horas y generar por capítulos, páginas o tema con los embeddings guardados. |
| `rag.py` | Recuperación: extrae el texto del PDF, selecciona fragmentos por cobertura temática y registra sus páginas. |
| `generacion.py` | Generación con Gemini (salida JSON con esquema), niveles de complejidad, validación de preguntas y cita al documento (`fuente`). |
| `calificacion.py` | Calificación de intentos en el servidor y ocultamiento de la clave para estudiantes. |
| `exportar_valoraciones.py` | Exporta la calidad del generador de todos los docentes (resumen y CSV) para la tesis. |
| `leer_hojas_estudio4.py` | Lee las fotos de las 60 hojas del estudio 4 de la tesis y anota lo leído sin corregir; no usa Gemini ni la base (`--help`). |
| `archivos_csv.py` | Leer y escribir los CSV de los estudios de la tesis (lo usan los tres scripts). |
| `generar_estudio1.py` | Hace las 36 generaciones del estudio 1 de la tesis y anota preguntas válidas y segundos; se puede continuar otro día (`--help`). |
| `exportar_estudio2.py` | Exporta respuestas, seguridad, prácticas y reportes del estudio 2 de la tesis, con identificadores anónimos (`--help` explica la configuración). |
| `prueba_rag.py`, `ver_modelos.py` | Scripts de prueba manual (no forman parte de la API). |

## Reglas principales

- **Autenticación:** el login devuelve un JWT (7 días) que el frontend envía en
  `Authorization: Bearer <token>`. El usuario siempre se obtiene del token, nunca de un
  id enviado por el cliente.
- **Créditos:** cada docente tiene 5 generaciones por día; se restablecen al cambiar la fecha
  y solo se descuentan si la generación termina bien.
- **Visibilidad:** un estudiante solo ve (y solo puede entregar) los cuestionarios
  **publicados** y **asignados a una clase** a la que pertenece. Nunca recibe
  `respuesta_correcta` ni la justificación antes de entregar.
- **Calificación:** se hace en el servidor al entregar (`calificacion.py`); cada reintento
  se guarda como un intento nuevo.

## Endpoints

La referencia completa e interactiva está en `/docs` con el servidor en marcha. Resumen:

| Área | Rutas |
|---|---|
| Autenticación | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/recuperar`, `POST /api/auth/restablecer/verificar`, `POST /api/auth/restablecer` |
| Cuenta | `PUT /api/usuarios/{id}/perfil`, `PUT .../password`, `PUT .../preferencias`, `GET .../creditos`, `DELETE /api/usuarios/{id}` |
| Generación | `POST /api/generar-cuestionario` (PDF, número de preguntas, complejidad) |
| Cuestionarios | `GET /api/cuestionarios`, `PUT/DELETE /api/cuestionarios/{id}`, `PUT .../publicar` (con `clases` opcional: publica y asigna), `GET .../clases`, `PUT .../despublicar`, `.../compartir`, `POST .../clonar` |
| Intentos | `POST /api/cuestionarios/{id}/intentos` (estudiante; devuelve clave y retroalimentación), `GET /api/cuestionarios/{id}/intentos` (docente), `GET /api/intentos/mios` (estudiante), `GET /api/intentos/{id}` (revisión: el estudiante autor o el docente dueño) |
| Reportes | `POST /api/intentos/{id}/reportes` (estudiante), `DELETE /api/cuestionarios/{id}/reportes/{rid}` (docente); el docente los recibe en `GET .../intentos` |
| Configuración e inicio | `PUT /api/cuestionarios/{id}/configuracion` (docente), `POST /api/cuestionarios/{id}/inicio` (estudiante; devuelve el tiempo restante y, al retomar, el borrador), `PUT /api/inicios/{id}/borrador` (respuestas en curso); la entrega recibe `inicio_id` |
| Regenerar pregunta | `POST /api/cuestionarios/{id}/regenerar-pregunta` (docente; recibe la pregunta del editor, devuelve la propuesta sin guardar) |
| Formatos de impresión | `GET/POST /api/formatos`, `PUT/DELETE /api/formatos/{id}`, `POST /api/formatos/{id}/duplicar` (docente) |
| Calificar con foto | `GET /api/cuestionarios/{id}/hojas/estudiantes`, `POST .../hojas/leer` (foto; no guarda), `POST .../hojas/registrar` (docente) |
| Respuestas cortas | `PUT /api/intentos/{id}/respuestas-cortas/{indice}` (docente: puntaje 0, 0.5 o 1); al generar, `tipos` (opcion_multiple, verdadero_falso, respuesta_corta) |
| Práctica adaptativa | `POST /api/intentos/{id}/practica` (estudiante, con los errores de ese intento), `GET /api/practicas/{id}`, `PUT /api/practicas/{id}/respuestas`, `GET /api/practicas/cupo`; el docente recibe el conteo en `GET .../intentos` |
| Calidad del generador | `PUT /api/cuestionarios/{id}/preguntas/{i}/valoracion`, `GET /api/estadisticas/generador` |
| Clases | `GET/POST /api/clases`, `GET/PUT/DELETE /api/clases/{id}`, `PUT .../codigo`, `POST/DELETE .../cuestionarios/{cid}`, `DELETE .../estudiantes/{eid}`, `POST /api/clases/unirse`, `DELETE .../salir` |
| Comunidad | `GET /api/comunidad/cuestionarios` |
| Inicio del docente | `GET /api/docente/resumen` |
