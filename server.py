"""
╔══════════════════════════════════════════════════════════════╗
║        SISTEMA DE ASISTENCIA CON RECONOCIMIENTO FACIAL       ║
║               TensorFlow + RetinaFace + ArcFace              ║
╚══════════════════════════════════════════════════════════════╝

Hola! Si estás leyendo esto, estás a punto de entender cómo
funciona un sistema real de reconocimiento facial. Vamos paso
a paso.

¿QUÉ HACE ESTE ARCHIVO?
────────────────────────
Este es el "cerebro" del proyecto. Hace tres cosas principales:

  1. RECONOCE ROSTROS: cuando alguien se para frente a la cámara,
     el sistema convierte su cara en una lista de 512 números
     (un "embedding") y la compara con las caras que ya conoce.

  2. GUARDA ASISTENCIA: si reconoce a alguien, anota en MySQL
     su nombre, la hora y si llegó a tiempo o tarde.

  3. SIRVE PÁGINAS WEB: Flask responde cuando el navegador pide
     páginas como /alumnos o /asistencia.

¿POR QUÉ UN SOLO ARCHIVO?
──────────────────────────
En proyectos reales separarías esto en carpetas (controllers/,
models/, services/). Aquí lo pusimos todo junto a propósito
para que puedas seguir el flujo de principio a fin sin saltar
entre archivos. Cuando lo entiendas bien, separarlo será fácil.

TECNOLOGÍAS QUE USAMOS
────────────────────────
  Flask     → crea el servidor web y define las rutas (URLs)
  PyMySQL   → habla con la base de datos MySQL desde Python
  DeepFace  → librería que envuelve TensorFlow y simplifica
               el reconocimiento facial
  RetinaFace→ detector de rostros (parte de DeepFace)
  ArcFace   → modelo de red neuronal que convierte una cara
               en 512 números (el embedding)
  NumPy     → operaciones matemáticas con vectores

CÓMO CORRER EL PROYECTO
────────────────────────
  1. Crea la base de datos:   mysql -u root -p < db.sql
  2. Cambia la contraseña:    busca get_db() más abajo
  3. Activa el entorno:       pipenv shell
  4. Corre el servidor:       python server.py
  5. Abre el navegador en:    http://localhost:5000

PREGUNTAS PARA PENSAR MIENTRAS LEES
─────────────────────────────────────
  → ¿Por qué usamos una lista en memoria en vez de guardar
    los embeddings directo en MySQL?
  → ¿Qué pasaría si apagamos el servidor? ¿Se pierden los datos?
  → ¿Cómo harías para que el sistema reconozca en tiempo real
    sin tener que presionar un botón?
  → ¿Qué pasa si dos personas tienen cara muy parecida?
  → ¿Cómo mejorarías la seguridad de este sistema?
"""

# ══════════════════════════════════════════════════════════════
# SECCIÓN 1: IMPORTACIONES
# ══════════════════════════════════════════════════════════════
#
# Antes de hacer cualquier cosa, Python necesita cargar las
# herramientas que vamos a usar. Es como sacar los ingredientes
# antes de cocinar.
#
# "import X"         → trae toda la librería X
# "from X import Y"  → trae solo la parte Y de la librería X
#                      (más eficiente, carga menos)

import os       # para trabajar con rutas de archivos y carpetas
import base64   # para decodificar imágenes que vienen en texto
from datetime import date, datetime  # para manejar fechas y horas

import numpy as np          # matemáticas con vectores (los embeddings son vectores)
import pymysql              # conexión a MySQL
import pymysql.cursors      # necesario para el DictCursor (ver más abajo)

from flask import (
    Flask,            # la clase principal que crea el servidor
    render_template,  # muestra archivos HTML desde la carpeta templates/
    request,          # contiene lo que el navegador nos envió (formularios, JSON, etc.)
    jsonify,          # convierte un diccionario Python a respuesta JSON
    redirect,         # redirige a otra URL
    url_for,          # genera URLs a partir del nombre de una función
    flash             # muestra mensajes temporales en la página (éxito, error)
)
from werkzeug.utils import secure_filename  # limpia nombres de archivo para evitar ataques

# DeepFace es la librería estrella de este proyecto.
# Internamente usa TensorFlow para correr redes neuronales,
# pero nos da una interfaz simple: solo llamamos DeepFace.represent()
# y nos devuelve el embedding. Sin DeepFace tendríamos que escribir
# cientos de líneas de código de TensorFlow.
from deepface import DeepFace


# ══════════════════════════════════════════════════════════════
# SECCIÓN 2: CONFIGURACIÓN GLOBAL
# ══════════════════════════════════════════════════════════════
#
# Aquí definimos las constantes y la app de Flask.
# Ponerlas arriba (en vez de dispersas por el código) tiene
# una ventaja: si queremos cambiar algo, sabemos exactamente
# dónde buscarlo.

# Crear la aplicación Flask.
# __name__ le dice a Flask en qué carpeta está el proyecto,
# para que pueda encontrar la carpeta templates/ y static/.
app = Flask(__name__)

# Flask necesita una clave secreta para firmar las cookies de sesión.
# Esto protege los mensajes flash() y otros datos de sesión.
# ⚠️ En un proyecto real esto debería ser una cadena larga y aleatoria,
#    guardada en una variable de entorno, NO en el código.
app.secret_key = "cambiar_en_produccion"

# Ruta absoluta a la carpeta donde guardamos las fotos de los alumnos.
# os.path.dirname(__file__)  →  la carpeta donde está este archivo
# os.path.join(...)          →  une rutas de forma correcta en Windows y Linux
CARPETA_IMAGENES = os.path.join(os.path.dirname(__file__), "imagenes_conocidas")

# Solo aceptamos estos formatos de imagen al registrar alumnos.
EXTENSIONES_OK = {"jpg", "jpeg", "png"}

# ── El umbral: el número más importante del proyecto ──
#
# Cuando comparamos dos rostros, obtenemos un número entre 0 y 2:
#   0.00  →  son idénticos (la misma foto)
#   0.40  →  misma persona con algo de diferencia (luz, ángulo)
#   0.60+ →  personas distintas
#
# Si la distancia es MENOR que este umbral, decimos "es la misma persona".
# Si es MAYOR, decimos "no te reconozco".
#
# 💡 Experimento: prueba cambiarlo a 0.30 (más estricto) o 0.50 (más permisivo)
#    y observa cómo afecta el reconocimiento.
UMBRAL_DISTANCIA = 0.40


# ══════════════════════════════════════════════════════════════
# SECCIÓN 3: CONEXIÓN A LA BASE DE DATOS
# ══════════════════════════════════════════════════════════════
#
# En vez de tener una sola conexión abierta todo el tiempo,
# creamos una conexión nueva cada vez que la necesitamos y la
# cerramos al terminar. Esto evita problemas cuando hay muchos
# usuarios al mismo tiempo.

def get_db():
    """
    Crea y retorna una conexión nueva a MySQL.

    DictCursor es importante: hace que cada fila de la base de datos
    llegue como un diccionario de Python, así:
        {"id": 3, "nombre": "María", "apellido": "González"}
    En vez de como una tupla sin nombres:
        (3, "María", "González")
    Los diccionarios son mucho más fáciles de leer y usar.
    """
    return pymysql.connect(
        host     = "localhost",
        user     = "root",
        password = "root",          # ← CAMBIA ESTO por tu contraseña de MySQL, aunque nosotros en skillnest usamos root siempre, pero si no es así CAMBIALO
        database = "asistencia_tf",
        charset  = "utf8mb4",   # utf8mb4 soporta emojis y caracteres especiales
        cursorclass = pymysql.cursors.DictCursor
    )


# ══════════════════════════════════════════════════════════════
# SECCIÓN 4: SISTEMA DE RECONOCIMIENTO FACIAL
# ══════════════════════════════════════════════════════════════
#
# Esta es la parte más interesante del proyecto. Vamos a entender
# cómo funciona el reconocimiento facial paso a paso.
#
# EL CONCEPTO CLAVE: EMBEDDINGS
# ──────────────────────────────
# Una red neuronal (ArcFace) fue entrenada con millones de fotos
# de personas. Aprendió a convertir cualquier cara en una lista
# de 512 números que la describe de forma única.
#
# Por ejemplo, una cara podría ser:
#   [0.23, -0.81, 0.45, 0.12, ..., -0.33]  ← 512 números en total
#
# La magia es que si dos fotos son de la misma persona, sus
# listas de números son muy parecidas (distancia pequeña).
# Si son de personas distintas, los números son muy diferentes.
#
# Nosotros no entrenamos ese modelo (tomaría semanas y GPUs potentes).
# Simplemente usamos el modelo ya entrenado que viene con DeepFace.

# Esta lista vive en la memoria RAM del servidor mientras está corriendo.
# Cada elemento es un diccionario: {"alumno_id": 3, "embedding": array([...])}
rostros_en_memoria = []


def cargar_rostros():
    """
    Lee todas las fotos de imagenes_conocidas/ y convierte cada una
    en un embedding. Guarda los resultados en rostros_en_memoria.

    Esta función se llama:
      - Al iniciar el servidor (para cargar todas las fotos existentes)
      - Cada vez que registramos un alumno nuevo (para incluirlo)

    FLUJO:
      foto.jpg → RetinaFace detecta el rostro → ArcFace lo convierte
      en 512 números → guardamos esos números en la lista
    """
    rostros_en_memoria.clear()  # limpiamos antes de recargar

    if not os.path.exists(CARPETA_IMAGENES):
        print("⚠️  La carpeta imagenes_conocidas/ no existe todavía.")
        return

    for archivo in os.listdir(CARPETA_IMAGENES):
        # Verificar que sea una imagen válida
        ext = archivo.rsplit(".", 1)[-1].lower()
        if ext not in EXTENSIONES_OK:
            continue  # saltar archivos que no sean imágenes

        # El nombre del archivo es el id del alumno: "3.jpg" → id=3
        # Si el nombre no es un número, lo ignoramos
        try:
            alumno_id = int(os.path.splitext(archivo)[0])
        except ValueError:
            continue

        ruta = os.path.join(CARPETA_IMAGENES, archivo)
        try:
            # DeepFace.represent() hace dos cosas en una sola llamada:
            #   1. RetinaFace detecta y recorta el rostro en la imagen
            #   2. ArcFace convierte ese rostro en 512 números (embedding)
            #
            # Devuelve una lista de diccionarios (uno por cara detectada).
            # Tomamos el primero: resultado[0]["embedding"]
            resultado = DeepFace.represent(
                img_path         = ruta,
                model_name       = "ArcFace",
                detector_backend = "retinaface",
                enforce_detection = True   # falla si no detecta ningún rostro
            )
            embedding = np.array(resultado[0]["embedding"])
            rostros_en_memoria.append({
                "alumno_id": alumno_id,
                "embedding": embedding
            })
            print(f"  ✅ alumno_id={alumno_id} cargado correctamente")

        except Exception as e:
            # Si falla (mala foto, sin rostro, etc.) seguimos con el siguiente
            print(f"  ❌ Error al procesar {archivo}: {e}")

    print(f"\n📸 Total de rostros en memoria: {len(rostros_en_memoria)}\n")


def distancia_coseno(vector_a, vector_b):
    """
    Mide qué tan parecidos son dos embeddings (dos rostros).

    La distancia coseno mide el ángulo entre dos vectores en el
    espacio de 512 dimensiones. Si apuntan casi en la misma
    dirección (ángulo pequeño), la distancia es cercana a 0.

    Fórmula:
        distancia = 1 - (A · B) / (|A| × |B|)

        A · B   →  producto punto (suma de multiplicaciones)
        |A|, |B| → magnitud (largo del vector)

    Resultado:
        0.0  →  vectores idénticos (misma persona, misma foto)
        0.4  →  misma persona, condiciones diferentes
        1.0  →  vectores perpendiculares (personas muy distintas)
        2.0  →  vectores opuestos (teóricamente imposible en caras)

    ¿Por qué coseno ?
    Uff para responder eso tendríamos que hablar de mucha matemática, 
    pero el resumen es que podríamos usar 2 opciones, coseno y distancia euclidiana
    La distancia euclidiana también funciona, pero la coseno es
    más robusta a variaciones de brillo y escala.
    """
    return 1 - np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )


def identificar_rostro(imagen_bytes):
    """
    Recibe los bytes de una imagen (capturada desde la cámara),
    intenta encontrar un rostro y lo compara contra todos los
    rostros conocidos.

    Retorna una tupla: (alumno_id, mensaje)
      - Si reconoce: (3, "ok")
      - Si no:       (None, "Rostro no reconocido (distancia=0.523)")

    FLUJO COMPLETO:
      bytes de imagen
        → cv2 la convierte a formato que entiende Python
        → RetinaFace detecta el rostro
        → ArcFace extrae el embedding (512 números)
        → comparamos contra cada embedding en rostros_en_memoria
        → si la distancia mínima es menor al umbral → ¡reconocido!
    """
    if not rostros_en_memoria:
        return None, "No hay rostros registrados. Registra un alumno primero."

    try:
        # La imagen llega como bytes crudos.
        # OpenCV (cv2) la convierte a una matriz de píxeles que
        # DeepFace puede procesar.
        import cv2
        arr = np.frombuffer(imagen_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        # Extraer el embedding de la imagen capturada
        resultado = DeepFace.represent(
            img_path         = img,
            model_name       = "ArcFace",
            detector_backend = "retinaface",
            enforce_detection = True
        )
        embedding_captura = np.array(resultado[0]["embedding"])

    except Exception as e:
        return None, f"No se detectó ningún rostro en la imagen: {e}"

    # Comparar el embedding capturado contra TODOS los conocidos.
    # Nos quedamos con el que tenga la distancia más pequeña.
    mejor_distancia = float("inf")  # infinito como punto de partida
    mejor_id = None

    for rostro in rostros_en_memoria:
        d = distancia_coseno(embedding_captura, rostro["embedding"])
        if d < mejor_distancia:
            mejor_distancia = d
            mejor_id = rostro["alumno_id"]

    # Imprimir en la terminal para que puedas ver qué está pasando
    print(f"  → Mejor coincidencia: alumno_id={mejor_id}, distancia={mejor_distancia:.4f}")
    print(f"  → Umbral: {UMBRAL_DISTANCIA} | ¿Reconocido?: {mejor_distancia <= UMBRAL_DISTANCIA}")

    if mejor_distancia <= UMBRAL_DISTANCIA:
        return mejor_id, "ok"
    else:
        return None, f"Rostro no reconocido (distancia={mejor_distancia:.3f}, umbral={UMBRAL_DISTANCIA})"


# ══════════════════════════════════════════════════════════════
# SECCIÓN 5: RUTAS DE FLASK (las URLs del sistema)
# ══════════════════════════════════════════════════════════════
#
# Cada función con @app.route(...) es una "ruta": define qué
# pasa cuando el navegador visita esa URL.
#
# GET  → el navegador pide información (cargar una página)
# POST → el navegador envía información (enviar un formulario,
#         mandar una foto)
#
# EL MAPA DE RUTAS NOS SIRVE SEGÚN EL MOCKUP QUE HAYAMOS HECHO, YO ACÁ HICE ALGO BÁSICO
# COMO LOS WIREFRAMES DE SKILLNEST 
# MAPA DE RUTAS:
#   GET  /          → muestra la cámara
#   POST /reconocer → recibe foto, identifica, guarda en BD
#   GET  /alumnos   → lista de alumnos
#   GET  /asistencia → reporte del día
#   GET  /registrar → formulario para nuevo alumno
#   POST /registrar → procesa el formulario


# ── RUTA 1: Página principal ──────────────────────────────
@app.route("/")
def index():
    """
    GET /

    La página más simple: solo carga el template index.html,
    que tiene la cámara y el botón para capturar.
    """
    return render_template("index.html")


# ── RUTA 2: Reconocimiento facial ────────────────────────
@app.route("/reconocer", methods=["POST"])
def reconocer():
    """
    POST /reconocer

    Esta es la ruta más compleja e importante. La llama el
    JavaScript de index.html cuando alguien presiona el botón.

    FLUJO COMPLETO:
      1. Recibe la imagen en formato JSON (base64)
      2. Decodifica el base64 a bytes de imagen
      3. Llama a identificar_rostro() → obtiene alumno_id
      4. Busca al alumno en MySQL
      5. Verifica si ya marcó asistencia hoy
      6. Si no marcó, inserta un registro nuevo
      7. Responde con JSON (el JavaScript lo muestra en pantalla)

    ¿Por qué JSON y no HTML?
    Porque el JavaScript en el navegador hace la petición en
    segundo plano (sin recargar la página) y necesita datos
    simples para actualizar solo el resultado en pantalla.
    A esto se le llama AJAX.
    """
    # Obtener el JSON que envió el navegador
    datos = request.get_json()
    if not datos or "imagen" not in datos:
        return jsonify({"ok": False, "mensaje": "No se recibió ninguna imagen"})

    # La imagen viene como data URL: "data:image/jpeg;base64,/9j/4AAQ..."
    # Necesitamos solo la parte después de la coma (el base64 real)
    imagen_base64 = datos["imagen"].split(",")[1]
    imagen_bytes  = base64.b64decode(imagen_base64)

    # Intentar identificar el rostro
    alumno_id, mensaje = identificar_rostro(imagen_bytes)

    if alumno_id is None:
        # No se reconoció a nadie → devolver error
        return jsonify({"ok": False, "mensaje": mensaje})

    # Conectar a MySQL para guardar la asistencia
    conn = get_db()
    try:
        # Paso 1: obtener los datos del alumno reconocido
        with conn.cursor() as c:
            c.execute("SELECT * FROM alumnos WHERE id = %s", (alumno_id,))
            alumno = c.fetchone()

        if not alumno:
            return jsonify({"ok": False, "mensaje": "Alumno reconocido pero no está en la BD"})

        # Paso 2: verificar si ya marcó asistencia hoy
        # No queremos que el mismo alumno aparezca dos veces en un día
        with conn.cursor() as c:
            c.execute(
                "SELECT id FROM asistencias WHERE alumno_id = %s AND fecha = %s",
                (alumno_id, date.today())
            )
            ya_marco = c.fetchone()

        if ya_marco:
            return jsonify({
                "ok": True,
                "ya_registrado": True,
                "nombre": f"{alumno['nombre']} {alumno['apellido']}",
                "mensaje": "Ya registraste asistencia hoy"
            })

        # Paso 3: calcular el estado (presente o tarde)
        # Si llegó después de las 08:15, se marca como "tarde"
        hora_actual = datetime.now().time()
        hora_limite = datetime.strptime("08:15", "%H:%M").time()
        estado = "tarde" if hora_actual > hora_limite else "presente"

        # Paso 4: insertar el registro de asistencia
        # %s es un placeholder → PyMySQL reemplaza con el valor real
        # Esto evita inyección SQL (un tipo de ataque muy común)
        with conn.cursor() as c:
            c.execute(
                "INSERT INTO asistencias (alumno_id, fecha, hora, estado) VALUES (%s, %s, %s, %s)",
                (alumno_id, date.today(), hora_actual, estado)
            )
        conn.commit()  # ← sin commit() los cambios NO se guardan

        # Paso 5: responder con los datos para mostrar en pantalla
        return jsonify({
            "ok": True,
            "ya_registrado": False,
            "nombre": f"{alumno['nombre']} {alumno['apellido']}",
            "curso": alumno["curso"],
            "estado": estado,
            "hora": hora_actual.strftime("%H:%M"),
            "mensaje": f"¡Asistencia registrada! Estado: {estado}"
        })

    finally:
        # finally se ejecuta SIEMPRE, aunque haya un error
        # Así garantizamos que la conexión se cierra
        conn.close()


# ── RUTA 3: Lista de alumnos ──────────────────────────────
@app.route("/alumnos")
def alumnos():
    """
    GET /alumnos

    Consulta todos los alumnos en MySQL y los pasa al template.
    En el HTML, Jinja2 los recorre con:
        {% for alumno in alumnos %}
            {{ alumno.nombre }}
        {% endfor %}
    """
    conn = get_db()
    try:
        with conn.cursor() as c:
            # ORDER BY ordena los resultados alfabéticamente
            c.execute("SELECT * FROM alumnos ORDER BY apellido, nombre")
            lista = c.fetchall()  # fetchall() trae TODAS las filas
    finally:
        conn.close()

    # render_template busca el archivo en la carpeta templates/
    # y le pasa los datos como variables que Jinja2 puede usar
    return render_template("alumnos.html", alumnos=lista)


# ── RUTA 4: Reporte de asistencia ────────────────────────
@app.route("/asistencia")
def asistencia():
    """
    GET /asistencia
    GET /asistencia?fecha=2025-03-15  (filtrando por fecha)

    request.args.get("fecha") lee el parámetro ?fecha= de la URL.
    Si no viene, usa la fecha de hoy por defecto.

    La consulta SQL usa JOIN para combinar dos tablas:
    asistencias tiene el alumno_id, pero no el nombre.
    alumnos tiene el nombre, pero no la hora de entrada.
    Con JOIN las unimos y obtenemos todo en una sola consulta.
    """
    # Leer el parámetro ?fecha= de la URL, o usar hoy por defecto
    fecha = request.args.get("fecha", date.today().isoformat())

    conn = get_db()
    try:
        with conn.cursor() as c:
            # JOIN une las tablas por la columna en común (alumno_id = id)
            # Así obtenemos nombre, apellido, curso, hora y estado en una sola consulta
            c.execute("""
                SELECT
                    a.nombre,
                    a.apellido,
                    a.curso,
                    s.hora,
                    s.estado,
                    s.fecha
                FROM asistencias s
                JOIN alumnos a ON s.alumno_id = a.id
                WHERE s.fecha = %s
                ORDER BY s.hora
            """, (fecha,))
            registros = c.fetchall()
    finally:
        conn.close()

    return render_template("asistencia.html", registros=registros, fecha=fecha)


# ── RUTA 5: Registrar alumno nuevo ───────────────────────
@app.route("/registrar", methods=["GET", "POST"])
def registrar_alumno():
    """
    GET  /registrar → muestra el formulario vacío
    POST /registrar → procesa el formulario y guarda en BD

    Una sola URL maneja dos métodos HTTP distintos.
    Esto es un patrón muy común en Flask:
      if request.method == "GET":  → mostrar formulario
      else (POST):                 → procesar datos

    FLUJO DEL POST:
      1. Leer los campos del formulario
      2. Validar que no estén vacíos
      3. Insertar alumno en MySQL → obtenemos su id automático
      4. Guardar la foto como "{id}.jpg" en imagenes_conocidas/
      5. Recargar los rostros en memoria (para incluir al nuevo)
      6. Redirigir a /alumnos con mensaje de éxito
    """
    if request.method == "GET":
        return render_template("registrar.html")

    # Leer los campos del formulario
    # .strip() elimina espacios al inicio y al final
    nombre   = request.form.get("nombre",   "").strip()
    apellido = request.form.get("apellido", "").strip()
    rut      = request.form.get("rut",      "").strip()
    curso    = request.form.get("curso",    "").strip()
    foto     = request.files.get("foto")   # el archivo subido

    # Validación básica: todos los campos son obligatorios
    if not all([nombre, apellido, rut, curso]):
        flash("Todos los campos son obligatorios.")
        return render_template("registrar.html")

    conn = get_db()
    try:
        # Insertar el alumno en la base de datos
        # No ponemos el id porque MySQL lo genera automáticamente (AUTO_INCREMENT)
        with conn.cursor() as c:
            c.execute(
                "INSERT INTO alumnos (nombre, apellido, rut, curso) VALUES (%s, %s, %s, %s)",
                (nombre, apellido, rut, curso)
            )
            # c.lastrowid da el id que MySQL asignó automáticamente
            alumno_id = c.lastrowid
        conn.commit()

        # Guardar la foto si se subió una
        if foto and foto.filename:
            # secure_filename limpia el nombre: "foto del alumno.JPG" → "foto_del_alumno.JPG"
            ext = secure_filename(foto.filename).rsplit(".", 1)[-1].lower()
            if ext in EXTENSIONES_OK:
                # Guardar como "{id}.jpg" para que cargar_rostros() lo encuentre
                ruta_foto = os.path.join(CARPETA_IMAGENES, f"{alumno_id}.{ext}")
                foto.save(ruta_foto)

                # Actualizar la ruta en la base de datos
                with conn.cursor() as c:
                    c.execute(
                        "UPDATE alumnos SET foto_path = %s WHERE id = %s",
                        (f"{alumno_id}.{ext}", alumno_id)
                    )
                conn.commit()

        # Recargar TODOS los rostros (incluyendo el nuevo)
        # Esto tarda unos segundos porque procesa las imágenes con DeepFace
        cargar_rostros()

        flash(f"✅ Alumno {nombre} {apellido} registrado correctamente.")
        return redirect(url_for("alumnos"))

    except pymysql.err.IntegrityError:
        # IntegrityError ocurre cuando violamos una restricción de la BD,
        # en este caso el UNIQUE en el RUT (no pueden repetirse)
        flash("❌ Ese RUT ya está registrado en el sistema.")
        return render_template("registrar.html")

    finally:
        conn.close()


# ══════════════════════════════════════════════════════════════
# SECCIÓN 6: PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════
#
# Este bloque solo se ejecuta cuando corres el archivo directamente:
#   python server.py  ← se ejecuta
#
# NO se ejecuta si otro archivo importa este módulo:
#   from server import app  ← NO se ejecuta
#
# Esto es importante para frameworks de producción como Gunicorn
# que importan la app en vez de ejecutar el archivo directamente.

if __name__ == "__main__":
    # Crear la carpeta de imágenes si no existe
    os.makedirs(CARPETA_IMAGENES, exist_ok=True)

    # Cargar todos los rostros conocidos ANTES de abrir el servidor.
    # Si no hacemos esto, el primer reconocimiento siempre fallaría.
    print("Cargando rostros conocidos...")
    cargar_rostros()

    print("Servidor listo en http://localhost:5000")
    print("Presiona Ctrl+C para detenerlo.\n")

    # debug=True  → recarga el servidor automáticamente cuando editas el código
    #               muestra errores detallados en el navegador
    #               ⚠️ NUNCA uses debug=True en producción (es un riesgo de seguridad)
    # host="0.0.0.0" → acepta conexiones desde cualquier dispositivo en la red local
    #                   (útil para probar desde el celular)
    app.run(debug=True, host="0.0.0.0", port=5000)
