# Sistema de Asistencia con Reconocimiento Facial
### TensorFlow + RetinaFace + ArcFace + Flask + MySQL

---

Hola! Este es tu primer proyecto real de inteligencia artificial aplicada.
No es un tutorial con datos inventados — es un sistema que funciona de verdad
y que podrías instalar en un colegio real.

Antes de tocar el código, tómate 5 minutos para entender qué está pasando.

---

## ¿Qué hace este sistema, en palabras simples?

Imagina que eres el sistema. Esto es lo que haces:

1. Tienes memorizadas las caras de todos los alumnos del colegio
2. Un alumno se para frente a la cámara
3. Capturas una foto de su cara y la conviertes en una lista de 512 números
4. Comparas esa lista contra las listas que tienes memorizadas
5. Si encuentras una lista muy parecida → reconociste a alguien
6. Anotas su nombre, la hora y si llegó a tiempo en la base de datos

Eso es todo. El "reconocimiento facial" no es magia — es matemática: comparar
listas de números y ver cuáles son más parecidas entre sí.

---

## Los archivos del proyecto

```
asistencia_tf/
│
├── server.py               ← EL MÁS IMPORTANTE. Todo el backend está aquí:
│                             conexión a la BD, reconocimiento facial y rutas Flask.
│                             Léelo de arriba a abajo, tiene comentarios en cada línea.
│
├── db.sql                  ← El script que crea la base de datos.
│                             Ejecútalo una vez antes de arrancar el servidor.
│
│
├── imagenes_conocidas/     ← Aquí van las fotos de los alumnos.
│                             Cada foto se llama con el ID del alumno: "3.jpg", "12.jpg"
│                             El sistema las lee al iniciar.
│
└── templates/              ← Los archivos HTML que ve el usuario
    ├── base.html           ← La "plantilla madre": navbar y estructura común
    ├── index.html          ← La página con la cámara web
    ├── alumnos.html        ← Lista de todos los alumnos registrados
    ├── asistencia.html     ← Reporte del día con horas y estados
    └── registrar.html      ← Formulario para agregar un alumno nuevo
```

---

## Instalación paso a paso

### Requisitos previos
- Python 3.11 (no 3.12, no 3.13 — TensorFlow todavía no los soporta bien)
- MySQL instalado y corriendo
- pipenv instalado (`pip install pipenv`)

### 1. Instalar Python 3.11 (si no lo tienes)

En Windows, abre PowerShell y ejecuta:
```powershell
winget install -e --id Python.Python.3.11
```
Cierra y vuelve a abrir PowerShell para que tome efecto.

### 2. Crear el entorno virtual

ES IMPORTANTE PORQUE NECESITAMOS USAR LA VERSION 3.11 DE PYTHON PARA QUE ESTO FUNCIONE

```powershell
# Entrar a la carpeta del proyecto
cd ruta\al\proyecto\asistencia_tf

# Crear el entorno con Python 3.11
pipenv --python 3.11

# Instalar las dependencias
# (deepface ya incluye retinaface internamente — no lo instales por separado)
pipenv install flask pymysql deepface numpy opencv-python werkzeug tf-keras
```

> ⚠️ La primera vez demora MUUUUCHO (de 10 a 20 minutos! ojo) (descarga TensorFlow, ~500 MB).
> Mientras esperas, pasa al paso 3.

### 3. Crear la base de datos

Abre MySQL Workbench y ejecuta el archivo `db.sql`.
O desde la terminal:
```powershell
mysql -u root -p < db.sql
```

Luego abre `server.py` y cambia la contraseña en la función `get_db()`:
```python
password = "root",
```

### 4. Arrancar el servidor

```powershell
pipenv shell
python server.py
```

Abre el navegador en **http://localhost:5000**

La primera vez que se inicia, el servidor descarga los pesos del modelo ArcFace.
Verás mensajes como `Downloading arcface_weights.h5...`. Es normal, espera.
La segunda vez arranca en segundos.

---

## Las rutas del servidor (el "mapa" de la aplicación)

| Método | URL | ¿Qué hace? |
|--------|-----|------------|
| GET | `/` | Muestra la cámara para marcar asistencia |
| POST | `/reconocer` | Recibe la foto, identifica y anota en la BD |
| GET | `/alumnos` | Lista todos los alumnos registrados |
| GET | `/asistencia` | Reporte de asistencia del día |
| GET | `/registrar` | Muestra el formulario de nuevo alumno |
| POST | `/registrar` | Guarda el nuevo alumno en la BD |

---

## ¿Cómo funciona el reconocimiento facial por dentro?

Hay tres tecnologías trabajando juntas:

**RetinaFace** — el detector
Recibe una imagen completa y encuentra dónde está la cara dentro de ella.
También "alinea" el rostro: lo rota y escala para que siempre quede
en la misma posición, sin importar cómo se paró la persona. Esto hace
que el reconocimiento sea más preciso.

**ArcFace** — el convertidor
Toma el rostro alineado y lo convierte en una lista de 512 números
llamada "embedding". Cada número representa una característica abstracta
de la cara. No son cosas como "color de ojos" o "largo de nariz" — son
patrones que la red aprendió sola entrenando con millones de fotos.

**Distancia coseno** — el comparador
Cuando queremos saber si dos caras son la misma persona, calculamos
qué tan parecidas son sus listas de 512 números. Usamos la "distancia
coseno" que mide el ángulo entre los dos vectores. Si el ángulo es
pequeño (distancia < 0.40), son la misma persona.

```
Cámara                  RetinaFace              ArcFace
┌─────────┐   imagen    ┌──────────┐  rostro    ┌──────────┐
│  👤     │ ──────────→ │ detecta  │ ─────────→ │ convierte│
│         │             │ el rostro│            │ a 512 nºs│
└─────────┘             └──────────┘            └────┬─────┘
                                                     │ embedding
                                                     ▼
                                              ┌──────────────┐
                                              │  comparar    │
                                              │  con los     │
                                              │  conocidos   │
                                              └──────┬───────┘
                                                     │
                                          distancia < 0.40?
                                            ┌────────┴────────┐
                                           SÍ                NO
                                            │                 │
                                     ✅ reconocido     ❌ desconocido
                                     guardar en BD
```

---

## Cosas para experimentar

Una vez que tengas el proyecto corriendo, prueba estas ideas para entender
mejor cómo funciona:

**Experimento 1 — Jugar con el umbral**
En `server.py` busca `UMBRAL_DISTANCIA = 0.40` y cámbialo:
- Ponlo en `0.20` → ¿qué pasa? ¿Es más difícil que te reconozcan?
- Ponlo en `0.60` → ¿y ahora? ¿Podría confundirte con otro?
¿Cuál sería el valor ideal para un colegio real?

**Experimento 2 — Ver la distancia en tiempo real**
El servidor ya imprime la distancia en la terminal cada vez que alguien
se para frente a la cámara. Mira esos números mientras:
- Te acercas y alejas de la cámara
- Te pones de lado
- Cambias la iluminación de la habitación
¿Cómo afecta cada cosa a la distancia calculada?

**Experimento 3 — Cambiar el detector**
En las llamadas a `DeepFace.represent()`, cambia `detector_backend`:
- `"retinaface"` → el que usamos ahora (más preciso, más lento)
- `"opencv"`     → más rápido, menos preciso
- `"mtcnn"`      → bueno para múltiples caras en la misma imagen
¿Notas diferencia en velocidad? ¿Y en precisión?

**Experimento 4 — Registrar desde la cámara**
Ahora mismo, para registrar un alumno hay que subir una foto guardada.
¿Cómo harías para tomar la foto directamente desde la cámara en el
formulario de registro? Pista: el código JavaScript en `index.html`
ya captura imágenes de la cámara, podrías reutilizarlo.

---

## Preguntas para pensar (sin buscar la respuesta en Google)

Estas preguntas no tienen una respuesta de una línea. Son para que
pienses en los problemas reales que tienen los sistemas así:

**Sobre el diseño:**
- ¿Qué pasa si apagamos el servidor? Los embeddings están en RAM...
  ¿Se pierden? ¿Cómo lo solucionarías?
- Ahora mismo los embeddings se calculan al iniciar desde las fotos.
  ¿Sería mejor guardarlos en MySQL como texto? ¿Qué ventajas tendría?
- ¿Qué pasa si hay 1.000 alumnos? ¿Sigue siendo eficiente comparar
  uno por uno en un loop?

**Sobre la seguridad:**
- ¿Podría alguien engañar al sistema con una foto impresa?
- ¿Qué información sensible estamos guardando? ¿Quién debería
  tener acceso a ella?
- La clave secreta de Flask está en el código. ¿Por qué es un problema?
  ¿Cómo se soluciona en proyectos reales?

**Sobre la precisión:**
- ¿Qué pasa con gemelos idénticos?
- ¿El sistema funciona igual de bien con todas las personas?
  (Busca "sesgo en reconocimiento facial" para reflexionar sobre esto)
- ¿Cómo probarías que el sistema es lo suficientemente preciso antes
  de usarlo en un colegio real?

**Sobre la experiencia del usuario:**
- ¿Qué pasa si un alumno no tiene foto registrada? ¿Cómo se marca
  su asistencia?
- ¿Cómo avisarías al profesor si un alumno lleva 3 días sin marcar?
- ¿Debería el sistema funcionar aunque internet esté caído?

---

## Ideas para seguir desarrollando

Si quieres llevar el proyecto más lejos, acá hay ideas ordenadas de
más fácil a más difícil:

**Nivel fácil — sin cambiar la lógica principal:**
- [ ] Agregar CSS para que se vea mejor 
- [ ] Agregar un botón para eliminar un alumno
- [ ] Mostrar cuántos alumnos asistieron cada día en la página de reporte
- [ ] Agregar un campo "email del apoderado" en la tabla de alumnos

**Nivel medio — requiere entender el código:**
- [ ] Guardar los embeddings en MySQL para no recalcularlos cada vez
- [ ] Reconocimiento en tiempo real (sin presionar botón) usando
      `setInterval()` en JavaScript
- [ ] Exportar el reporte de asistencia a Excel (librería `openpyxl`)
- [ ] Agregar un login para el profesor 
- [ ] Enviar un email al apoderado si el alumno llega tarde (`smtplib`)

**Nivel difícil — proyectos de mayor escala:**
- [ ] Hacer que funcione con múltiples cámaras al mismo tiempo
- [ ] Crear una API REST completa (sin templates HTML, solo JSON)
      para que una app móvil se conecte
- [ ] Detectar si la persona está mirando a la cámara o usó una foto
      (anti-spoofing — busca `deepface antispoofing`)
- [ ] Separar el proyecto en la arquitectura MVC con carpetas
      controllers/, models/, services/

---

## Errores comunes y cómo solucionarlos

**"No module named tf_keras"**
```powershell
pipenv run pip install tf-keras
```

**"No se detectó ningún rostro"**
- La foto tiene poca luz o el rostro está muy de lado
- La foto es muy pequeña (menos de 100x100 px)
- Prueba con otra foto más clara y de frente

**"El RUT ya existe"**
- Estás tratando de registrar dos veces al mismo alumno
- Ve a la lista de alumnos y verifica si ya está registrado

**"Access denied for user 'root'"**
- Tu contraseña de MySQL está mal en `server.py`
- Busca la función `get_db()` y corrígela

**El servidor arranca pero la cámara no aparece**
**La cámara no aparece en el navegador**
El navegador bloqueó el acceso. Asegúrate de entrar por
`http://localhost:5000` (no por una IP directa). También verifica
que ninguna otra app esté usando la cámara (Zoom, Teams, etc.).
Y también estar ingresando con un NAVEGADOR no con el visualizador
 de visual studio code, para que te pida la autorización de la cámara

---

## Diferencia entre este proyecto y la versión con face_recognition

Si viste el proyecto hermano que usa la librería `face_recognition`,
aquí está la diferencia técnica:

| | face_recognition | Este proyecto |
|---|---|---|
| ¿Cómo detecta el rostro? | HOG / CNN de dlib | **RetinaFace** |
| ¿Cómo describe el rostro? | Red ResNet de dlib | **ArcFace (TensorFlow)** |
| Tamaño del embedding | 128 números | **512 números** |
| Cómo compara | Distancia euclidiana | **Distancia coseno** |
| Peso de instalación | ~100 MB | ~500 MB |
| Precisión general | Buena | Mejor |
| Velocidad en CPU | Más rápido | Más lento |

Ninguno es "mejor" — depende del caso de uso. Para una demo en clase,
ambos funcionan. Para un sistema real en producción, ArcFace es el
estándar de la industria.

