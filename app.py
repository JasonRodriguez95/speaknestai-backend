import os
import re
import json
import time
import tempfile
import logging
from collections import defaultdict, deque
from functools import wraps
from threading import Lock

from flask import Flask, request, jsonify, g
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI

import httpx
import firebase_admin
from firebase_admin import auth as fb_auth, credentials, firestore
try:
    from google.cloud.firestore_v1.base_query import FieldFilter
except ImportError:  # versiones antiguas de google-cloud-firestore
    FieldFilter = None

def _where(col, field, op, value):
    return col.where(filter=FieldFilter(field, op, value)) if FieldFilter else col.where(field, op, value)

# --- Ambiente ---
# APP_ENV=development -> carga server/.env.development (local, con la clave de OpenAI de pruebas)
# APP_ENV=production  -> (por defecto) usa las variables de Render; .env solo si existe
APP_ENV = os.getenv("APP_ENV", "production").strip().lower()
_here = os.path.dirname(os.path.abspath(__file__))
if APP_ENV == "development":
    load_dotenv(os.path.join(_here, ".env.development"))
load_dotenv(os.path.join(_here, ".env"))  # respaldo; no sobrescribe variables ya definidas
IS_DEV = APP_ENV == "development"
logging.basicConfig(level=logging.DEBUG if IS_DEV else logging.INFO)
log = logging.getLogger("speaknest")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB por petición

# --- CORS: solo los dominios propios ---
PROD_ORIGINS = [
    "https://speaknestai.com",
    "https://www.speaknestai.com",
    "https://speaknestai.web.app",
    "https://speaknestai.firebaseapp.com",
]
DEV_ORIGINS = ["http://localhost:5000", "http://127.0.0.1:5000", "http://localhost:4173"]
DEFAULT_ORIGINS = ",".join(PROD_ORIGINS + (DEV_ORIGINS if IS_DEV else []))
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
CORS(app, origins=ALLOWED_ORIGINS, allow_headers=["Authorization", "Content-Type"], methods=["POST", "OPTIONS", "GET"])

# --- Proveedor de IA ---
# AI_PROVIDER=openai (por defecto, producción): Whisper transcribe y gpt-4o-mini responde.
# AI_PROVIDER=gemini (desarrollo): Gemini ESCUCHA el audio original (sin transcribir) y evalúa
#                    la pronunciación real, con correcciones palabra por palabra.
AI_PROVIDER = os.getenv("AI_PROVIDER", "openai").strip().lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash,gemini-3.8-flash,gemini-flash-latest").split(",") if m.strip()]

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key) if api_key else None
if AI_PROVIDER == "gemini":
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("AI_PROVIDER=gemini requiere GEMINI_API_KEY")
elif not client:
    raise ValueError("No OPENAI_API_KEY found in environment variables")


class AIUnavailable(Exception):
    """El proveedor de IA rechazó la petición (sin saldo, clave inválida)."""


class AIBusy(AIUnavailable):
    """El proveedor está saturado temporalmente."""


def gemini_generate(parts, json_mode=False, timeout=60):
    """Llama a Gemini (REST). parts: lista de partes (texto y/o audio). Prueba varios modelos si uno está saturado."""
    import httpx
    body = {"contents": [{"parts": parts}]}
    if json_mode:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    headers = {"x-goog-api-key": os.getenv("GEMINI_API_KEY", ""), "Content-Type": "application/json"}
    last = None
    import time as _time
    for attempt, model in enumerate(GEMINI_MODELS * 2):  # dos rondas: los picos de demanda suelen ser cortos
        if attempt == len(GEMINI_MODELS):
            _time.sleep(2)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            r = httpx.post(url, headers=headers, json=body, timeout=timeout)
        except httpx.HTTPError as e:
            last = f"{model}: {type(e).__name__}"
            continue
        if r.status_code in (429, 500, 503, 504, 404):
            last = f"{model}: HTTP {r.status_code}"
            continue
        if r.status_code in (401, 403):
            raise AIUnavailable(f"Gemini {r.status_code}: {r.text[:200]}")
        r.raise_for_status()
        data = r.json()
        try:
            out = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
        except (KeyError, IndexError):
            last = f"{model}: respuesta vacía"
            continue
        log.info(f"Gemini {model} OK")
        return out
    raise AIBusy(f"Gemini saturado: {last}")


def parse_json(text):
    """Extrae un objeto JSON aunque venga envuelto en ```json ... ```."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        return json.loads(m.group(0)) if m else {}


def audio_part(audio_data, filename="", mimetype=""):
    import base64 as _b64
    mime = (mimetype or "").split(";")[0].strip()
    if not mime.startswith("audio/"):
        ext = (filename or "").rsplit(".", 1)[-1].lower()
        mime = {"mp4": "audio/mp4", "m4a": "audio/mp4", "ogg": "audio/ogg", "wav": "audio/wav", "mp3": "audio/mpeg"}.get(ext, "audio/webm")
    return {"inline_data": {"mime_type": mime, "data": _b64.b64encode(audio_data).decode()}}


def clean_corrections(items, limit):
    out = []
    for c in (items or [])[:limit]:
        if not isinstance(c, dict):
            continue
        word = str(c.get("word", "")).strip()[:80]
        better = str(c.get("better", "")).strip()[:200]
        tip = str(c.get("tip_es", "")).strip()[:300]
        if word and (tip or better):
            out.append({"word": word, "heard_as": str(c.get("heard_as", "")).strip()[:80], "tip_es": tip, "better": better})
    return out


def generate_json(prompt, max_tokens=4000, timeout=90):
    """Genera un objeto JSON (sin audio) con el proveedor configurado."""
    if AI_PROVIDER == "gemini":
        return parse_json(gemini_generate([{"text": prompt}], json_mode=True, timeout=timeout))
    import openai
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
        raise AIUnavailable(f"OpenAI auth: {e}") from e
    except openai.RateLimitError as e:
        raise AIUnavailable(f"OpenAI cuota/límite: {e}") from e
    return parse_json(response.choices[0].message.content or "{}")


def generate_text(prompt, max_tokens=500):
    """Genera texto (sin audio) con el proveedor configurado."""
    if AI_PROVIDER == "gemini":
        return gemini_generate([{"text": prompt}])
    import openai
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
    except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
        raise AIUnavailable(f"OpenAI auth: {e}") from e
    except openai.RateLimitError as e:
        raise AIUnavailable(f"OpenAI cuota/límite: {e}") from e
    return (response.choices[0].message.content or "").strip()


ENCOURAGEMENT_ES = ("Continúa con el curso de SpeakNest AI, para mejorar cada día más y aprender reglas gramaticales "
                    "y pronunciación, este curso está en el área Lessons. ¿Qué te parece si practicamos otro texto?")


def gemini_pronunciation(audio_data, filename, mimetype, level, reference):
    """Gemini escucha la lectura y devuelve nota + correcciones concretas."""
    target = f'The learner was asked to read this exact text aloud: "{reference}".' if reference else "The learner read a short English text."
    prompt = f"""You are an expert English pronunciation coach for Spanish speakers (Colombia).
LISTEN carefully to the attached audio of the learner. Never assume the audio matches the text: judge only what you actually hear.
{target}
Learner level: {level}. {PRONUNCIATION_STRICTNESS[level]}
Focus on real problems you hear: vowel sounds (ship/sheep), th, final consonants, -ed and -s endings, word stress, silent letters, rhythm and intonation.
Return ONLY a JSON object with exactly these keys:
{{
 "heard": "exactly what the learner said (in English, as you heard it)",
 "score": integer 0-10 (0 = unintelligible or not English, 10 = native-like),
 "summary_es": "1-2 short, warm sentences in Spanish about the reading",
 "corrections": [ {{"word": "word or short phrase from the text", "heard_as": "how it sounded (approximate spelling)", "tip_es": "concrete tip in Spanish on how to place mouth/tongue or which syllable to stress", "better": "how to say it, e.g. a simple phonetic hint like THUR-sty or a model phrase"}} ],
 "practice_en": "one short English practice phrase targeting the main problem"
}}
Give 1 to 4 corrections ordered by importance (empty list only if the pronunciation is truly excellent). Do not use asterisks."""
    data = parse_json(gemini_generate([audio_part(audio_data, filename, mimetype), {"text": prompt}], json_mode=True, timeout=45))
    heard = str(data.get("heard", "")).strip()
    try:
        score = max(0, min(10, int(round(float(data.get("score", 0))))))
    except (TypeError, ValueError):
        score = 0
    corrections = clean_corrections(data.get("corrections"), 4)
    summary = str(data.get("summary_es", "")).strip() or "¡Buen esfuerzo!"
    parts = [{"text": f"{summary} Tu pronunciación tiene un puntaje de {score}/10.", "lang": "es", "duration": 0}]
    if corrections:
        c = corrections[0]
        tip = c["tip_es"] or f"Practica la palabra '{c['word']}'."
        parts.append({"text": tip, "lang": "es", "duration": 0})
    practice = str(data.get("practice_en", "")).strip()
    if practice:
        parts.append({"text": practice, "lang": "en", "duration": 0})
    parts.append({"text": ENCOURAGEMENT_ES, "lang": "es", "duration": 0})
    return {"feedback": parts, "transcript": heard, "score": score, "corrections": corrections}


def gemini_conversation(audio_data, filename, mimetype, scenario_desc, last_question, level):
    """Gemini escucha la respuesta del alumno, continúa la conversación y señala errores de pronunciación."""
    context = f'Your last question was: "{last_question}".' if last_question else ""
    prompt = f"""You are a conversation partner in this role-play: {scenario_desc}
The user is the customer or participant, not the service provider. {context}
Level guidance: {LEVEL_STYLES[level]}
LISTEN to the attached audio of the learner speaking English. Understand what they really said (do not invent).
Return ONLY a JSON object with exactly these keys:
{{
 "heard": "what the learner said, in English, as you heard it",
 "reply_en": "your natural reply in English (1-2 short sentences) that ALWAYS ends with a question to continue",
 "help_es": "optional short help in Spanish (translation or a suggested answer), or empty string",
 "pronunciation": [ {{"word": "word the learner said", "heard_as": "how it sounded", "tip_es": "short tip in Spanish", "better": "how to say it"}} ]
}}
"pronunciation": at most 2 items, only for clear mistakes that hurt understanding; empty list if none.
If the audio is silent or unintelligible, set "heard" to "" and politely ask them to repeat in reply_en. Do not use asterisks."""
    data = parse_json(gemini_generate([audio_part(audio_data, filename, mimetype), {"text": prompt}], json_mode=True, timeout=45))
    reply = str(data.get("reply_en", "")).strip()
    if not reply:
        raise ValueError("Respuesta de Gemini sin reply_en")
    parts = [{"text": reply, "lang": "en", "duration": 0}]
    help_es = str(data.get("help_es", "")).strip()
    if help_es:
        parts.append({"text": help_es, "lang": "es", "duration": 0})
    return {"response": parts, "transcript": str(data.get("heard", "")).strip(),
            "corrections": clean_corrections(data.get("pronunciation"), 2)}


AI_BUSY_MSG = "La IA está muy ocupada en este momento. Intenta de nuevo en unos segundos."
AI_UNAVAILABLE_MSG = "El servicio de IA no está disponible en este momento (saldo o configuración). Avísale al administrador."

# --- Firebase Admin ---
# En Render: variable FIREBASE_SERVICE_ACCOUNT_JSON con el contenido completo del JSON.
# En local: GOOGLE_APPLICATION_CREDENTIALS apuntando al archivo.
def _init_firebase():
    sa_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
    if sa_json:
        cred = credentials.Certificate(json.loads(sa_json))
    else:
        path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "firebase_service_account.json")
        if not os.path.isabs(path):
            path = os.path.join(_here, path)
        cred = credentials.Certificate(path) if os.path.exists(path) else credentials.ApplicationDefault()
    firebase_admin.initialize_app(cred)

_init_firebase()
_db = None

def get_db():
    global _db
    if _db is None:
        _db = firestore.client()
    return _db

# Administradores: correos separados por coma (variable de entorno en Render)
ADMIN_EMAILS = {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "leonesjeisson@gmail.com").split(",") if e.strip()}

def _is_admin(claims):
    return (claims.get("email") or "").lower() in ADMIN_EMAILS

# --- Límite de uso por usuario (peticiones a la IA) ---
RATE_LIMIT = int(os.getenv("RATE_LIMIT_REQUESTS", "40"))
RATE_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "600"))
_rate_hits = defaultdict(deque)
_rate_lock = Lock()

def _rate_limited(uid):
    now = time.time()
    with _rate_lock:
        hits = _rate_hits[uid]
        while hits and now - hits[0] > RATE_WINDOW:
            hits.popleft()
        if len(hits) >= RATE_LIMIT:
            return True
        hits.append(now)
        return False

VALID_SCENARIOS = {"restaurant", "library", "cinema", "airport", "park", "friends"}

# Estilo de la IA por nivel (MCER) — el frontend envía "level"; si falta, se usa B1.
LEVEL_STYLES = {
    "A1": "The learner is a total beginner (CEFR A1). Use very short sentences (max 8 words), present simple, the most common 500 words, and speak slowly and clearly. ALWAYS add an [es] line translating your sentence and suggesting a simple answer.",
    "A2": "The learner is elementary (CEFR A2). Use short simple sentences, present/past simple and 'going to', everyday vocabulary. Add an [es] line with a hint when a word may be new.",
    "B1": "The learner is intermediate (CEFR B1). Use natural everyday English with common connectors and some phrasal verbs. Ask for reasons and opinions. Add [es] only to explain a difficult word or expression.",
    "B2": "The learner is upper-intermediate (CEFR B2). Use fluent natural English, varied tenses, occasional idioms. Ask follow-up questions that require explanation. Use [es] rarely, only for idioms.",
    "B2+": "The learner is advanced upper-intermediate (B2+). Speak at natural speed with phrasal verbs, idioms and collocations. Push the learner to elaborate and justify. If they make a mistake, add a brief friendly correction in English. Avoid Spanish unless strictly needed.",
    "C1": "The learner is advanced (CEFR C1). Use sophisticated, nuanced English, abstract topics and precise vocabulary. Briefly correct subtle mistakes in English and suggest a more natural phrasing. Do not use Spanish.",
    "SBL": "The learner competes in the Super Bilingual League (near-native, C2). Speak like a native professional: idiomatic, fast, witty. Challenge their arguments, ask hypothetical and debate questions, and point out any unnatural phrasing in English. Never use Spanish.",
}
PRONUNCIATION_STRICTNESS = {
    "A1": "Be very encouraging; reward intelligibility over accent. A clearly understandable reading deserves 7+.",
    "A2": "Be encouraging; focus on the 1-2 sounds that most affect understanding.",
    "B1": "Balance encouragement and accuracy; consider word stress and linking.",
    "B2": "Be fairly demanding: evaluate stress, rhythm, linking and intonation.",
    "B2+": "Be demanding: evaluate connected speech, weak forms and intonation patterns.",
    "C1": "Be strict: only near-native rhythm, stress and intonation deserve 9+.",
    "SBL": "Be very strict, like a native-speaker coach: comment on subtle vowel quality, reductions and prosody.",
}

def get_level(value):
    v = str(value or "").strip().upper()
    return v if v in LEVEL_STYLES else "B1"

def clean_role(value):
    """Descripción de escenario personalizada (escenarios por nivel), limitada en longitud."""
    v = re.sub(r"[\r\n]+", " ", str(value or "")).strip()
    return v[:300]
MAX_TEXT_LEN = 400

def _verify_token():
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None
    try:
        return fb_auth.verify_id_token(header[7:], check_revoked=True)
    except Exception as e:
        log.info("Token inválido: %s", e)
        return None

def require_user(f):
    """Exige un usuario de Firebase válido y habilitado (las cuentas las crea el admin)."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if request.method == "OPTIONS":
            return "", 204
        claims = _verify_token()
        if not claims:
            return error_response("Sesión no válida. Vuelve a iniciar sesión.", 401)
        if _rate_limited(claims["uid"]):
            return error_response("Has hecho muchas solicitudes seguidas. Espera unos minutos.", 429)
        if not _is_admin(claims):
            blocked = access_blocked(claims["uid"])
            if blocked == "expired":
                return error_response("Tu plan venció. Renuévalo en la página de planes para seguir practicando.", 402)
            if blocked == "no_plan":
                return error_response("Tu cuenta no tiene un plan activo. Adquiere uno en la página de planes.", 402)
        g.user = claims
        return f(*args, **kwargs)
    return wrapper

_sub_cache = {}

# Las cuentas creadas antes de esta fecha (alumnos existentes, sin plan registrado) conservan el acceso.
# Las posteriores necesitan un plan pagado o haber sido creadas por el administrador.
LEGACY_CUTOFF = os.getenv("LEGACY_ACCOUNTS_BEFORE", "2026-12-01")

def access_blocked(uid):
    """None si puede usar la app; "expired" si el plan venció; "no_plan" si es una cuenta nueva sin plan (caché de 5 min)."""
    now = time.time()
    cached = _sub_cache.get(uid)
    if cached and now - cached[0] < 300:
        return cached[1]
    result = None
    try:
        from datetime import date, datetime, timezone
        data = get_db().collection("users").document(uid).get().to_dict() or {}
        until = (data.get("subscription") or {}).get("until")
        if until:
            if str(until) < date.today().isoformat():
                result = "expired"
        elif data.get("createdBy") != "admin":
            created_ms = fb_auth.get_user(uid).user_metadata.creation_timestamp or 0
            created = datetime.fromtimestamp(created_ms / 1000, tz=timezone.utc).date().isoformat()
            if created >= LEGACY_CUTOFF:
                result = "no_plan"
    except Exception as e:
        log.warning(f"No se pudo verificar la suscripción de {uid}: {e}")
    _sub_cache[uid] = (now, result)
    return result

def require_admin(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if request.method == "OPTIONS":
            return "", 204
        claims = _verify_token()
        if not claims or not _is_admin(claims):
            return jsonify({"success": False, "message": "No autorizado"}), 403
        g.user = claims
        return f(*args, **kwargs)
    return wrapper

def extract_segments(text):
    """Extract segments marked with [es] or [en]"""
    pattern = r'\[(es|en)\](.*?)(?=\[|$)'  # Expresión regular para capturar [en] o [es]
    segments = re.findall(pattern, text, re.DOTALL)
    return [(lang, text.strip()) for lang, text in segments if text.strip()]

def error_response(message, status_code=400):
    return jsonify({
        'success': False,
        'response': [{'text': f'[color=ff0000]{message}[/color]', 'lang': 'es', 'duration': 0}]
    }), status_code

def audio_to_base64(audio_data):
    """Convert audio data to base64 for OpenAI API"""
    try:
        return base64.b64encode(audio_data).decode('utf-8')
    except Exception as e:
        log.info(f"Error converting audio to base64: {str(e)}")
        return None

def transcribe_audio(audio_data):
    """Transcribe audio using OpenAI Whisper (archivo temporal único por petición)"""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
            tmp.write(audio_data)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
        return transcription.strip()
    except Exception as e:
        log.exception("Whisper transcription failed: %s", e)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

def process_with_openai(audio_data, prompt_text):
    try:
        if not audio_data or len(audio_data) == 0:
            return "[color=ff0000]Error: Empty audio data[/color]"

        log.info(f"Processing audio with OpenAI, size: {len(audio_data)} bytes")

        # Transcribir el audio a texto
        transcription = transcribe_audio(audio_data)
        if not transcription:
            return "[color=ff0000]Error: Failed to transcribe audio[/color]"

        g.transcript = transcription
        # Combinar el prompt con la transcripción
        full_prompt = f"{prompt_text}\n\nUser audio transcription: {transcription}"

        # Estructura para chat.completions (solo texto, usando la transcripción)
        messages = [
            {
                "role": "user",
                "content": full_prompt
            }
        ]

        response_text = generate_text(messages[0]["content"], max_tokens=500)
        log.info(f"AI response received: {response_text[:100]}...")

        # Validación adicional: si la respuesta no contiene [en] o [es], forzarla a un formato válido
        if not re.search(r'\[(es|en)\]', response_text):
            log.info("Warning: Response does not contain [en] or [es] tags. Forcing default format.")
            response_text = f"[en]{response_text}\n[es]Traducción no disponible, intenta de nuevo."

        return response_text

    except AIUnavailable:
        raise
    except Exception as e:
        log.info(f"OpenAI processing failed: {str(e)}")
        return "[color=ff0000]Error procesando la respuesta. Intenta de nuevo.[/color]"

def process_conversation_with_openai(audio_data, scenario, last_question, level="B1", role=""):
    try:
        if not audio_data or len(audio_data) < 100:
            return "[color=ff0000]Error: Empty or too short audio[/color]", [{'text': '[color=ff0000]Empty audio[/color]', 'lang': 'es', 'duration': 0}]

        scenarios = {
            'restaurant': "You're a waiter in a restaurant, and the user is a customer ordering their favorite food.",
            'library': "You're a librarian, and the user is a customer looking for a book.",
            'cinema': "You're a ticket agent at a cinema, and the user is a customer wanting to watch a movie.",
            'airport': "You're airport staff, and the user is a customer checking in for a flight.",
            'park': "You're a friend in a park, and the user is a person wanting to talk about activities.",
            'friends': "You're a friend having a casual conversation with the user."
        }

        context = f"The last question you asked was: {last_question}" if last_question else ""

        prompt = f"""
        You are a conversation partner in this scenario: {role or scenarios.get(scenario, scenarios['friends'])}.
        The user is the customer or participant seeking interaction, not the service provider.
        Level guidance: {LEVEL_STYLES[level]}
        Based on the provided audio transcription, respond naturally in English with [en] tags.
        Optionally include a Spanish explanation with [es] tags to help the user.
        Keep responses short (1-2 sentences) and always end with a question to continue the conversation.
        {context}

        **Formatting Instructions**:
        - Your response MUST include at least one [en] tag for the English response.
        - If providing a Spanish explanation, use [es] tags.
        - Do NOT use any other tags (e.g., [color], asterisks, or other markup).
        - Ensure each tagged section is on a new line.
        - Example:
        [en] That sounds great! What would you like to order today?
        [es] Puedes decir "I'd like a burger" para pedir una hamburguesa.
        """

        response_text = process_with_openai(audio_data, prompt)

        if not response_text:
            return "[color=ff0000]Empty response[/color]", [{'text': '[color=ff0000]Empty response[/color]', 'lang': 'es', 'duration': 0}]

        segments = extract_segments(response_text)
        if not segments:
            return "[color=ff0000]Invalid format[/color]", [{'text': '[color=ff0000]Invalid format[/color]', 'lang': 'es', 'duration': 0}]

        response_parts = [{'text': text, 'lang': lang, 'duration': 0} for lang, text in segments]
        return response_text, response_parts

    except AIUnavailable:
        raise
    except Exception as e:
        log.info(f"OpenAI processing failed: {str(e)}")
        return "[color=ff0000]Error[/color]", [{'text': '[color=ff0000]Error procesando la respuesta. Intenta de nuevo.[/color]', 'lang': 'es', 'duration': 0}]

def process_intro_text(text, scenario, level="B1", role=""):
    try:
        scenarios = {
            'restaurant': "You're a waiter in a restaurant, and the user is a customer ordering their favorite food.",
            'library': "You're a librarian, and the user is a customer looking for a book.",
            'cinema': "You're a ticket agent at a cinema, and the user is a customer wanting to watch a movie.",
            'airport': "You're airport staff, and the user is a customer checking in for a flight.",
            'park': "You're a friend in a park, and the user is a person wanting to talk about activities.",
            'friends': "You're a friend having a casual conversation with the user."
        }

        prompt = f"""
        You are starting a conversation in this scenario: {role or scenarios.get(scenario, scenarios['friends'])}.
        Level guidance (adapt only if the text is clearly too hard or too easy for this level): {LEVEL_STYLES[level]}
        The user is the customer or participant seeking interaction, not the service provider.
        The following text is the introductory message: {text}.
        Return the text exactly as provided, ensuring it is formatted with [en] tags and contains only English.

        **Formatting Instructions**:
        - Your response MUST include [en] tags for the English text.
        - Do NOT include [es] tags or Spanish text.
        - Do NOT use any other tags (e.g., [color], asterisks, or other markup).
        - Ensure the response is on a single line with [en] tags.
        - Example:
        [en] Welcome to our restaurant! What would you like to order today?
        """

        response_text = generate_text(prompt, max_tokens=500)

        # Validación adicional: forzar formato [en] si no está presente
        if not re.search(r'\[en\]', response_text):
            log.info("Warning: Intro response does not contain [en] tags. Forcing default format.")
            response_text = f"[en]{response_text}"

        if not response_text:
            return "[color=ff0000]Empty response[/color]", [{'text': '[color=ff0000]Empty response[/color]', 'lang': 'es', 'duration': 0}]

        segments = extract_segments(response_text)
        if not segments:
            return "[color=ff0000]Invalid format[/color]", [{'text': '[color=ff0000]Invalid format[/color]', 'lang': 'es', 'duration': 0}]

        response_parts = [{'text': text, 'lang': lang, 'duration': 0} for lang, text in segments]
        return response_text, response_parts

    except AIUnavailable:
        raise
    except Exception as e:
        log.info(f"OpenAI processing failed for intro: {str(e)}")
        return "[color=ff0000]Error[/color]", [{'text': '[color=ff0000]Error procesando la respuesta. Intenta de nuevo.[/color]', 'lang': 'es', 'duration': 0}]

SCENARIO_DESCRIPTIONS = {
    'restaurant': "You're a waiter in a restaurant, and the user is a customer ordering their favorite food.",
    'library': "You're a librarian, and the user is a customer looking for a book.",
    'cinema': "You're a ticket agent at a cinema, and the user is a customer wanting to watch a movie.",
    'airport': "You're airport staff, and the user is a customer checking in for a flight.",
    'park': "You're a friend in a park, and the user is a person wanting to talk about activities.",
    'friends': "You're a friend having a casual conversation with the user.",
}

@app.route('/process_intro', methods=['POST', 'OPTIONS'])
@require_user
def process_intro():
    try:
        if not request.is_json:
            return error_response('Request must be JSON')

        data = request.get_json()
        if not data or 'text' not in data or 'scenario' not in data:
            return error_response('Missing text or scenario')

        text = str(data['text'])[:MAX_TEXT_LEN]
        level = get_level(data.get('level'))
        role = clean_role(data.get('role'))
        scenario = data['scenario'] if data['scenario'] in VALID_SCENARIOS else 'friends'

        response_text, response_parts = process_intro_text(text, scenario, level, role)

        return jsonify({
            'success': '[color=ff0000]' not in response_text,
            'response': response_parts
        })

    except AIBusy as e:
        log.warning(f"IA saturada en process_intro: {e}")
        return error_response(AI_BUSY_MSG, 503)
    except AIUnavailable as e:
        log.error(f"IA no disponible en process_intro: {e}")
        return error_response(AI_UNAVAILABLE_MSG, 503)
    except Exception as e:
        log.info(f"Server error in process_intro: {str(e)}")
        return error_response('Error del servidor. Intenta de nuevo.', 500)

@app.route('/process_conversation', methods=['POST', 'OPTIONS'])
@require_user
def process_conversation():
    try:
        if 'audio' not in request.files:
            return error_response('Missing audio file')

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return error_response('No selected file')

        scenario = request.form.get('scenario', 'friends')
        if scenario not in VALID_SCENARIOS:
            scenario = 'friends'
        last_question = request.form.get('lastQuestion', '')[:MAX_TEXT_LEN]
        level = get_level(request.form.get('level'))
        role = clean_role(request.form.get('role'))

        audio_data = audio_file.read()
        if len(audio_data) < 100:
            return error_response('Audio too short')

        if AI_PROVIDER == "gemini":
            result = gemini_conversation(audio_data, audio_file.filename, audio_file.mimetype,
                                         role or SCENARIO_DESCRIPTIONS[scenario], last_question, level)
            return jsonify({'success': True, 'response': result['response'], 'transcript': result['transcript'],
                            'corrections': result['corrections'], 'level': level})

        response_text, response_parts = process_conversation_with_openai(audio_data, scenario, last_question, level, role)

        return jsonify({
            'success': '[color=ff0000]' not in response_text,
            'response': response_parts,
            'transcript': g.get('transcript', ''),
            'level': level
        })

    except AIBusy as e:
        log.warning(f"IA saturada en process_conversation: {e}")
        return error_response(AI_BUSY_MSG, 503)
    except AIUnavailable as e:
        log.error(f"IA no disponible en process_conversation: {e}")
        return error_response(AI_UNAVAILABLE_MSG, 503)
    except Exception as e:
        log.info(f"Server error in process_conversation: {str(e)}")
        return error_response('Error del servidor. Intenta de nuevo.', 500)

@app.route('/process_audio', methods=['POST', 'OPTIONS'])
@require_user
def process_audio():
    try:
        if 'audio' not in request.files:
            return error_response('No audio file received')

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return error_response('Empty filename')

        audio_data = audio_file.read()
        if len(audio_data) < 100:
            return error_response('Audio too short')
        level = get_level(request.form.get('level'))
        reference = request.form.get('referenceText', '')[:1500]
        reference_block = (f"The learner was asked to read this exact text aloud: \"{reference}\". "
                           "Compare the transcription with it: words omitted, added or replaced usually reveal pronunciation problems. "
                           if reference else "")

        if AI_PROVIDER == "gemini":
            result = gemini_pronunciation(audio_data, audio_file.filename, audio_file.mimetype, level, reference)
            return jsonify({'success': True, 'feedback': result['feedback'], 'transcript': result['transcript'],
                            'score': result['score'], 'corrections': result['corrections'], 'level': level})

        prompt = f"""
        Learner level: {level}. {PRONUNCIATION_STRICTNESS[level]}
        {reference_block}
        You are a friendly English teacher for Spanish speakers. Analyze the pronunciation in the provided audio transcription, focusing on clarity, fluency, accuracy, and intonation. Assign a pronunciation score from 0 (very poor, e.g., unintelligible or pronounced as if in another language) to 10 (native-like). Provide concise, dynamic feedback with [es] and [en] tags, tailoring corrections to specific sounds or words in the transcription to avoid generic advice (e.g., avoid always mentioning 'th' unless relevant). Vary the language in each response to keep it engaging and avoid repetition. Never use asterisks (*) for emphasis or formatting.

        **Formatting Instructions**:
        - Structure your response exactly as follows, with each section on a new line:
        - [es] Brief positive feedback with the pronunciation score (0-10).
        - [es] One specific, concise correction (1-2 sentences) targeting a key pronunciation issue.
        - [en] One short practice phrase to address the correction.
        - [es] Encouragement with the following text: "Continúa con el curso de SpeakNest AI, para mejorar cada día más y aprender reglas gramaticales y pronunciación, este curso está en el área Lessons. ¿Qué te parece si practicamos otro texto?"
        - Use ONLY [es] and [en] tags, no other markup (e.g., no [color]).
        - Example:
        [es] ¡Buen esfuerzo! Tu pronunciación tiene un puntaje de 6/10.
        [es] Asegúrate de pronunciar la vocal 'i' corta en 'sit' correctamente, no como 'seat'.
        [en] Practice saying: I sit on the chair.
        [es] Continúa con el curso de SpeakNest AI, para mejorar cada día más y aprender reglas gramaticales y pronunciación, este curso está en el área Lessons. ¿Qué te parece si practicamos otro texto?
        """

        feedback_text = process_with_openai(audio_data, prompt)
        segments = extract_segments(feedback_text)
        if not segments:
            return error_response('Invalid format')

        response_parts = [{'text': text, 'lang': lang, 'duration': 0} for lang, text in segments]

        return jsonify({
            'success': True,
            'feedback': response_parts,
            'transcript': g.get('transcript', ''),
            'level': level
        })

    except AIBusy as e:
        log.warning(f"IA saturada en process_audio: {e}")
        return error_response(AI_BUSY_MSG, 503)
    except AIUnavailable as e:
        log.error(f"IA no disponible en process_audio: {e}")
        return error_response(AI_UNAVAILABLE_MSG, 503)
    except Exception as e:
        log.info(f"Server error in process_audio: {str(e)}")
        return error_response('Error del servidor. Intenta de nuevo.', 500)


# =====================================================================
#  Profesor IA: clases personalizadas por tema y nivel
# =====================================================================
LEVEL_NAMES = {"A1": "A1 (principiante)", "A2": "A2 (elemental)", "B1": "B1 (intermedio)", "B2": "B2 (intermedio alto)",
               "B2+": "B2+ (intermedio alto avanzado)", "C1": "C1 (avanzado)", "SBL": "Super Bilingual League (casi nativo, C2)"}


def clean_text_field(value, limit):
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def tutor_error(e, where):
    if isinstance(e, AIBusy):
        log.warning(f"IA saturada en {where}: {e}")
        return error_response(AI_BUSY_MSG, 503)
    if isinstance(e, AIUnavailable):
        log.error(f"IA no disponible en {where}: {e}")
        return error_response(AI_UNAVAILABLE_MSG, 503)
    log.exception(f"Error en {where}: {e}")
    return error_response('No pudimos preparar la clase. Intenta de nuevo.', 500)


def normalize_lesson(d, topic, level):
    """Valida y limpia la clase generada para que el frontend no reciba datos rotos."""
    def lst(x):
        return x if isinstance(x, list) else []
    sections = []
    for sec in lst(d.get("sections"))[:6]:
        if not isinstance(sec, dict):
            continue
        examples = [{"en": clean_text_field(ex.get("en"), 300), "es": clean_text_field(ex.get("es"), 300),
                     "pronunciation_es": clean_text_field(ex.get("pronunciation_es"), 300)}
                    for ex in lst(sec.get("examples"))[:6] if isinstance(ex, dict) and ex.get("en")]
        sections.append({"heading_es": clean_text_field(sec.get("heading_es"), 120),
                         "explanation_es": str(sec.get("explanation_es") or "").strip()[:2500],
                         "explanation_en": str(sec.get("explanation_en") or "").strip()[:1500],
                         "examples": examples})
    pron = [{"word": clean_text_field(p.get("word"), 80), "sounds_like": clean_text_field(p.get("sounds_like"), 80),
             "tip_es": clean_text_field(p.get("tip_es"), 400), "common_mistake_es": clean_text_field(p.get("common_mistake_es"), 300)}
            for p in lst(d.get("pronunciation_focus"))[:6] if isinstance(p, dict) and p.get("word")]
    exercises = []
    for i, ex in enumerate(lst(d.get("exercises"))[:10]):
        if not isinstance(ex, dict):
            continue
        t = ex.get("type")
        base = {"id": f"ex{i + 1}", "type": t, "explanation_es": clean_text_field(ex.get("explanation_es"), 400)}
        if t == "multiple_choice":
            opts = [clean_text_field(o, 200) for o in lst(ex.get("options"))][:4]
            try:
                ans = int(ex.get("answer"))
            except (TypeError, ValueError):
                continue
            if len(opts) == 4 and 0 <= ans < 4:
                exercises.append({**base, "question": clean_text_field(ex.get("question"), 300), "options": opts, "answer": ans})
        elif t == "fill_blank":
            accept = [clean_text_field(a, 120) for a in lst(ex.get("accept"))][:6]
            answer = clean_text_field(ex.get("answer"), 120)
            if "___" in str(ex.get("sentence", "")) and answer:
                exercises.append({**base, "sentence": clean_text_field(ex.get("sentence"), 300), "answer": answer,
                                  "accept": accept or [answer], "hint_es": clean_text_field(ex.get("hint_es"), 200)})
        elif t == "translate":
            answer = clean_text_field(ex.get("answer_en"), 300)
            if ex.get("es") and answer:
                exercises.append({**base, "es": clean_text_field(ex.get("es"), 300), "answer_en": answer,
                                  "accept": [clean_text_field(a, 300) for a in lst(ex.get("accept"))][:6] or [answer]})
        elif t == "speak":
            target = clean_text_field(ex.get("target_en"), 300)
            if target:
                exercises.append({**base, "prompt_es": clean_text_field(ex.get("prompt_es"), 300), "target_en": target})
    next_topics = [{"topic": clean_text_field(n.get("topic"), 120), "reason_es": clean_text_field(n.get("reason_es"), 250)}
                   for n in lst(d.get("next_topics"))[:3] if isinstance(n, dict) and n.get("topic")]
    if not sections or not exercises:
        raise ValueError("Clase incompleta")
    return {
        "topic": topic, "level": level,
        "title": clean_text_field(d.get("title"), 140) or topic,
        "objective_es": clean_text_field(d.get("objective_es"), 400),
        "intro_es": str(d.get("intro_es") or "").strip()[:1500],
        "sections": sections,
        "pronunciation_focus": pron,
        "key_phrases": [{"en": clean_text_field(k.get("en"), 200), "es": clean_text_field(k.get("es"), 200)}
                        for k in lst(d.get("key_phrases"))[:10] if isinstance(k, dict) and k.get("en")],
        "exercises": exercises,
        "summary_es": str(d.get("summary_es") or "").strip()[:1200],
        "next_topics": next_topics,
    }


@app.route('/tutor/lesson', methods=['POST', 'OPTIONS'])
@require_user
def tutor_lesson():
    data = request.get_json(silent=True) or {}
    topic = clean_text_field(data.get("topic"), 120)
    level = get_level(data.get("level"))
    if len(topic) < 2:
        return error_response('Escribe el tema que quieres estudiar.')
    recent = [clean_text_field(t, 80) for t in (data.get("recentTopics") or [])][:8]
    prompt = f"""You are SpeakNest AI, an excellent, warm English teacher for Spanish speakers from Colombia.
Create a complete, personalized one-on-one CLASS about this topic requested by the student: "{topic}".
Student level: {LEVEL_NAMES[level]}. {LEVEL_STYLES[level]}
Topics the student studied recently (avoid repeating them, you may connect to them): {", ".join(recent) or "none"}.
If the topic is not about English learning, gently adapt it to a useful English lesson related to that theme (vocabulary, expressions or grammar).
Teach mainly in clear Spanish, with English examples. Adjust difficulty, vocabulary and number of examples to the level.
Always include pronunciation guidance: how the key words and structures actually SOUND (stress, reductions like gonna/wanna/shoulda, weak forms, linking, silent letters, typical mistakes of Spanish speakers). Write pronunciation hints in Spanish-friendly respelling (e.g. "shud-uv" or "SHUD-ən").
Return ONLY a JSON object with exactly these keys:
{{
 "title": "short class title in Spanish",
 "objective_es": "what the student will be able to do after the class (1 sentence)",
 "intro_es": "a warm 2-3 sentence introduction in Spanish, like a teacher starting the class",
 "sections": [ {{"heading_es": "...", "explanation_es": "clear explanation in Spanish (can use short paragraphs and simple lists with '- ')", "explanation_en": "the same key idea briefly in English", "examples": [ {{"en": "example sentence", "es": "translation", "pronunciation_es": "how it sounds / pronunciation tip in Spanish"}} ] }} ],
 "pronunciation_focus": [ {{"word": "word or phrase", "sounds_like": "Spanish-friendly respelling", "tip_es": "how to pronounce it", "common_mistake_es": "typical mistake of Spanish speakers"}} ],
 "key_phrases": [ {{"en": "...", "es": "..."}} ],
 "exercises": [
   {{"type": "multiple_choice", "question": "...", "options": ["a","b","c","d"], "answer": 0, "explanation_es": "..."}},
   {{"type": "fill_blank", "sentence": "sentence with ___ for the gap", "answer": "correct word(s)", "accept": ["other valid answers"], "hint_es": "...", "explanation_es": "..."}},
   {{"type": "translate", "es": "sentence in Spanish", "answer_en": "best English translation", "accept": ["other valid translations"], "explanation_es": "..."}},
   {{"type": "speak", "prompt_es": "instruction in Spanish, e.g. 'Lee en voz alta'", "target_en": "an English sentence to say aloud that practices the topic and its pronunciation", "explanation_es": "..."}}
 ],
 "summary_es": "short recap of what was learned",
 "next_topics": [ {{"topic": "suggested next topic", "reason_es": "why it is a good next step"}} ]
}}
Requirements: 2 to 4 sections with 3-5 examples each; 3 to 5 pronunciation_focus items; 6 to 10 key_phrases;
exactly 8 exercises: 3 multiple_choice (vary the correct position), 2 fill_blank, 2 translate, 1 speak (last).
next_topics: exactly 3 progressive suggestions for the next class at this level. Do not use asterisks or markdown headings."""
    try:
        lesson = normalize_lesson(generate_json(prompt, max_tokens=5000, timeout=120), topic, level)
        return jsonify({"success": True, "lesson": lesson})
    except Exception as e:
        return tutor_error(e, "tutor_lesson")


@app.route('/tutor/ask', methods=['POST', 'OPTIONS'])
@require_user
def tutor_ask():
    data = request.get_json(silent=True) or {}
    level = get_level(data.get("level"))
    topic = clean_text_field(data.get("topic"), 120)
    question = clean_text_field(data.get("question"), 500)
    if len(question) < 2:
        return error_response('Escribe tu pregunta.')
    prompt = f"""You are SpeakNest AI, a patient English teacher for Spanish speakers. The class topic is "{topic}" and the student level is {LEVEL_NAMES[level]}.
The student asks (in Spanish or English): "{question}"
If the question is unrelated to learning English, kindly bring the conversation back to the class.
Return ONLY JSON: {{"answer_es": "clear answer in Spanish (short paragraphs, simple lists with '- ')", "examples": [{{"en": "...", "es": "...", "pronunciation_es": "how it sounds"}}]}}
Give 2-4 examples. No markdown headings or asterisks."""
    try:
        d = generate_json(prompt, max_tokens=1500)
        examples = [{"en": clean_text_field(x.get("en"), 300), "es": clean_text_field(x.get("es"), 300),
                     "pronunciation_es": clean_text_field(x.get("pronunciation_es"), 300)}
                    for x in (d.get("examples") or [])[:4] if isinstance(x, dict) and x.get("en")]
        answer = str(d.get("answer_es") or "").strip()[:2500]
        if not answer:
            raise ValueError("Respuesta vacía")
        return jsonify({"success": True, "answer_es": answer, "examples": examples})
    except Exception as e:
        return tutor_error(e, "tutor_ask")


@app.route('/tutor/recommend', methods=['POST', 'OPTIONS'])
@require_user
def tutor_recommend():
    data = request.get_json(silent=True) or {}
    level = get_level(data.get("level"))
    topic = clean_text_field(data.get("topic"), 120)
    try:
        score = max(0, min(100, int(data.get("score", 0))))
    except (TypeError, ValueError):
        score = 0
    mistakes = [clean_text_field(m, 200) for m in (data.get("mistakes") or [])][:10]
    history = [clean_text_field(t, 80) for t in (data.get("recentTopics") or [])][:10]
    prompt = f"""You are SpeakNest AI, an English teacher for Spanish speakers. A student at level {LEVEL_NAMES[level]} just finished a class about "{topic}" with a score of {score}%.
Their mistakes: {"; ".join(mistakes) or "none"}. Topics already studied: {", ".join(history) or "none"}.
Give personalized feedback and plan the next class. If the score is below 60%, recommend reviewing the same topic in a different way first.
Return ONLY JSON: {{"feedback_es": "2-3 warm, specific sentences in Spanish about their performance and what to reinforce", "next_topics": [{{"topic": "...", "reason_es": "..."}}]}}
next_topics: exactly 3 suggestions, ordered by priority, suited to the level, not already studied unless a review is needed. No asterisks."""
    try:
        d = generate_json(prompt, max_tokens=1000)
        nt = [{"topic": clean_text_field(n.get("topic"), 120), "reason_es": clean_text_field(n.get("reason_es"), 250)}
              for n in (d.get("next_topics") or [])[:3] if isinstance(n, dict) and n.get("topic")]
        return jsonify({"success": True, "feedback_es": clean_text_field(d.get("feedback_es"), 800), "next_topics": nt})
    except Exception as e:
        return tutor_error(e, "tutor_recommend")


# =====================================================================
#  Pagos con Mercado Pago (Checkout Pro) y registro automático
# =====================================================================
# Variables: MP_ACCESS_TOKEN (TEST-... o APP_USR-...), MP_WEBHOOK_SECRET (opcional, firma de webhooks),
# PUBLIC_APP_URL (frontend), PUBLIC_API_URL (backend público, para el webhook; opcional en local).
MP_API = "https://api.mercadopago.com"
PUBLIC_APP_URL = os.getenv("PUBLIC_APP_URL", "http://localhost:5000" if IS_DEV else "https://speaknestai.com").rstrip("/")
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", "").rstrip("/")
MP_TEST_MODE = os.getenv("MP_TEST_MODE", "true" if IS_DEV else "false").strip().lower() in ("1", "true", "yes")
FIREBASE_WEB_API_KEY = os.getenv("FIREBASE_WEB_API_KEY", "AIzaSyAb3i46zB3Yjlr5Ye4A3e9KuodPjvvy67g")  # clave pública de la app web

# Planes y precios (los mismos de la página de planes)
PLANS = {
    "1m": {"title": "SpeakNest AI - Plan 1 Mes", "price": 25000, "months": 1},
    "6m": {"title": "SpeakNest AI - Plan 6 Meses", "price": 120000, "months": 6},
    "12m": {"title": "SpeakNest AI - Plan 1 Año", "price": 210000, "months": 12},
    # Beca VIP: solo con invitación (página /beca?i=CÓDIGO) o para cuentas ya becadas; no aparece en /planes
    "vip": {"title": "SpeakNest - Beca VIP de inglés, 1 Mes", "price": 15000, "months": 1},
}

# ---------- Invitaciones VIP (bonos de beca) ----------
# Cada invitación es de UN solo uso y no vence por tiempo. Al iniciar el pago queda reservada para ese correo;
# al aprobarse el pago se "quema" y la cuenta queda becada: desde entonces puede pagar el plan "vip" siempre.
# Las crean los administradores (/admin/vip_invites) o el agente de llamadas (/vip_invites/agent con VIP_AGENT_KEY).
VIP_AGENT_KEY = os.getenv("VIP_AGENT_KEY", "")
INVITE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # sin 0/O ni 1/I/L
INVITE_RE = re.compile(r"^[A-Z2-9]{8}$")


def _invite_url(token):
    return f"{PUBLIC_APP_URL}/beca?i={token}"


def _new_invite(created_by, note=""):
    import secrets
    db = get_db()
    for _ in range(5):
        token = "".join(secrets.choice(INVITE_ALPHABET) for _ in range(8))
        ref = db.collection("vip_invites").document(token)
        if not ref.get().exists:
            break
    ref.set({"token": token, "status": "available", "note": re.sub(r"\s+", " ", str(note or "")).strip()[:120],
             "createdBy": created_by, "createdAt": firestore.SERVER_TIMESTAMP})
    log.info(f"Invitación VIP {token} creada por {created_by}")
    return token


def _is_becado(email):
    try:
        user = fb_auth.get_user_by_email(email)
    except fb_auth.UserNotFoundError:
        return False
    data = get_db().collection("users").document(user.uid).get().to_dict() or {}
    return bool((data.get("beca") or {}).get("active"))


def _claim_invite(token, email):
    """Reserva la invitación para este correo. Devuelve "ok" | "invalid" | "used" | "taken"."""
    db = get_db()
    ref = db.collection("vip_invites").document(token)

    @firestore.transactional
    def claim(tx):
        snap = ref.get(transaction=tx)
        if not snap.exists:
            return "invalid"
        d = snap.to_dict()
        status = d.get("status")
        if status == "used":
            return "used"
        if status not in ("available", "claimed"):
            return "invalid"
        if status == "claimed" and d.get("email") != email:
            return "taken"
        tx.update(ref, {"status": "claimed", "email": email, "claimedAt": firestore.SERVER_TIMESTAMP})
        return "ok"
    return claim(db.transaction())

_ip_hits = defaultdict(deque)

def _ip_limited(limit=10, window=600):
    ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "?").split(",")[0].strip()
    now = time.time()
    with _rate_lock:
        hits = _ip_hits[ip]
        while hits and now - hits[0] > window:
            hits.popleft()
        if len(hits) >= limit:
            return True
        hits.append(now)
        return False


def mp_request(method, path, payload=None):
    import httpx
    token = os.getenv("MP_ACCESS_TOKEN", "")
    if not token:
        raise RuntimeError("Falta MP_ACCESS_TOKEN")
    r = httpx.request(method, MP_API + path, json=payload, timeout=30,
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    if r.status_code >= 400:
        raise RuntimeError(f"Mercado Pago {r.status_code}: {r.text[:300]}")
    return r.json()


def add_months(d, months):
    import calendar
    m = d.month - 1 + months
    y, m = d.year + m // 12, m % 12 + 1
    return d.replace(year=y, month=m, day=min(d.day, calendar.monthrange(y, m)[1]))


def send_password_email(email):
    """Firebase envía (gratis) su correo de 'crear/restablecer contraseña'."""
    import httpx
    r = httpx.post(f"https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key={FIREBASE_WEB_API_KEY}",
                   json={"requestType": "PASSWORD_RESET", "email": email}, timeout=20)
    if r.status_code >= 400:
        log.error(f"No se pudo enviar el correo de contraseña: {r.text[:200]}")
        return False
    return True


def provision_order(order_ref, payment):
    """Activa el plan de un pago aprobado. Idempotente: un mismo pago nunca se aplica dos veces."""
    from datetime import date
    db = get_db()
    order_doc = db.collection("orders").document(order_ref)
    snap = order_doc.get()
    if not snap.exists:
        raise ValueError("Orden no encontrada")
    order = snap.to_dict()
    if order.get("status") == "paid":
        return order  # ya procesada
    plan = PLANS.get(order.get("plan"))
    if not plan:
        raise ValueError("Plan inválido")
    if float(payment.get("transaction_amount", 0)) + 0.5 < plan["price"] or payment.get("currency_id") not in (None, "COP"):
        raise ValueError("El monto pagado no coincide con el plan")

    email = order["email"]
    new_user = False
    try:
        user = fb_auth.get_user_by_email(email)
        if user.disabled:
            fb_auth.update_user(user.uid, disabled=False)
    except fb_auth.UserNotFoundError:
        import secrets
        user = fb_auth.create_user(email=email, password=secrets.token_urlsafe(18), display_name=order.get("name") or None)
        new_user = True

    user_doc = db.collection("users").document(user.uid)
    user_data = user_doc.get().to_dict() or {}
    current = user_data.get("subscription") or {}
    start = date.today()
    if current.get("until") and str(current["until"]) >= start.isoformat():
        start = date.fromisoformat(str(current["until"]))  # renovación anticipada: se suma al tiempo restante
    until = add_months(start, plan["months"]).isoformat()
    sub = {"plan": order["plan"], "until": until, "lastPaymentId": str(payment.get("id")), "provider": "mercadopago",
           "updatedAt": firestore.SERVER_TIMESTAMP}
    extra = {}
    if order["plan"] == "vip":
        # Beca VIP: la cuenta queda becada (puede pagar 15.000 siempre) y la invitación se quema
        beca = user_data.get("beca") or {}
        extra["beca"] = {"active": True, "since": beca.get("since") or date.today().isoformat(),
                         "invite": beca.get("invite") or order.get("invite")}
        if order.get("invite"):
            db.collection("vip_invites").document(order["invite"]).set(
                {"status": "used", "email": email, "uid": user.uid, "orderRef": order_ref,
                 "usedAt": firestore.SERVER_TIMESTAMP}, merge=True)
    user_doc.set({"uid": user.uid, "email": email, "subscription": sub, **extra,
                  **({"displayName": order["name"]} if new_user and order.get("name") else {})}, merge=True)
    _sub_cache.pop(user.uid, None)
    if new_user:
        send_password_email(email)
    result = {"status": "paid", "uid": user.uid, "newUser": new_user, "until": until,
              "paymentId": str(payment.get("id")), "paidAt": firestore.SERVER_TIMESTAMP}
    order_doc.set(result, merge=True)
    log.info(f"Orden {order_ref} pagada: plan {order['plan']} hasta {until} (nuevo={new_user})")
    return {**order, **result}


@app.route('/payments/checkout', methods=['POST', 'OPTIONS'])
def payments_checkout():
    if request.method == "OPTIONS":
        return "", 204
    if _ip_limited():
        return jsonify({"success": False, "message": "Demasiados intentos. Espera unos minutos."}), 429
    data = request.get_json(silent=True) or {}
    plan_id = str(data.get("plan", ""))
    email = str(data.get("email", "")).strip().lower()
    name = re.sub(r"\s+", " ", str(data.get("name", ""))).strip()[:80]
    if plan_id not in PLANS:
        return jsonify({"success": False, "message": "Elige un plan válido."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"success": False, "message": "Escribe un correo válido."}), 400
    if len(name) < 3:
        return jsonify({"success": False, "message": "Escribe tu nombre completo."}), 400
    import uuid
    plan = PLANS[plan_id]
    ref = uuid.uuid4().hex
    invite = None
    if plan_id == "vip":
        # Solo por invitación; una cuenta ya becada renueva sin invitación (y no gasta la que traiga)
        try:
            becado = _is_becado(email)
        except Exception as e:
            log.exception(f"Error verificando beca de {email}: {e}")
            return jsonify({"success": False, "message": "No pudimos verificar tu beca. Intenta de nuevo en unos minutos."}), 502
        if not becado:
            invite = str(data.get("invite", "")).strip().upper()
            if not INVITE_RE.match(invite):
                return jsonify({"success": False, "message": "La beca VIP es solo por invitación."}), 403
            claim = _claim_invite(invite, email)
            if claim != "ok":
                msg = {"used": "Esta invitación ya fue usada.",
                       "taken": "Esta invitación ya está reservada para otro correo. Es de uso único para 1 persona."
                       }.get(claim, "Esta invitación no es válida.")
                return jsonify({"success": False, "message": msg}), 403
    try:
        get_db().collection("orders").document(ref).set({
            "ref": ref, "plan": plan_id, "email": email, "name": name, "amount": plan["price"],
            **({"invite": invite} if invite else {}),
            "status": "pending", "createdAt": firestore.SERVER_TIMESTAMP})
        pref = {
            "items": [{"id": plan_id, "title": plan["title"], "quantity": 1, "unit_price": plan["price"], "currency_id": "COP"}],
            "external_reference": ref,
            "back_urls": {k: f"{PUBLIC_APP_URL}/pago/resultado" for k in ("success", "failure", "pending")},
            "statement_descriptor": "SPEAKNEST AI",
        }
        if not MP_TEST_MODE:
            # En producción se precarga el comprador. En modo prueba NO: Mercado Pago rechaza mezclar
            # un vendedor de prueba con un correo real ("Una de las partes ... es de prueba").
            pref["payer"] = {"email": email, "name": name}
        if PUBLIC_APP_URL.startswith("https://"):
            pref["auto_return"] = "approved"
        if PUBLIC_API_URL:
            pref["notification_url"] = f"{PUBLIC_API_URL}/payments/webhook"
        res = mp_request("POST", "/checkout/preferences", pref)
        token = os.getenv("MP_ACCESS_TOKEN", "")
        url = res.get("sandbox_init_point") if token.startswith("TEST-") else res.get("init_point")  # credenciales APP_USR de usuario de prueba usan init_point
        return jsonify({"success": True, "url": url or res.get("init_point"), "ref": ref})
    except Exception as e:
        log.exception(f"Error creando el pago: {e}")
        return jsonify({"success": False, "message": "No pudimos iniciar el pago. Intenta de nuevo en unos minutos."}), 502


def handle_payment(payment_id):
    payment = mp_request("GET", f"/v1/payments/{int(payment_id)}")
    ref = payment.get("external_reference")
    status = payment.get("status")
    if not ref:
        raise ValueError("Pago sin referencia")
    if status == "approved":
        order = provision_order(ref, payment)
        return {"status": "approved", "email": order.get("email"), "newUser": order.get("newUser"), "until": order.get("until")}
    get_db().collection("orders").document(ref).set({"status": status, "paymentId": str(payment.get("id"))}, merge=True)
    return {"status": status}


@app.route('/payments/confirm', methods=['POST', 'OPTIONS'])
def payments_confirm():
    """El alumno vuelve del checkout con ?payment_id=...; el servidor verifica el pago directamente con Mercado Pago."""
    if request.method == "OPTIONS":
        return "", 204
    if _ip_limited(limit=30):
        return jsonify({"success": False, "message": "Demasiados intentos. Espera unos minutos."}), 429
    data = request.get_json(silent=True) or {}
    payment_id = str(data.get("payment_id", "")).strip()
    if not payment_id.isdigit():
        return jsonify({"success": False, "message": "Pago no válido."}), 400
    try:
        result = handle_payment(payment_id)
        if result.get("email"):  # ocultar parte del correo
            u, _, d = result["email"].partition("@")
            result["email"] = (u[:2] + "***@" + d) if d else ""
        return jsonify({"success": True, **result})
    except Exception as e:
        log.exception(f"Error confirmando el pago {payment_id}: {e}")
        return jsonify({"success": False, "message": "No pudimos confirmar el pago. Si se cobró, escríbenos por WhatsApp."}), 502


def _valid_mp_signature(data_id):
    secret = os.getenv("MP_WEBHOOK_SECRET", "")
    if not secret:
        return True  # sin secreto configurado: se confía en la verificación del pago contra la API
    import hmac, hashlib
    sig = request.headers.get("x-signature", "")
    parts = dict(p.split("=", 1) for p in sig.split(",") if "=" in p)
    ts, v1 = parts.get("ts", ""), parts.get("v1", "")
    manifest = f"id:{data_id};request-id:{request.headers.get('x-request-id', '')};ts:{ts};"
    expected = hmac.new(secret.encode(), manifest.encode(), hashlib.sha256).hexdigest()
    return bool(v1) and hmac.compare_digest(expected, v1)


@app.route('/payments/webhook', methods=['POST', 'GET'])
def payments_webhook():
    """Aviso automático de Mercado Pago (respaldo cuando el alumno no vuelve a la página)."""
    body = request.get_json(silent=True) or {}
    topic = request.args.get("type") or request.args.get("topic") or body.get("type") or body.get("topic")
    data_id = request.args.get("data.id") or request.args.get("id") or (body.get("data") or {}).get("id")
    if topic != "payment" or not data_id or not str(data_id).isdigit():
        return "", 200
    if not _valid_mp_signature(str(data_id)):
        log.warning("Webhook de Mercado Pago con firma inválida")
        return "", 401
    try:
        handle_payment(str(data_id))
    except Exception as e:
        log.exception(f"Error procesando webhook {data_id}: {e}")
        return "", 500  # Mercado Pago reintenta
    return "", 200


@app.route('/vip/invite', methods=['GET'])
def vip_invite_status():
    """Página /beca: ¿la invitación sirve? (no revela el correo de quien la reservó)."""
    if _ip_limited(limit=40):
        return jsonify({"success": False, "status": "limited"}), 429
    token = str(request.args.get("i", "")).strip().upper()
    if not INVITE_RE.match(token):
        return jsonify({"success": True, "status": "invalid"})
    snap = get_db().collection("vip_invites").document(token).get()
    status = (snap.to_dict() or {}).get("status") if snap.exists else "invalid"
    return jsonify({"success": True, "status": status if status in ("available", "claimed", "used") else "invalid"})


@app.route('/vip/status', methods=['GET', 'OPTIONS'])
def vip_status():
    """¿La cuenta con sesión iniciada es becada? (no exige plan vigente: un becado vencido debe poder renovar)."""
    if request.method == "OPTIONS":
        return "", 204
    claims = _verify_token()
    if not claims:
        return jsonify({"success": False}), 401
    data = get_db().collection("users").document(claims["uid"]).get().to_dict() or {}
    return jsonify({"success": True, "becado": bool((data.get("beca") or {}).get("active"))})


@app.route('/vip_invites/agent', methods=['POST'])
def vip_invite_agent():
    """El agente de llamadas pide una invitación nueva para el SMS (clave compartida VIP_AGENT_KEY)."""
    import hmac
    key = request.headers.get("X-Agent-Key", "")
    if not VIP_AGENT_KEY or not hmac.compare_digest(key, VIP_AGENT_KEY):
        return jsonify({"success": False, "message": "No autorizado"}), 403
    data = request.get_json(silent=True) or {}
    token = _new_invite("agente", data.get("note", ""))
    return jsonify({"success": True, "token": token, "url": _invite_url(token)})


@app.route('/admin/vip_invites', methods=['GET', 'POST', 'OPTIONS'])
@require_admin
def admin_vip_invites():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        token = _new_invite(g.user.get("email"), data.get("note", ""))
        return jsonify({"success": True, "token": token, "url": _invite_url(token)})
    docs = get_db().collection("vip_invites").order_by("createdAt", direction=firestore.Query.DESCENDING).limit(300).stream()
    out = []
    for d in docs:
        x = d.to_dict()
        out.append({"token": d.id, "url": _invite_url(d.id), "status": x.get("status"), "note": x.get("note", ""),
                    "email": x.get("email", ""), "createdBy": x.get("createdBy", ""),
                    **{k: x[k].isoformat() for k in ("createdAt", "claimedAt", "usedAt") if hasattr(x.get(k), "isoformat")}})
    return jsonify({"success": True, "invites": out})


@app.route('/admin/vip_invites/release', methods=['POST', 'OPTIONS'])
@require_admin
def admin_vip_invite_release():
    """Libera una invitación reservada que no se pagó (p. ej. el cliente escribió mal su correo)."""
    token = str((request.get_json(silent=True) or {}).get("token", "")).strip().upper()
    ref = get_db().collection("vip_invites").document(token)
    snap = ref.get() if INVITE_RE.match(token) else None
    if not snap or not snap.exists:
        return jsonify({"success": False, "message": "Invitación no encontrada"}), 404
    if snap.to_dict().get("status") != "claimed":
        return jsonify({"success": False, "message": "Solo se puede liberar una invitación reservada y sin pagar"}), 409
    ref.update({"status": "available", "email": firestore.DELETE_FIELD, "claimedAt": firestore.DELETE_FIELD})
    log.info(f"Invitación VIP {token} liberada por {g.user.get('email')}")
    return jsonify({"success": True})


@app.route('/health')
def health():
    return jsonify({"status": "ok", "env": APP_ENV, "ai": AI_PROVIDER})

# ---------- Administración (solo correos en ADMIN_EMAILS) ----------
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

def _set_active(uid, active):
    fb_auth.update_user(uid, disabled=not active)
    if not active:
        fb_auth.revoke_refresh_tokens(uid)

ADMIN_MONTH_OPTIONS = {0, 1, 2, 3, 6, 12}

def _grant_months(uid, email, months, granted_by):
    """Suma meses al plan del usuario (desde su vencimiento si sigue vigente, si no desde hoy). Devuelve la nueva fecha."""
    from datetime import date
    user_doc = get_db().collection("users").document(uid)
    current = ((user_doc.get().to_dict() or {}).get("subscription") or {})
    start = date.today()
    if current.get("until") and str(current["until"]) >= start.isoformat():
        start = date.fromisoformat(str(current["until"]))
    until = add_months(start, months).isoformat()
    sub = {"plan": f"admin-{months}m", "until": until, "provider": "admin", "grantedBy": granted_by,
           "updatedAt": firestore.SERVER_TIMESTAMP}
    user_doc.set({"uid": uid, "email": email, "subscription": sub}, merge=True)
    _sub_cache.pop(uid, None)
    return until

@app.route('/me', methods=['GET', 'OPTIONS'])
def me():
    if request.method == "OPTIONS":
        return "", 204
    claims = _verify_token()
    if not claims:
        return jsonify({"success": False}), 401
    return jsonify({"success": True, "admin": _is_admin(claims)})

@app.route('/admin/create_user', methods=['POST', 'OPTIONS'])
@require_admin
def admin_create_user():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    try:
        months = int(data.get("months", 1))
    except (TypeError, ValueError):
        months = -1
    if months not in ADMIN_MONTH_OPTIONS:
        return jsonify({"success": False, "message": "Plan no válido"}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"success": False, "message": "Correo no válido"}), 400
    if len(password) < 10:
        return jsonify({"success": False, "message": "La contraseña debe tener al menos 10 caracteres"}), 400
    try:
        user = fb_auth.create_user(email=email, password=password)
    except fb_auth.EmailAlreadyExistsError:
        return jsonify({"success": False, "message": "Ese correo ya está registrado"}), 409
    except Exception as e:
        log.exception("Error creando usuario: %s", e)
        return jsonify({"success": False, "message": "No se pudo crear el usuario"}), 500
    get_db().collection("users").document(user.uid).set(
        {"uid": user.uid, "email": email, "createdBy": "admin"}, merge=True)
    until = _grant_months(user.uid, email, months, g.user.get("email")) if months else None
    log.info(f"Usuario creado por admin: {user.uid} ({months} meses)")
    return jsonify({"success": True, "until": until,
                    "message": f"Usuario creado con plan hasta {until}" if until else "Usuario creado sin vencimiento"})

@app.route('/admin/grant_plan', methods=['POST', 'OPTIONS'])
@require_admin
def admin_grant_plan():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    try:
        months = int(data.get("months", 0))
    except (TypeError, ValueError):
        months = 0
    if months not in ADMIN_MONTH_OPTIONS or months == 0:
        return jsonify({"success": False, "message": "Elige 1, 2, 3, 6 o 12 meses"}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"success": False, "message": "Correo no válido"}), 400
    try:
        user = fb_auth.get_user_by_email(email)
    except fb_auth.UserNotFoundError:
        return jsonify({"success": False, "message": "Usuario no encontrado"}), 404
    if user.disabled:
        fb_auth.update_user(user.uid, disabled=False)
    until = _grant_months(user.uid, email, months, g.user.get("email"))
    log.info(f"Admin asignó {months} meses a {user.uid} (hasta {until})")
    return jsonify({"success": True, "until": until, "message": f"Plan activo hasta {until}"})

@app.route('/admin/users', methods=['GET', 'OPTIONS'])
@require_admin
def admin_list_users():
    """Lista todas las cuentas con su estado: active | disabled | expired | no_plan."""
    from datetime import date, datetime, timezone
    today = date.today().isoformat()
    try:
        users = list(fb_auth.list_users().iterate_all())
        db = get_db()
        refs = [db.collection("users").document(u.uid) for u in users]
        docs = {d.id: (d.to_dict() or {}) for d in db.get_all(refs)} if refs else {}
    except Exception as e:
        log.exception("Error listando usuarios: %s", e)
        return jsonify({"success": False, "message": "No se pudo cargar la lista de usuarios"}), 500
    paid = _paid_orders_by_uid()
    out = []
    for u in users:
        data = docs.get(u.uid, {})
        until = (data.get("subscription") or {}).get("until")
        meta = u.user_metadata
        created = datetime.fromtimestamp((meta.creation_timestamp or 0) / 1000, tz=timezone.utc).date().isoformat()
        last = meta.last_sign_in_timestamp
        if u.disabled:
            status = "disabled"
        elif until:
            status = "expired" if str(until) < today else "active"
        elif data.get("createdBy") == "admin" or created < LEGACY_CUTOFF:
            status = "active"
        else:
            status = "no_plan"
        prog = data.get("progress") or {}
        pays = paid.get(u.uid, [])
        out.append({
            "email": u.email or "", "status": status, "until": str(until) if until else None,
            "plan": (data.get("subscription") or {}).get("plan"), "created": created,
            "lastLogin": datetime.fromtimestamp(last / 1000, tz=timezone.utc).isoformat() if last else None,
            "admin": (u.email or "").lower() in ADMIN_EMAILS,
            "origin": _account_origin(data, created, pays),
            "payments": len(pays), "paidTotal": sum(int(o.get("amount") or 0) for o in pays),
            "xp": int(prog.get("xp") or 0), "activities": sum(int(v or 0) for v in (prog.get("activity") or {}).values()),
            "lastActivity": _last_activity(prog),
        })
    order = {"active": 0, "no_plan": 1, "expired": 2, "disabled": 3}
    out.sort(key=lambda x: (order[x["status"]], x["email"]))
    return jsonify({"success": True, "users": out})

def _paid_orders_by_uid():
    """Órdenes pagadas en Mercado Pago agrupadas por uid."""
    out = {}
    try:
        for d in _where(get_db().collection("orders"), "status", "==", "paid").stream():
            o = d.to_dict() or {}
            if o.get("uid"):
                out.setdefault(o["uid"], []).append(o)
    except Exception as e:
        log.warning(f"No se pudieron leer las órdenes pagadas: {e}")
    return out

def _account_origin(data, created, pays):
    """Cómo obtuvo acceso la cuenta: mercadopago | admin | admin+mercadopago | legacy | self (registro sin plan)."""
    sub = data.get("subscription") or {}
    by_admin = data.get("createdBy") == "admin" or sub.get("provider") == "admin"
    by_mp = bool(pays) or sub.get("provider") == "mercadopago"
    if by_admin and by_mp:
        return "admin+mercadopago"
    if by_mp:
        return "mercadopago"
    if by_admin:
        return "admin"
    return "legacy" if created < LEGACY_CUTOFF else "self"

def _last_activity(prog):
    log_ = prog.get("log") or []
    if log_ and isinstance(log_[-1], dict) and log_[-1].get("t"):
        return log_[-1]["t"]
    return prog.get("lastActiveDate")

def _ts(v):
    try:
        return v.isoformat() if v else None
    except Exception:
        return str(v)

@app.route('/admin/user_detail', methods=['GET', 'OPTIONS'])
@require_admin
def admin_user_detail():
    """Detalle de una cuenta: origen, pagos de Mercado Pago, actividad por módulo e historial reciente."""
    from datetime import datetime, timezone
    email = str(request.args.get("email", "")).strip().lower()
    if not EMAIL_RE.match(email):
        return jsonify({"success": False, "message": "Correo no válido"}), 400
    try:
        u = fb_auth.get_user_by_email(email)
    except fb_auth.UserNotFoundError:
        return jsonify({"success": False, "message": "Usuario no encontrado"}), 404
    db = get_db()
    data = db.collection("users").document(u.uid).get().to_dict() or {}
    prog = data.get("progress") or {}
    created = datetime.fromtimestamp((u.user_metadata.creation_timestamp or 0) / 1000, tz=timezone.utc).date().isoformat()
    orders = []
    try:
        for d in _where(db.collection("orders"), "email", "==", email).stream():
            o = d.to_dict() or {}
            orders.append({"plan": o.get("plan"), "amount": o.get("amount"), "status": o.get("status"),
                           "createdAt": _ts(o.get("createdAt")), "paidAt": _ts(o.get("paidAt")), "paymentId": o.get("paymentId")})
    except Exception as e:
        log.warning(f"No se pudieron leer las órdenes de {email}: {e}")
    orders.sort(key=lambda o: o.get("createdAt") or "", reverse=True)
    pays = [o for o in orders if o["status"] == "paid"]
    sub = data.get("subscription") or {}
    return jsonify({"success": True, "user": {
        "email": email, "name": data.get("displayName") or u.display_name or "", "created": created,
        "origin": _account_origin(data, created, pays), "createdBy": data.get("createdBy"),
        "subscription": {"plan": sub.get("plan"), "until": sub.get("until"), "provider": sub.get("provider"), "grantedBy": sub.get("grantedBy")},
        "level": data.get("level"),
        "progress": {"xp": prog.get("xp", 0), "streak": prog.get("streak", 0), "bestStreak": prog.get("bestStreak", 0),
                     "lastActiveDate": prog.get("lastActiveDate"), "activity": prog.get("activity") or {},
                     "dailyXp": prog.get("dailyXp") or {}, "lessonsCompleted": len((prog.get("lessons") or {}).get("completed") or [])},
        "log": list(reversed((prog.get("log") or [])[-100:])),
        "tutorClasses": len(((data.get("tutor") or {}).get("history")) or []),
        "orders": orders,
    }})

# ---------- Estado y costos de OpenAI ----------
# OPENAI_ADMIN_KEY (sk-admin-...) es opcional: sin ella no se pueden consultar costos (API de organización).
OPENAI_ADMIN_KEY = os.getenv("OPENAI_ADMIN_KEY", "").strip()
_oa_cache = {}

def _cached(key, ttl, fn):
    hit = _oa_cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    value = fn()
    _oa_cache[key] = (time.time(), value)
    return value

def _openai_status():
    """Petición mínima (1 token) para saber si la clave funciona y tiene saldo."""
    if not client:
        return {"state": "no_key", "message": "No hay OPENAI_API_KEY configurada"}
    t0 = time.time()
    try:
        client.chat.completions.create(model=OPENAI_MODEL, max_tokens=1,
                                       messages=[{"role": "user", "content": "ok"}])
        return {"state": "ok", "message": "OpenAI responde y tiene saldo", "latencyMs": int((time.time() - t0) * 1000)}
    except Exception as e:
        text = str(e)
        code = getattr(e, "code", None) or ""
        status = getattr(e, "status_code", None)
        if code == "insufficient_quota" or "insufficient_quota" in text:
            return {"state": "no_credit", "message": "Sin saldo: hay que agregar créditos en OpenAI"}
        if status == 401:
            return {"state": "invalid_key", "message": "La clave de OpenAI no es válida o fue revocada"}
        if status == 429:
            return {"state": "rate_limited", "message": "OpenAI está limitando las peticiones (límite de velocidad)"}
        log.warning("Estado OpenAI: %s", text[:300])
        return {"state": "error", "message": "No se pudo contactar a OpenAI"}

def _usd_cop():
    try:
        r = httpx.get("https://open.er-api.com/v6/latest/USD", timeout=8)
        rate = r.json().get("rates", {}).get("COP")
        if rate:
            return {"rate": float(rate), "source": "open.er-api.com"}
    except Exception as e:
        log.warning("Tasa USD/COP: %s", e)
    fallback = os.getenv("USD_COP_RATE")
    return {"rate": float(fallback), "source": "USD_COP_RATE"} if fallback else {"rate": None, "source": None}

def _openai_costs():
    """Costos diarios de los últimos 31 días (requiere OPENAI_ADMIN_KEY)."""
    if not OPENAI_ADMIN_KEY:
        return {"available": False, "reason": "no_admin_key"}
    from datetime import datetime, timezone, timedelta
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=30)
    params = {"start_time": int(start.timestamp()), "bucket_width": "1d", "limit": 31}
    days, page = {}, None
    try:
        for _ in range(5):
            if page:
                params["page"] = page
            r = httpx.get("https://api.openai.com/v1/organization/costs", params=params, timeout=15,
                          headers={"Authorization": f"Bearer {OPENAI_ADMIN_KEY}"})
            if r.status_code in (401, 403):
                return {"available": False, "reason": "admin_key_invalid"}
            r.raise_for_status()
            body = r.json()
            for b in body.get("data", []):
                day = datetime.fromtimestamp(b["start_time"], tz=timezone.utc).date().isoformat()
                days[day] = days.get(day, 0.0) + sum(float((x.get("amount") or {}).get("value") or 0) for x in b.get("results", []))
            if not body.get("has_more"):
                break
            page = body.get("next_page")
    except Exception as e:
        log.warning("Costos OpenAI: %s", e)
        return {"available": False, "reason": "error"}
    today = datetime.now(timezone.utc).date()
    month = today.isoformat()[:7]
    series = [{"date": d, "usd": round(v, 4)} for d, v in sorted(days.items())]
    return {"available": True, "daily": series,
            "todayUsd": round(days.get(today.isoformat(), 0.0), 4),
            "monthUsd": round(sum(v for d, v in days.items() if d.startswith(month)), 4),
            "last30Usd": round(sum(days.values()), 4)}

def _spent_since(daily, since):
    return round(sum(x["usd"] for x in daily if x["date"] >= since), 4)

@app.route('/admin/openai', methods=['GET', 'OPTIONS'])
@require_admin
def admin_openai():
    refresh = request.args.get("refresh") == "1"
    if refresh:
        _oa_cache.pop("status", None); _oa_cache.pop("costs", None)
    status = _cached("status", 300, _openai_status)
    costs = _cached("costs", 600, _openai_costs)
    fx = _cached("fx", 6 * 3600, _usd_cop)
    credit = (get_db().collection("config").document("openai").get().to_dict() or {}).get("credit")
    if credit and costs.get("available"):
        spent = _spent_since(costs["daily"], credit["since"])
        credit = {**credit, "spentUsd": spent, "remainingUsd": round(float(credit["amountUsd"]) - spent, 2)}
    return jsonify({"success": True, "provider": AI_PROVIDER, "model": OPENAI_MODEL,
                    "status": status, "costs": costs, "fx": fx, "credit": credit})

@app.route('/admin/openai/credit', methods=['POST', 'OPTIONS'])
@require_admin
def admin_openai_credit():
    """Registra el saldo cargado en OpenAI (la API no expone el saldo); el restante se estima con los costos."""
    from datetime import date
    data = request.get_json(silent=True) or {}
    try:
        amount = round(float(data.get("amountUsd")), 2)
    except (TypeError, ValueError):
        amount = -1
    since = str(data.get("since") or date.today().isoformat())[:10]
    if amount <= 0 or not re.match(r"^\d{4}-\d{2}-\d{2}$", since):
        return jsonify({"success": False, "message": "Indica un monto en dólares y una fecha válida"}), 400
    get_db().collection("config").document("openai").set(
        {"credit": {"amountUsd": amount, "since": since, "by": g.user.get("email")}}, merge=True)
    return jsonify({"success": True, "message": "Saldo registrado"})

@app.route('/admin/set_active', methods=['POST', 'OPTIONS'])
@require_admin
def admin_set_active():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    active = bool(data.get("active"))
    try:
        user = fb_auth.get_user_by_email(email)
    except fb_auth.UserNotFoundError:
        return jsonify({"success": False, "message": "Usuario no encontrado"}), 404
    if not active and email in ADMIN_EMAILS:
        return jsonify({"success": False, "message": "No puedes deshabilitar una cuenta de administrador"}), 400
    _set_active(user.uid, active)
    return jsonify({"success": True, "message": "Usuario habilitado" if active else "Usuario deshabilitado"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv("PORT", "8080")), debug=False)
