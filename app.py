import os
from flask import Flask, request, jsonify, send_from_directory
from openai import OpenAI
import re
import time
import base64
from dotenv import load_dotenv
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Habilitar CORS para todos los dominios

# Cargar variables de entorno desde .env
load_dotenv()

# Configurar OpenAI API
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("No OPENAI_API_KEY found in environment variables")
client = OpenAI(api_key=api_key)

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
        print(f"Error converting audio to base64: {str(e)}")
        return None

def transcribe_audio(audio_data):
    """Transcribe audio using OpenAI Whisper"""
    try:
        # Guardar el audio temporalmente como archivo
        temp_file = "temp_audio.webm"
        with open(temp_file, "wb") as f:
            f.write(audio_data)
        
        # Transcribir el audio usando Whisper
        with open(temp_file, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
        
        # Eliminar el archivo temporal
        os.remove(temp_file)
        
        print(f"Audio transcribed: {transcription[:100]}...")
        return transcription.strip()
    
    except Exception as e:
        print(f"Whisper transcription failed: {str(e)}")
        return None

def process_with_openai(audio_data, prompt_text):
    try:
        if not audio_data or len(audio_data) == 0:
            return "[color=ff0000]Error: Empty audio data[/color]"

        print(f"Processing audio with OpenAI, size: {len(audio_data)} bytes")
        
        # Transcribir el audio a texto
        transcription = transcribe_audio(audio_data)
        if not transcription:
            return "[color=ff0000]Error: Failed to transcribe audio[/color]"
        
        # Combinar el prompt con la transcripción
        full_prompt = f"{prompt_text}\n\nUser audio transcription: {transcription}"
        
        # Estructura para chat.completions (solo texto, usando la transcripción)
        messages = [
            {
                "role": "user",
                "content": full_prompt
            }
        ]
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=500
        )
        
        response_text = response.choices[0].message.content.strip()
        print(f"OpenAI response received: {response_text[:100]}...")
        
        # Validación adicional: si la respuesta no contiene [en] o [es], forzarla a un formato válido
        if not re.search(r'\[(es|en)\]', response_text):
            print("Warning: Response does not contain [en] or [es] tags. Forcing default format.")
            response_text = f"[en]{response_text}\n[es]Traducción no disponible, intenta de nuevo."
        
        return response_text
    
    except Exception as e:
        print(f"OpenAI processing failed: {str(e)}")
        return f"[color=ff0000]OpenAI error: {str(e)}[/color]"

def process_conversation_with_openai(audio_data, scenario, last_question):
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
        You are a conversation partner in this scenario: {scenarios.get(scenario, scenarios['friends'])}.
        The user is the customer or participant seeking interaction, not the service provider.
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
        
    except Exception as e:
        print(f"OpenAI processing failed: {str(e)}")
        return f"[color=ff0000]Error: {str(e)}[/color]", [{'text': f'[color=ff0000]{str(e)}[/color]', 'lang': 'es', 'duration': 0}]

def process_intro_text(text, scenario):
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
        You are starting a conversation in this scenario: {scenarios.get(scenario, scenarios['friends'])}.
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
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=500
        )
        
        response_text = response.choices[0].message.content.strip()
        
        # Validación adicional: forzar formato [en] si no está presente
        if not re.search(r'\[en\]', response_text):
            print("Warning: Intro response does not contain [en] tags. Forcing default format.")
            response_text = f"[en]{response_text}"
        
        if not response_text:
            return "[color=ff0000]Empty response[/color]", [{'text': '[color=ff0000]Empty response[/color]', 'lang': 'es', 'duration': 0}]
        
        segments = extract_segments(response_text)
        if not segments:
            return "[color=ff0000]Invalid format[/color]", [{'text': '[color=ff0000]Invalid format[/color]', 'lang': 'es', 'duration': 0}]
        
        response_parts = [{'text': text, 'lang': lang, 'duration': 0} for lang, text in segments]
        return response_text, response_parts
        
    except Exception as e:
        print(f"OpenAI processing failed for intro: {str(e)}")
        return f"[color=ff0000]Error: {str(e)}[/color]", [{'text': f'[color=ff0000]{str(e)}[/color]', 'lang': 'es', 'duration': 0}]

@app.route('/process_intro', methods=['POST', 'OPTIONS'])
def process_intro():
    if request.method == 'OPTIONS':
        return '', 200
        
    try:
        if not request.is_json:
            return error_response('Request must be JSON')
            
        data = request.get_json()
        if not data or 'text' not in data or 'scenario' not in data:
            return error_response('Missing text or scenario')
            
        text = data['text']
        scenario = data['scenario']
        
        response_text, response_parts = process_intro_text(text, scenario)
        
        return jsonify({
            'success': '[color=ff0000]' not in response_text,
            'response': response_parts
        })
        
    except Exception as e:
        print(f"Server error in process_intro: {str(e)}")
        return error_response(f'Server error: {str(e)}')

@app.route('/process_conversation', methods=['POST', 'OPTIONS'])
def process_conversation():
    if request.method == 'OPTIONS':
        return '', 200
        
    try:
        if 'audio' not in request.files:
            return error_response('Missing audio file')
            
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return error_response('No selected file')
            
        scenario = request.form.get('scenario', 'friends')
        last_question = request.form.get('lastQuestion', '')
        
        audio_data = audio_file.read()
        if len(audio_data) < 100:
            return error_response('Audio too short')
        
        response_text, response_parts = process_conversation_with_openai(audio_data, scenario, last_question)
        
        return jsonify({
            'success': '[color=ff0000]' not in response_text,
            'response': response_parts
        })
        
    except Exception as e:
        print(f"Server error in process_conversation: {str(e)}")
        return error_response(f'Server error: {str(e)}')

@app.route('/process_audio', methods=['POST', 'OPTIONS'])
def process_audio():
    if request.method == 'OPTIONS':
        return '', 200
        
    try:
        if 'audio' not in request.files:
            return error_response('No audio file received')
            
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return error_response('Empty filename')
            
        audio_data = audio_file.read()
        if len(audio_data) < 100:
            return error_response('Audio too short')
        
        prompt = f"""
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
            'feedback': response_parts
        })
        
    except Exception as e:
        print(f"Server error in process_audio: {str(e)}")
        return error_response(f'Server error: {str(e)}')

@app.route('/')
def index():
    return send_from_directory('../public', 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('../public', filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)