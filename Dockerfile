FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV FLASK_ENV=production
ENV PORT=8080
EXPOSE 8080
# 1 proceso con 8 hilos (las peticiones esperan a la IA, no usan CPU) y 180 s de límite:
# con la configuración por defecto (1 petición a la vez, 30 s) los estudiantes veían "no pudimos conectar".
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--worker-class", "gthread", "--workers", "1", "--threads", "8", "--timeout", "180", "--graceful-timeout", "30", "--keep-alive", "5", "app:app"]