import os

# Render sets PORT. Binding to 0.0.0.0 is required for external traffic.
bind = f"0.0.0.0:{os.environ.get('PORT', '5000')}"

# One worker keeps memory predictable because each worker loads TensorFlow +
# the Keras model + the InceptionV3 backbone into its own process.
workers = int(os.environ.get("WEB_CONCURRENCY", "1"))
threads = int(os.environ.get("GUNICORN_THREADS", "4"))
worker_class = "gthread"

# Inference (and the first cold model load) can exceed Gunicorn's 30s default.
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "300"))
graceful_timeout = int(os.environ.get("GUNICORN_GRACEFUL_TIMEOUT", "30"))

accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()
capture_output = True
