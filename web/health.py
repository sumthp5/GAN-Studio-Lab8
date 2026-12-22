
import json
import logging
import time
import urllib.request
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "dcgan.onnx"

CHECKS_TOTAL = Counter(
    "gan_health_checks_total",
    "Total number of health checks",
    ["status"]
)

CHECK_DURATION = Histogram(
    "gan_health_check_duration_seconds",
    "Health check duration in seconds"
)

WEB_AVAILABLE = Gauge(
    "gan_web_available",
    "Streamlit availability: 1=available, 0=unavailable"
)

MODEL_AVAILABLE = Gauge(
    "gan_model_available",
    "ONNX model availability: 1=available, 0=unavailable"
)


def run_health_check():
    start = time.perf_counter()

    try:
        with urllib.request.urlopen(
            "http://gan-studio:8501/_stcore/health",
            timeout=5
        ) as response:
            if response.status != 200:
                raise RuntimeError("Streamlit unavailable")

        WEB_AVAILABLE.set(1)

        session = ort.InferenceSession(
            str(MODEL),
            providers=["CPUExecutionProvider"]
        )

        z = np.random.default_rng(42).standard_normal(
            (1, 100)
        ).astype(np.float32)

        y = session.run(
            None,
            {session.get_inputs()[0].name: z}
        )[0]

        if y.shape != (1, 3, 32, 32):
            raise RuntimeError("Invalid output shape")

        if not np.isfinite(y).all():
            raise RuntimeError("Invalid output values")

        MODEL_AVAILABLE.set(1)

        result = {
            "status": "healthy",
            "web": "available",
            "model": "dcgan",
            "runtime": "ONNX Runtime",
            "inference": "passed",
            "output_shape": list(y.shape),
            "check_ms": round(
                (time.perf_counter() - start) * 1000, 2
            )
        }

        CHECKS_TOTAL.labels(status="success").inc()
        logging.info("Health check passed: %s", result)
        return 200, result

    except Exception as exc:
        MODEL_AVAILABLE.set(0)

        result = {
            "status": "unhealthy",
            "error": str(exc)
        }

        CHECKS_TOTAL.labels(status="failure").inc()
        logging.exception("Health check failed")
        return 503, result

    finally:
        CHECK_DURATION.observe(time.perf_counter() - start)


class HealthHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path == "/metrics":
            body = generate_latest()
            self.send_response(200)
            self.send_header(
                "Content-Type", CONTENT_TYPE_LATEST
            )
            self.send_header(
                "Content-Length", str(len(body))
            )
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/health":
            status, result = run_health_check()
            body = json.dumps(result).encode("utf-8")

            self.send_response(status)
            self.send_header(
                "Content-Type", "application/json"
            )
            self.send_header(
                "Content-Length", str(len(body))
            )
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(404)

    def log_message(self, format, *args):
        logging.info(format, *args)


if __name__ == "__main__":
    logging.info("Health service started on port 8000")
    ThreadingHTTPServer(
        ("0.0.0.0", 8000),
        HealthHandler
    ).serve_forever()
