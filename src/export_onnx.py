
import json
import time
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort

from .model import build

ROOT = Path(__file__).resolve().parents[1]


def main():
    ck = torch.load(
        ROOT / "models/dcgan_best.pt",
        map_location="cpu",
        weights_only=False
    )

    z = ck["latent_dim"]
    g, _ = build("dcgan", z)
    g.load_state_dict(ck["generator"])
    g.eval()

    path = ROOT / "models/dcgan.onnx"

    torch.manual_seed(42)
    x = torch.randn(1, z)

    # Export PyTorch model to ONNX
    torch.onnx.export(
        g,
        x,
        str(path),
        opset_version=17,
        input_names=["noise"],
        output_names=["images"],
        dynamic_axes={
            "noise": {0: "batch"},
            "images": {0: "batch"}
        },
        dynamo=False
    )

    # Validate ONNX model
    onnx.checker.check_model(
        onnx.load(str(path))
    )

    session = ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"]
    )

    # Check PyTorch and ONNX equivalence
    checks = []

    for n in (1, 8, 16, 64):
        x = torch.randn(n, z)

        with torch.inference_mode():
            expected = g(x).numpy()

        actual = session.run(
            None, {"noise": x.numpy()}
        )[0]

        diff = np.abs(expected - actual)

        checks.append({
            "batch": n,
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
            "passed": bool(
                np.allclose(
                    expected,
                    actual,
                    atol=1e-4,
                    rtol=1e-4
                )
            )
        })

    # Measure inference latency
    results = []

    for n in (1, 16, 64):
        x = torch.randn(n, z).numpy()

        # Warm-up
        for _ in range(10):
            session.run(None, {"noise": x})

        times = []

        for _ in range(100):
            t = time.perf_counter()
            session.run(None, {"noise": x})
            times.append(
                (time.perf_counter() - t) * 1000
            )

        results.append({
            "batch": n,
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99))
        })

    # Save report
    report = {
        "model": "dcgan",
        "epoch": ck["epoch"],
        "opset": 17,
        "size_bytes": path.stat().st_size,
        "provider": session.get_providers()[0],
        "equivalence": checks,
        "latency": results
    }

    out = ROOT / "reports/onnx"
    out.mkdir(parents=True, exist_ok=True)

    (out / "metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))

    if not all(c["passed"] for c in checks):
        raise RuntimeError("Equivalence failed")

    print("ONNX EXPORT AND VALIDATION PASSED")


if __name__ == "__main__":
    main()
