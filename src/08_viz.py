import glob
import json
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.simplefilter(action="ignore", category=UserWarning)

sns.set()

files = sorted(glob.glob("benchmark_pred*.json"))


benchmarks = []
for file in files:
    kind, model_type = file.rsplit("_", 1)
    kind = kind.replace("benchmark_pred_", "")
    model_type = model_type.replace(".json", "")

    with open(f"benchmark_pred_{kind}_{model_type}.json", "r") as f:
        data = json.load(f)

    median = data["results"][0]["median"]
    benchmarks.append({"kind": kind, "model_type": model_type, "median": median})

df = pd.DataFrame(benchmarks)

# all
sns.barplot(df, x="kind", y="median", hue="model_type")
plt.title("Model Serving Benchmark Results")
plt.savefig("model_serving_benchmark_results.png")
plt.close()


# only api serving
df_api_serving = df[df.kind != "python_plain"]

sns.barplot(df_api_serving, x="kind", y="median", hue="model_type")
plt.title("Model Serving Benchmark Results (API Serving Only)")
plt.savefig("model_serving_benchmark_results_api_serving.png")

print("Successfully saved benchmark results\n")

# ----- percentage -----
# python plain
python_plain_scikitlearn = df[df.kind == "python_plain"][
    df.model_type == "scikitlearn"
]["median"].to_list()[0]
python_plain_onnx = df[df.kind == "python_plain"][df.model_type == "onnx"][
    "median"
].to_list()[0]
python_plain_onnx_performance_boost = (
    python_plain_scikitlearn - python_plain_onnx
) / python_plain_scikitlearn
print("===== Single-Run in Python: scikit-learn vs ONNX =====")
print(f"Plain scikit-learn median runtime: {python_plain_scikitlearn:.2f}s")
print(f"Plain ONNX median runtime: {python_plain_onnx:.2f}s")
print(f"Plain ONNX performance difference: {python_plain_onnx_performance_boost:.2f}s")
print(f"Plain ONNX performance boost: {python_plain_onnx_performance_boost * 100:.2f}%")
print("")

# python fastapi
python_fastapi_scikitlearn = df[df.kind == "python_fastapi"][
    df.model_type == "scikitlearn"
]["median"].to_list()[0]
python_fastapi_onnx = df[df.kind == "python_fastapi"][df.model_type == "onnx"][
    "median"
].to_list()[0]
python_fastapi_onnx_performance_boost = (
    python_fastapi_scikitlearn - python_fastapi_onnx
) / python_fastapi_scikitlearn
print("===== Python's FastAPI: scikit-learn vs ONNX =====")
print(f"Fastapi scikit-learn median runtime: {python_fastapi_scikitlearn:.4f}s")
print(f"Fastapi ONNX median runtime: {python_fastapi_onnx:.4f}s")
print(
    f"Fastapi ONNX performance difference: {python_fastapi_onnx_performance_boost:.4f}s"
)
print(
    f"Fastapi ONNX performance boost: {python_fastapi_onnx_performance_boost * 100:.2f}%"
)
print("")


# onnx python vs rust
python_fastapi_onnx = df[df.kind == "python_fastapi"][df.model_type == "onnx"][
    "median"
].to_list()[0]
rust_axum_onnx = df[df.kind == "rust_axum"][df.model_type == "onnx"][
    "median"
].to_list()[0]
rust_axum_onnx_performance_boost = (
    python_fastapi_onnx - rust_axum_onnx
) / python_fastapi_onnx
print("===== API: Python's ONNX vs Rust's ONNX =====")
print(f"Python Fastapi ONNX median runtime: {python_fastapi_onnx:.4f}s")
print(f"Rust Axum ONNX median runtime: {rust_axum_onnx:.4f}s")
print(f"Rust Axum ONNX performance difference: {rust_axum_onnx_performance_boost:.4f}s")
print(
    f"Rust Axum ONNX performance boost: {rust_axum_onnx_performance_boost * 100:.2f}%"
)
print("")

# python scikitlearn vs rust onnx
python_fastapi_scikitlearn = df[df.kind == "python_fastapi"][
    df.model_type == "scikitlearn"
]["median"].to_list()[0]
rust_axum_onnx = df[df.kind == "rust_axum"][df.model_type == "onnx"][
    "median"
].to_list()[0]
python_scikitlearn_rust_onnx_performance_boost = (
    python_fastapi_scikitlearn - rust_axum_onnx
) / python_fastapi_scikitlearn
print("===== API: Python's scikit-learn vs Rust's ONNX =====")
print(f"Python Fastapi scikit-learn median runtime: {python_fastapi_scikitlearn:.4f}s")
print(f"Rust Axum ONNX median runtime: {rust_axum_onnx:.4f}s")
print(
    f"Python Fastapi's scikit-learn vs Rust Axum's ONNX performance difference: {python_scikitlearn_rust_onnx_performance_boost:.4f}s"
)
print(
    f"Python Fastapi's scikit-learn vs Rust Axum's ONNX performance boost: {python_scikitlearn_rust_onnx_performance_boost * 100:.2f}%"
)
