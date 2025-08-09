use axum::{Json, Router, extract::State, routing::post};
use ndarray::prelude::*;
use ort::{GraphOptimizationLevel, Session, Tensor};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Deserialize)]
struct PredictionInput {
    // Expecting a 2D array: Vec<Vec<f32>>
    input: Vec<Vec<f32>>,
}

#[derive(Debug, Serialize)]
struct PredictionOutput {
    predictions: Vec<i64>,
}

async fn predict(
    State(session): State<Arc<Session>>,
    Json(payload): Json<PredictionInput>,
) -> Result<Json<PredictionOutput>, axum::http::StatusCode> {
    // Validate input
    if payload.input.is_empty() || payload.input[0].is_empty() {
        return Err(axum::http::StatusCode::BAD_REQUEST);
    }

    // Convert input to ndarray
    let shape = (payload.input.len(), payload.input[0].len());
    let flat: Vec<f32> = payload.input.into_iter().flatten().collect();
    let data_ndarray =
        Array2::from_shape_vec(shape, flat).map_err(|_| axum::http::StatusCode::BAD_REQUEST)?;

    // Convert to tensor
    let tensor = Tensor::from_array(data_ndarray)
        .map_err(|_| axum::http::StatusCode::INTERNAL_SERVER_ERROR)?;

    // Run inference
    let outputs = session
        .run(
            ort::inputs!["X" => tensor]
                .map_err(|_| axum::http::StatusCode::INTERNAL_SERVER_ERROR)?,
        )
        .map_err(|_| axum::http::StatusCode::INTERNAL_SERVER_ERROR)?;

    let predictions_tensor = outputs["output_label"]
        .try_extract_tensor::<i64>()
        .map_err(|_| axum::http::StatusCode::INTERNAL_SERVER_ERROR)?;

    let predictions: Vec<i64> = predictions_tensor.iter().copied().collect();

    Ok(Json(PredictionOutput { predictions }))
}

#[tokio::main]
async fn main() -> ort::Result<()> {
    // Load ONNX model
    let session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file("../../data/model/model.onnx")?;

    let shared_session = Arc::new(session);

    // Build Axum app
    let app = Router::new()
        .route("/prediction", post(predict))
        .with_state(shared_session);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await.unwrap();
    axum::serve(listener, app).await.unwrap();

    Ok(())
}
