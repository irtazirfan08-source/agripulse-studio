# AgriPulse / BioSense Diagnostic Suite 🌱🔥

A multimodal crop health diagnosis and visual explainability platform powered by PyTorch (Vision Feature Extractor + Tabular MLP), FastAPI, and an interactive React dashboard with Recharts.

## System Architecture

- **Multimodal Neural Fusion**:
  - **Vision Branch**: Convolutional deep feature extractor capturing spatial lesion morphology.
  - **Tabular MLP Branch**: Multi-layer perceptron embedding environmental telemetry (Temperature, Humidity, Exposure Days, Symptom Score).
  - **Fusion Classification Head**: Dense multi-class classifier outputting condition probability distributions.
- **Visual Explainability (Grad-CAM)**:
  - Gradient-weighted Class Activation Mapping computed from the final convolutional feature maps.
  - Jet colormap projection and alpha-blended heatmap overlay over original specimen scans.
- **Backend API**: FastAPI REST endpoints handling multipart image uploads, tabular float parsing, and Base64 stream serialization.
- **Frontend Studio**: React (Vite) interface featuring real-time environmental sliders, side-by-side Grad-CAM specimen viewers, and horizontal probability bar charts via Recharts.

## Directory Layout

```text
agripulse_studio/
├── backend/
│   ├── src/
│   │   ├── model.py       # Multimodal PyTorch architecture with Grad-CAM hooks
│   │   └── pipeline.py    # Tensor pre-processing, CAM generation & inference engine
│   ├── main.py            # FastAPI REST API endpoints
│   └── requirements.txt
└── frontend/
    ├── src/               # React UI, telemetry sliders & Recharts visualizations
    ├── package.json
    └── vite.config.js