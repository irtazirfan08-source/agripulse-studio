import React, { useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import './App.css';

const API_BASE = 'http://127.0.0.1:8000';
const BAR_COLORS = ['#22c55e', '#eab308', '#ef4444', '#38bdf8'];

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  
  // Environmental & Symptom Telemetry Sliders
  const [temperature, setTemperature] = useState(28.5);
  const [humidity, setHumidity] = useState(75.0);
  const [exposureDays, setExposureDays] = useState(7);
  const [symptomScore, setSymptomScore] = useState(6);

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
    }
  };

  const handleDiagnose = async () => {
    if (!selectedFile) {
      alert('Please select an image sample first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('temperature', temperature);
    formData.append('humidity', humidity);
    formData.append('exposure_days', exposureDays);
    formData.append('symptom_score', symptomScore);

    setLoading(true);

    try {
      const response = await fetch(`${API_BASE}/api/diagnose`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || 'Diagnosis failed');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      alert(`Error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="studio-container">
      {/* Header */}
      <header className="header">
        <div>
          <h1>🌱 AgriPulse / BioSense Diagnostic Suite</h1>
          <p className="header-subtitle">
            Multimodal Crop Health Analysis & Explainable Grad-CAM Vision
          </p>
        </div>
        <span className="badge">Vision Transformer + Tabular MLP Active</span>
      </header>

      {/* Main Workspace */}
      <div className="workspace-grid">
        {/* Left Panel: Telemetry Sliders & Image Upload */}
        <div className="panel-card">
          <div className="panel-header">
            <span>📡 Telemetry & Diagnostic Inputs</span>
            <span>Multimodal Pipeline</span>
          </div>

          <div className="form-content">
            {/* Image Dropzone */}
            <label className="upload-dropzone">
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleFileChange}
                style={{ display: 'none' }}
              />
              <p style={{ fontWeight: 600, color: '#f8fafc' }}>
                {selectedFile ? `Selected: ${selectedFile.name}` : '📁 Upload Symptom Leaf Image'}
              </p>
              <p style={{ fontSize: '0.75rem', color: '#94a3b8', marginTop: '4px' }}>
                PNG, JPG, or WebP
              </p>
            </label>

            {/* Slider 1: Ambient Temperature */}
            <div className="telemetry-group">
              <div className="slider-label">
                <span>Ambient Temperature</span>
                <span>{temperature}°C</span>
              </div>
              <input
                type="range"
                min="10"
                max="45"
                step="0.5"
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
              />
            </div>

            {/* Slider 2: Relative Humidity */}
            <div className="telemetry-group">
              <div className="slider-label">
                <span>Relative Humidity</span>
                <span>{humidity}%</span>
              </div>
              <input
                type="range"
                min="20"
                max="100"
                step="1"
                value={humidity}
                onChange={(e) => setHumidity(parseFloat(e.target.value))}
              />
            </div>

            {/* Slider 3: Symptom Exposure Days */}
            <div className="telemetry-group">
              <div className="slider-label">
                <span>Symptom Exposure</span>
                <span>{exposureDays} Days</span>
              </div>
              <input
                type="range"
                min="1"
                max="30"
                step="1"
                value={exposureDays}
                onChange={(e) => setExposureDays(parseInt(e.target.value))}
              />
            </div>

            {/* Slider 4: Tabular Severity Score */}
            <div className="telemetry-group">
              <div className="slider-label">
                <span>Lesion Spread Score</span>
                <span>{symptomScore} / 10</span>
              </div>
              <input
                type="range"
                min="1"
                max="10"
                step="0.5"
                value={symptomScore}
                onChange={(e) => setSymptomScore(parseFloat(e.target.value))}
              />
            </div>

            <button
              onClick={handleDiagnose}
              disabled={loading || !selectedFile}
              className="btn-diagnose"
            >
              {loading ? 'Running Multimodal Inference...' : '🔬 Run Full Diagnostic'}
            </button>
          </div>
        </div>

        {/* Right Panel: Verdict, Grad-CAM & Recharts */}
        <div className="results-container">
          {result ? (
            <>
              {/* Verdict Card */}
              <div className="verdict-card">
                <div>
                  <div className="verdict-title">Primary Diagnostic Condition</div>
                  <div className="verdict-value">{result.prediction}</div>
                </div>
                <div>
                  <div className="verdict-title" style={{ textAlign: 'right' }}>Confidence</div>
                  <div className="confidence-chip">{result.confidence}</div>
                </div>
              </div>

              {/* Side-by-Side Visuals: Original vs Grad-CAM */}
              <div className="visualizer-grid">
                <div className="image-preview-card">
                  <div className="image-preview-title">Original Specimen</div>
                  <div className="image-wrapper">
                    <img src={result.original_image} alt="Original Specimen" />
                  </div>
                </div>

                <div className="image-preview-card">
                  <div className="image-preview-title">🔥 Explainable Grad-CAM Heatmap</div>
                  <div className="image-wrapper">
                    <img src={result.gradcam_image} alt="Grad-CAM Overlay" />
                  </div>
                </div>
              </div>

              {/* Recharts Probability Distribution */}
              <div className="chart-card">
                <div className="chart-title">📊 Multimodal Condition Probabilities (%)</div>
                <div style={{ width: '100%', height: 220 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={result.chart_data} layout="vertical" margin={{ left: 40, right: 30, top: 10, bottom: 10 }}>
                      <XAxis type="number" domain={[0, 100]} stroke="#64748b" />
                      <YAxis
                        type="category"
                        dataKey="condition"
                        stroke="#94a3b8"
                        width={160}
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#1e293b', borderColor: '#334155', color: '#fff' }}
                        formatter={(val) => [`${val}%`, 'Probability']}
                      />
                      <Bar dataKey="confidence" radius={[0, 6, 6, 0]}>
                        {result.chart_data.map((_, index) => (
                          <Cell key={`cell-${index}`} fill={BAR_COLORS[index % BAR_COLORS.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          ) : (
            <div className="placeholder-box">
              <p>Upload a crop/plant sample image and adjust environmental sliders to view multimodal diagnoses, Grad-CAM attention heatmaps, and probability graphs.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;