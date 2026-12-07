<div align="center">

# 🫁 FedDG-GATNet

### A Federated Dynamic Graph-Based Pneumonia Detection Framework

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow_&_Keras_3-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Git LFS](https://img.shields.io/badge/Model_Weights-Git_LFS-2EB872?style=for-the-badge&logo=git&logoColor=white)](https://git-lfs.com/)

</div>

---

## 📌 Overview & Project Description

**FedDG-GATNet** is a pure-Python medical AI web application built with **TensorFlow / Keras 3**, **OpenCV**, **scikit-learn**, and **Streamlit** for explainable **pneumonia detection from frontal chest X-ray radiographs**.

Instead of relying purely on standalone CNN predictions, the framework extracts a `512`-dimensional representation via a fine-tuned **EfficientNetV2** backbone (`feature_extractor.h5`), dynamically matches it against `2,031` stored reference embeddings (`reference_features.npy` and `reference_labels.npy`) to construct a `2,032`-node adaptive k-NN neighborhood graph, and performs edge-weighted relational classification through custom **EdgeAwareGATv2** graph attention layers (`feddg_gatnet_model.h5`). Every diagnosis includes **Grad-CAM visual explanations**, **downloadable PDF reports**, **JSON prediction exports**, and a **Pneumonia Care Awareness dashboard**.

---

## ✨ Key Features

- **Fine-Tuned EfficientNetV2 + EdgeAwareGATv2 Pipeline** — Combines `512`-D deep radiograph embeddings with edge-aware graph attention inference (`2,032` graph nodes per query).
- **Dynamic k-NN Reference Neighborhood** — Compares each uploaded chest X-ray against `2,031` reference cases and reports exact *Normal* vs *Pneumonia* neighbor breakdowns.
- **Explainable Grad-CAM Visualization** — Generates side-by-side heatmaps highlighting lung regions driving each classification decision.
- **Multi-Layer Chest X-Ray Validation Gate** — Uses OpenCV channel alignment, HSV saturation/colorfulness checks, edge density, texture energy, and entropy filtering to reject non-radiograph images before inference.
- **Clinical PDF Report & JSON Export** — Automatically compiles patient summary, probabilities, graph metrics, X-ray image, and Grad-CAM overlay into a downloadable PDF report and structured JSON record.
- **Healthcare Awareness Dashboard** — Dedicated patient-safety layer detailing pneumonia symptoms, daily prevention habits, emergency warning signs, and medical disclaimers.

---

## 🎨 Application Screenshots

### Home & Secure Chest X-Ray Analysis
| Home & 4-Step AI Pipeline | Upload Chest X-Ray & Validation Gate |
|---|---|
| ![FedDG-GATNet Home](screenshots/01_home.png) | ![Chest X-ray Upload](screenshots/04_upload_analysis.png) |

### Live Prediction Result & Grad-CAM Explainability
| Diagnostic Result & Dynamic Graph Context | Side-by-Side X-Ray, Grad-CAM & PDF Report |
|---|---|
| ![Prediction Result](screenshots/02_result_summary.png) | ![Grad-CAM & PDF Report](screenshots/03_result_gradcam.png) |

### Research Architecture & Healthcare Awareness
| Research Framework & Model Artifacts | Pneumonia Care Guidance |
|---|---|
| ![Research Architecture](screenshots/05_research_framework.png) | ![Healthcare Awareness](screenshots/06_awareness_overview.png) |

| Emergency Warning Signs & Medical Disclaimer |
|---|
| ![Emergency Signs & Disclaimer](screenshots/07_awareness_emergency.png) |

---

## 🧬 Architecture & Model Artifacts

| Artifact | Purpose |
|---|---|
| `model/feature_extractor.h5` | Fine-tuned EfficientNetV2 extractor producing `512`-D chest X-ray embeddings |
| `model/feddg_gatnet_model.h5` | Custom `EdgeAwareGATv2` graph attention classifier for Normal vs Pneumonia prediction |
| `model/reference_features.npy` | Reference node embeddings (`2,031` samples) used to construct the adaptive graph |
| `model/reference_labels.npy` | Class labels providing diagnostic neighborhood context |

---

## 🚀 Run Locally

**Prerequisites:** Python `3.11` with Git LFS pulled for `.h5` and `.npy` files inside `model/`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, you can also run the provided launcher:

```powershell
.\run_app.ps1
```

---

## ☁️ Streamlit Deployment

1. Push this repository (including Git LFS-tracked `.h5` and `.npy` files inside `model/`) to GitHub.
2. Deploy on **Streamlit Community Cloud** choosing `app.py` as the main file.
3. Detailed deployment instructions are available in [`DEPLOY_STREAMLIT.md`](DEPLOY_STREAMLIT.md).

---

## ⚠️ Medical Disclaimer

*This system is intended for research and educational purposes only. It does not replace professional medical diagnosis or treatment. Always consult a licensed healthcare professional for clinical evaluation.*

---

## 👨‍💻 Author

**Mesbah Uddin Bhuiyan**  
Portfolio: [mesbah74.github.io/Mesbah-](https://mesbah74.github.io/Mesbah-/) · GitHub: [@mesbah74](https://github.com/mesbah74)
