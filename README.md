# Two-Stage Cinematic Sound Separation (Cinematic Sound Demixing)
--Bachelor

This repository contains the official implementation of the **Two-Stage Cinematic Sound Separation Pipeline**, designed to separate complex movie audio into three distinct stems: **Dialogue**, **Music**, and **Sound Effects**. 

By leveraging an ensemble approach combining state-of-the-art models (**HTDemucs** and **Bandit**), this framework achieves robust separation performance that outperforms single-model baselines.

---

## 📌 Features
* **Three-Stem Separation**: Specialized in isolating Dialogue, Music, and SFX from complex cinematic audio tracks.
* **Two-Stage Pipeline**: A structured separation architecture optimized for different audio characteristics and difficulty levels.
* **Model Ensemble**: Integrates predictions from **HTDemucs** and **Bandit** with a dynamic weighting mechanism for enhanced accuracy.
* **Dockerized Environment**: Fully containerized setup for Ubuntu/Linux to ensure strict reproducibility and hassle-free GPU passthrough configuration.

---

## 📐 Architecture & Methodology

The pipeline processes the input cinematic mix through a two-stage architecture:
1. **Stage 1 (Primary Separation)**: The raw audio is processed through specialized configurations of HTDemucs and Bandit to extract initial stems.
2. **Stage 2 (Refinement & Ensemble)**: The outputs are aggregated and weighted to minimize artifacts and optimize the Scale-Invariant Signal-to-Distortion Ratio (SI-SDR).



---

## 🛠️ Environment & Requirements

The project is tested and verified on **Ubuntu (Linux)** with NVIDIA GPU support. To guarantee reproducibility, we recommend running the code inside the provided Docker container.

### Prerequisites
* Docker
* NVIDIA Container Toolkit (for GPU acceleration)

