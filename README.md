# 🔐 BioKey — Behavioral Biometrics Authentication System

> **Passwordless authentication using typing rhythm (keystroke dynamics)**
> Verify identity by *how you type*, not what you type.

🚀 Production-grade • 🧠 ML-powered • 🔐 Security-first • ⚡ Real-time

---

## ⚡ Why This Project Matters

Passwords are:

* Guessable ❌
* Reusable ❌
* Phishable ❌

**BioKey solves this** by using behavioral biometrics — a user’s **unique typing rhythm** — making authentication:

* Invisible 👁️
* Continuous 🔄
* Extremely hard to steal 🔐

---

## 🧠 Key Features

* 🧬 **Keystroke Dynamics Engine**
  Dwell time, flight time, digraph & trigraph latency, typing variance

* 🤖 **ML Ensemble System**
  SVM + Random Forest + Gradient Boosting with calibrated probabilities

* 🔄 **Continuous Authentication**
  Real-time session monitoring with drift detection (CUSUM)

* 🧠 **Adaptive Learning**
  Incremental updates with poisoning attack protection

* 🔐 **Enterprise Security**
  AES-256-GCM encryption, JWT auth, replay attack prevention

* 📊 **Explainable AI**
  Feature importance visualization for model transparency

* 🎨 **Modern UI**
  Built with Next.js + Tailwind (real-time typing visualization)

---

## 🏗️ System Architecture

```text
Frontend (Next.js)
        ↓
FastAPI Backend
        ↓
ML Pipeline (SVM + RF + GBM)
        ↓
Authentication Engine (Dynamic Threshold)
        ↓
Database + Encrypted Biometrics
```

---

## 🚀 Live Demo (Add This Later)

👉 https://your-demo-link.vercel.app
👉 API Docs: /docs

---

## ⚙️ Tech Stack

**Frontend**

* Next.js 14
* Tailwind CSS
* TypeScript

**Backend**

* FastAPI
* scikit-learn
* SQLAlchemy

**ML**

* SVM (RBF)
* Random Forest
* Gradient Boosting

**Infra**

* Docker
* Vercel (Frontend)
* Render / Railway (Backend)

---

## 📊 ML Pipeline (Simplified)

* 52-dimensional feature extraction
* StandardScaler normalization
* Ensemble prediction (weighted averaging)
* Dynamic threshold per user

**Metrics:**

* Accuracy: ~95%
* EER: <5%
* FAR/FRR: Tunable

---

## 🔐 Security Highlights

* AES-256-GCM encrypted biometric data
* JWT-based authentication
* Replay attack protection (nonce + timestamp)
* Cancelable biometric templates

---

## 🚀 Quick Start

### 1. Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

---

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

---

### 3. Docker

```bash
docker-compose up --build
```

---

## 📁 Project Structure

```bash
backend/
frontend/
docker-compose.yml
```

---

## 💼 Resume Highlights

* Built a **passwordless authentication system** using behavioral biometrics
* Engineered a **52-feature ML pipeline** with <5% EER
* Implemented **continuous authentication with drift detection**
* Designed **secure biometric storage with AES-256 + replay protection**
* Delivered a **full-stack production system (FastAPI + Next.js)**

---

## 📜 License

MIT License

---

## 👨‍💻 Author

**Aarpit Jethwa**
B.Tech CSE | AI + Systems Enthusiast

---

> “Passwords are dead. Behavior is the new identity.”
