<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=120&color=0:071426,50:2563EB,100:7C3AED&section=header&animation=twinkling" width="100%" alt="" />

<img src="assets/title.svg" alt="DORA: Data Overview Research & Assistant" width="100%" />

<a href="https://github.com/NezzyGremory/Dataset-Research">
  <img src="https://readme-typing-svg.demolab.com?font=Inter&weight=600&size=22&duration=2800&pause=900&color=38BDF8&center=true&vCenter=true&multiline=false&width=780&height=48&lines=%F0%9F%93%82+Explore+and+clean+tabular+data;%F0%9F%A7%A0+Build+and+evaluate+ML+workflows;%F0%9F%91%81%EF%B8%8F+Analyze+image+and+video+datasets;%F0%9F%93%9A+Connect+data+to+academic+literature;%F0%9F%92%AC+Ask+DORA+%E2%80%94+a+local+RAG+assistant" alt="Explore data · Build ML workflows · Analyze images · Discover literature · Ask DORA" />
</a>

<br />

<a href="https://github.com/NezzyGremory/Dataset-Research"><img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white&style=for-the-badge" /></a>
<a href="https://doc.qt.io/qtforpython-6/"><img alt="PySide6" src="https://img.shields.io/badge/PySide6-Desktop-41CD52?logo=qt&logoColor=white&style=for-the-badge" /></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/NezzyGremory/Dataset-Research?color=0F766E&style=for-the-badge" /></a>
<br />
<a href="https://github.com/NezzyGremory/Dataset-Research/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/NezzyGremory/Dataset-Research?color=2563EB&style=flat-square" /></a>
<a href="https://github.com/NezzyGremory/Dataset-Research/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/NezzyGremory/Dataset-Research?color=7C3AED&style=flat-square" /></a>
<a href="https://github.com/NezzyGremory/Dataset-Research"><img alt="Repo size" src="https://img.shields.io/github/repo-size/NezzyGremory/Dataset-Research?color=0EA5E9&style=flat-square" /></a>
<img alt="Web app: beta" src="https://img.shields.io/badge/web%20app-beta-7C3AED?style=flat-square" />

<br /><br />

**[Features](#-features)** ·
**[Quick Start](#-quick-start)** ·
**[Workflow](#-workflow)** ·
**[Project Structure](#-project-structure)** ·
**[Author](#-author)**

</div>

---

## 🌌 About

**Data Overview Research & Assistant (DORA)** is a Python desktop application that brings tabular-data exploration, machine-learning workflows, image and video dataset analysis, and academic-literature discovery into one local workspace. The repository is named `Dataset-Research`.

Analysis runs on your machine. Online providers, such as dataset catalogs and paper search, are used only when you search them. The repository also includes a smaller browser-based **web beta**.

<p align="center">
  <img src="assets/pipeline.svg" alt="DORA workflow: Dataset → Profile and Clean → ML Workflows → Literature → Report" width="100%" />
</p>

> [!NOTE]
> DORA supports research. It does not produce authoritative scientific conclusions. Check the original dataset, papers, provider metadata, and model evaluation before you rely on any output.

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 📂 Dataset exploration
- Load **CSV, TSV, Excel, JSON, and Parquet** files up to 100 MB
- Search and download datasets from **Kaggle** and **Hugging Face**
- Profile column types, statistics, missing values, duplicates, outliers, and correlations
- Clean data and keep **dataset versions** in the local workspace
- Check ML readiness: target candidates, class balance, and leakage signals

</td>
<td width="50%" valign="top">

### 🧠 Machine learning
- Detect candidate **task types** and **target columns**
- Get method recommendations and model-evaluation metrics
- Build, validate, and run visual pipelines in the **Node Editor**
- Write and run Python cells in the notebook-style **Editor Analysis** page
- Open and save `.ipynb` notebooks

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 👁️ Vision Intelligence
- Scan image folders or ZIP files (JPG, PNG, BMP, WEBP, TIFF)
- Analyze videos (MP4, AVI, MOV, MKV) from sampled frames
- Recognize images with **MobileNetV2** running on the CPU
- Read labels from class folders or a metadata CSV
- Compare classifiers using cross-validated **macro-F1**

</td>
<td width="50%" valign="top">

### 📚 Academic research
- Search **OpenAlex, Crossref, Semantic Scholar, Europe PMC, and OpenAIRE**
- Remove duplicate papers and rank the results
- Review trends, the research landscape, and **research-gap candidates**
- Check journal indexing and accreditation where the provider supports it
- Generate a research report

</td>
</tr>
<tr>
<td colspan="2" valign="top">

### 💬 Tanya DORA: a local AI assistant
A chat assistant that runs on local **Ollama** models and answers from your own **Knowledge Base**. It searches the knowledge base with SQLite FTS5 and optional embeddings, and every answer lists the sources it used. When no source is found, DORA says so instead of guessing. Tanya DORA can also call read-only DORA tools, search papers online if you allow it, and prepare datasets for LoRA/QLoRA fine-tuning.

<p align="center">
  <img src="screenshots/tanya_dora_page.png" alt="Tanya DORA chat page in the desktop app" width="85%" />
</p>

</td>
</tr>
</table>

<details>
  <summary><b>🧪 Evaluation tools</b></summary>
  <br />

  The separate `evaluation/` package has runners for task and domain detection, method recommendations, data quality, robustness, performance, ranking and gap labels, and deduplication. It saves JSON reports under `data/evaluation/results/`. Some ranking evaluations need human-labeled inputs; see [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md).
</details>

---

## 🚀 Quick Start

> Requires Windows 10/11 and Python. These commands use PowerShell.

```powershell
git clone https://github.com/NezzyGremory/Dataset-Research.git
Set-Location Dataset-Research

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

If PowerShell blocks activation, call the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

<details>
  <summary><b>🌐 Run the web beta</b></summary>
  <br />

  Start the API:

  ```powershell
  python -m pip install -r requirements-web.txt
  python -m uvicorn backend.web_api:app --host 127.0.0.1 --port 8000
  ```

  In a second terminal, start the client:

  ```powershell
  npm ci --prefix web
  npm run dev
  ```

  The web beta accepts CSV files up to **10 MB** and has no sign-in. Uploaded files are deleted from temporary storage after each request. The Node Editor, notebooks, version history, Vision Intelligence, and Tanya DORA are desktop-only. See [`docs/web_deployment.md`](docs/web_deployment.md) for deployment.
</details>

<details>
  <summary><b>📦 Build the Windows installer</b></summary>
  <br />

  Requires Inno Setup 6.

  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
  .\build_windows_installer.bat
  ```

  Output is written to `hasil_compile/`. See [`docs/WINDOWS_INSTALLER.md`](docs/WINDOWS_INSTALLER.md).
</details>

<details>
  <summary><b>✅ Run tests and evaluation</b></summary>
  <br />

  ```powershell
  python -m pytest tests/ -v
  python -m evaluation.run --only all --offline --dev --quick
  ```

  The evaluation runner needs its manifest and local datasets, which are not in the repository. A module that is skipped or fails is not a score of zero.
</details>

---

## 🔄 Workflow

```mermaid
flowchart LR
    A([📂 Upload or search a dataset]) --> B[Load & normalize]
    B --> C[🔍 Profile & quality review]
    C --> D[🧹 Clean / version]
    D --> E[🧠 Detect task & methods]
    E --> F[⚙️ Evaluate model / run node workflow]
    D --> G[🔎 Build research query]
    G --> H[📚 Search academic providers]
    H --> I[Deduplicate & rank]
    I --> J[📈 Trends, landscape & gaps]
    F --> K([📝 Generate report])
    J --> K

    classDef io fill:#2563EB,stroke:#1E3A8A,color:#fff
    classDef step fill:#0F1D3D,stroke:#6366F1,color:#E2E8F0
    class A,K io
    class B,C,D,E,F,G,H,I,J step
```

Results depend on your inputs. Provider coverage, dataset suitability, model quality, and research-gap candidates all need your review.

---

## 🧰 Tech Stack

<p align="center">
  <a href="https://skillicons.dev"><img src="https://skillicons.dev/icons?i=python,qt,sklearn,fastapi,react,ts,vite,sqlite,mysql&perline=9" alt="Python, Qt, scikit-learn, FastAPI, React, TypeScript, Vite, SQLite, MySQL" /></a>
</p>

| Layer | Tools |
| --- | --- |
| Desktop UI | PySide6 (Qt 6), custom QSS |
| Data & stats | pandas, NumPy, SciPy, PyArrow, matplotlib |
| Machine learning | scikit-learn, OpenCV DNN (MobileNetV2) |
| AI assistant | Ollama, SQLite FTS5, optional LoRA/QLoRA stack |
| Research | httpx clients for OpenAlex, Crossref, Semantic Scholar, Europe PMC, OpenAIRE |
| Reports | Jinja2 HTML templates |
| Web beta | FastAPI, Uvicorn, React, TypeScript, Vite |
| Storage | SQLite (desktop), MySQL (optional telemetry API) |
| Packaging | PyInstaller, Inno Setup |

---

## 🗂️ Project Structure

```text
.
├── app/
│   ├── ai/              Tanya DORA: LLM manager, knowledge base, RAG, tool calling, fine-tuning
│   ├── analyzer/        Dataset loading, profiling, cleaning, quality analysis
│   ├── core/            Configuration, constants, exceptions, logging
│   ├── dataset_search/  Kaggle and Hugging Face clients
│   ├── ml/              Task detection, recommendations, evaluation, graph engine
│   ├── nlp/             Keyword, domain, and text-similarity helpers
│   ├── reports/         Report builder and HTML template
│   ├── research/        Paper providers, ranking, trends, landscape, gaps
│   ├── storage/         SQLite repositories and dataset versioning
│   ├── vision/          Image/video analysis, MobileNetV2 classifier
│   └── ui/              PySide6 pages, Node Editor, notebook editor, QSS, assets
├── backend/             FastAPI services (web beta API and telemetry)
├── web/                 React + TypeScript + Vite client
├── evaluation/          Evaluation runners, metrics, protocol
├── docs/                Guides, architecture notes, audits
├── tests/               Automated tests
├── installer/           Inno Setup definition
└── run.py               Application launcher
```

DORA creates a local `data/` folder for databases, downloads, dataset versions, and evaluation output. That folder is not part of the repository.

---

## 📖 Documentation

| Guide | What it covers |
| --- | --- |
| [User guide](docs/dora_user_guide.md) | Tasks, targets, validation, file formats |
| [Architecture](docs/dora_architecture.md) | How the modules fit together |
| [Vision Intelligence](docs/vision_intelligence_user_guide.md) | Image and video analysis |
| [Tanya DORA](docs/tanya_dora/architecture.md) | Local assistant, RAG, fine-tuning |
| [Evaluation protocol](docs/EVALUATION_PROTOCOL.md) | How to run and read evaluations |
| [Web deployment](docs/web_deployment.md) | API endpoints and hosting |
| [Implementation status](docs/dora_implementation_status.md) | What is built and its limits |

---

## 🗺️ Roadmap

- [x] Load, profile, clean, and version tabular data
- [x] Search datasets on Kaggle and Hugging Face
- [x] Detect ML tasks, recommend methods, and run visual node workflows
- [x] Discover and rank papers, and suggest research-gap candidates
- [x] Analyze image and video datasets with Vision Intelligence
- [x] Chat with the local Tanya DORA assistant over a knowledge base
- [x] Web beta for analysis, cleaning, and literature search
- [ ] Publish reproducible benchmark results
- [ ] Confirm the officially supported Python version range

---

## 🤝 Contributing

1. Open an issue that describes the problem or idea.
2. Create a focused branch.
3. Add or update tests and run `python -m pytest tests/ -v`.
4. Open a pull request with a short summary and how you checked it.

> [!WARNING]
> Do not commit private datasets, evaluation output, credentials, or `.env` files.

<a href="https://github.com/NezzyGremory/Dataset-Research/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=NezzyGremory/Dataset-Research" alt="Contributors" />
</a>

---

## 👤 Author

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Inter&weight=700&size=28&duration=3000&pause=1500&color=A78BFA&center=true&vCenter=true&width=500&height=50&lines=Abdul+Muhis" alt="Abdul Muhis" />

**Abdul Muhis** · Creator & maintainer of DORA

<a href="https://github.com/NezzyGremory"><img alt="GitHub: NezzyGremory" src="https://img.shields.io/badge/GitHub-NezzyGremory-181717?logo=github&logoColor=white&style=for-the-badge" /></a>
<a href="https://github.com/NezzyGremory/Dataset-Research"><img alt="Repository" src="https://img.shields.io/badge/Repo-Dataset--Research-2563EB?logo=github&logoColor=white&style=for-the-badge" /></a>

</div>

---

## 📄 License

Released under the [MIT License](LICENSE). © Abdul Muhis.
Third-party packages, dataset providers, and academic-data services have their own terms.

---

<div align="center">

### ⭐ Support

If DORA helps your work, give the repository a star.

<a href="https://github.com/NezzyGremory/Dataset-Research/stargazers"><img alt="Star Dataset-Research" src="https://img.shields.io/github/stars/NezzyGremory/Dataset-Research?style=for-the-badge&logo=github&color=2563EB" /></a>

<sub>Cite the original data and papers, and share improvements others can reproduce.</sub>

<img src="https://capsule-render.vercel.app/api?type=waving&height=110&color=0:7C3AED,50:2563EB,100:071426&section=footer&animation=twinkling" width="100%" alt="" />

</div>
