## Prerequisites

- Python 3.8 or higher
- Conda (recommended for environment management)

## Setup and Installation

### 1. Create and activate a conda environment

```bash
conda create -n rrrr-env python=3.8
conda activate rrrr-env
```

### 2. Install dependencies

```bash
# Install scikit-surprise from conda-forge
conda install -c conda-forge scikit-surprise

# Install required Python packages
pip install --upgrade setuptools wheel pyquery
pip install -r requirements.txt
```

## Project Structure
- `flaskr/` - Main Flask application
  - `__init__.py` - Flask application initialization
  - `main.py` - Main recommendation algorithms
  - `core_algos.py` - Core algorithms implementation
  - `hybrid.py` - Hybrid recommendation implementation
  - `templates/` - HTML templates
  - `static/` - Static files (CSS, JS, images)
  - `tools/` - Utility tools

- `requirements.txt` - Required Python packages
