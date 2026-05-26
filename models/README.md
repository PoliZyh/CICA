# 🤖 Model Setup & Configuration Guide

This project utilizes open-source Large Language Models (LLMs). Due to their size, model weights are not included in this repository. Follow the steps below to download and configure the local environment.

---

## 📥 1. Download Model Weights

We recommend using **Llama-3.1-8B-Instruct** as the default model. You can download the weights from Hugging Face:

| Model Name | Source Link | recommended Directory |
| :--- | :--- | :--- |
| **Llama-3.1-8B-Instruct** | [🔗 Hugging Face Repo](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | `/models/Llama-3.1-8B-Instruct` |

---

## 🛠️ 2. Installation Steps

### Step A: Create the Directory
In your project root, create a `models` folder and a subfolder specific to the model:
```bash
mkdir -p models/Llama-3.1-8B-Instruct
```

### Step B: Create the Directory
Download the model files and move them into the folder you just created. Your directory tree should look like this:
```text
📂 Your-Project/
├── 📂 models/
│   └── 📂 Llama-3.1-8B-Instruct/  <-- Place all .
│       ├── config.json
│       ├── tokenizer.json
│       └── ...
├── 📂 src/
│   └── config_qa_v7.py
└── README.md
```

## ⚙️ 3. Configuration & Customization
If you wish to use a different model, you must update the configuration file.

Locate the Config
Open your configuration script `config_qa_v7.py` and find the LLM Model section.

Update the Parameters
Modify the following lines to match your new model folder name:
```python
# === LLM Model Configuration ===
# Change this string to your new folder name
self.embedding_model_name = "Llama-3.1-8B-Instruct" 

# The path is automatically resolved relative to the models directory
self.embedding_model_path = f"../models/{self.embedding_model_name}"
```