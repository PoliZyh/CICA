# CICA: Causal-Inspired Context-Aware Web API Recommendation


## 🌟 Introduction

[cite_start]**CICA** is a novel **Causal-Inspired Context-Aware** Co-occurrence Graph Representation Learning framework for Web API Recommendation. 


## 🚀 Getting Started

### 1. Installation & Environment
- [cite_start]**Hardware**: Tested on dual NVIDIA RTX 4090 GPUs.
- [cite_start]**Framework**: Developed using **PyTorch**.

### 2. Model Preparation (LLM)
[cite_start]This framework requires **LLaMA-3.1-8B-Instruction** to extract initial semantic embeddings for mashup services and Web APIs.
* Please download the model from the [Hugging Face](https://huggingface.co/) official website.
* Refer to the `README.md` in the `models/` directory for specific download instructions and configuration.

### 3. Dataset Acquisition
[cite_start]The model is validated on a real-world dataset crawled from **ProgrammableWeb**.
* [cite_start]**Stats**: Includes 7,739 mashup services and 1,342 Web APIs across 443 categories.
* Please download the dataset from the **SCDM Laboratory**.
* Detailed data structure and acquisition methods are provided in `data/README.md`.

### 4. Execution
[cite_start]This project uses **uv** to manage the Python environment. To install dependencies and start the two-stage training process (decoupling pre-training followed by full training), run:

```bash
cd src
chmod +x install_and_run_qa_v8.sh
./install_and_run_qa_v8.sh
```

The script will first synchronize the environment with `uv sync`, then launch training with `uv run python main_qa_v8.py`.

If you need to pass arguments to `main_qa_v8.py`, append them after the script command:

```bash
./install_and_run_qa_v8.sh --your_arg value
```

## 🤝 Support & Contribution

If you encounter any bugs, have questions regarding the implementation, or wish to suggest improvements:

* **Open an Issue**: Please describe your problem in detail and provide relevant logs or screenshots. 
* **Pull Requests**: Contributions that improve the framework's performance or documentation are always welcome.

> [!TIP]
> Before opening a new issue, please check the existing ones to see if your question has already been addressed.

---
*Maintained by the SCDM Team. For further inquiries, please refer to the contact details in the SCDM Lab portal.*