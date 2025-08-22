# Energy-Efficient LLM Inference: A Multi-Dimensional Evaluation Framework

A comprehensive and reproducible framework for evaluating the energy and performance trade-offs of Large Language Model (LLM) inference across various compression techniques, hardware platforms, and NLP tasks.

## 📋 Research Objectives

This project addresses critical research questions in efficient LLM deployment:

- **Q1**: Do compression gains generalize across different NLP tasks?
- **Q2**: Is the energy-vs-accuracy curve predictable from model statistics?
- **Q3**: How does hardware modulate these trade-offs? (Supports CPU, GPU, and Apple M-series evaluation)

## 🎯 Key Metrics Measured

The framework evaluates multiple dimensions of LLM performance:

- **Performance**: Latency and Throughput
- **Resource Usage**: Model Size and Peak Memory
- **Sustainability**: Energy Consumption and CO₂ Emissions
- **Model Quality**: Task Accuracy and F1 Score

## 🏗️ Framework Architecture

### Supported Models
- **DistilBERT**: `distilbert-base-uncased`
- **MobileBERT**: `google/mobilebert-uncased`
- **TinyBERT**: `huawei-noah/TinyBERT_General_4L_312D`
- **E5-base**: `intfloat/e5-base-v2`

### Precision Levels
- **FP32**: Full precision (32-bit floating point)
- **INT8**: 8-bit integer quantization
- **INT4**: 4-bit quantization (CUDA-only)
- **QLoRA**: Quantized Low-Rank Adaptation

### Benchmark Tasks
The framework evaluates models on multiple GLUE and SuperGLUE tasks:
- **SST-2**: Sentiment Analysis
- **MRPC**: Paraphrase Identification
- **RTE**: Recognizing Textual Entailment
- **QQP**: Quora Question Pairs
- **BoolQ**: Boolean Questions

## 🚀 Installation and Setup

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- CUDA-enabled GPU (for GPU acceleration)
- Apple Silicon (for MPS acceleration)

### Installation
```bash
# Step 1: Uninstall potentially conflicting packages
pip uninstall -y pandas-gbq db-dtypes google-colab

# Step 2: Install core ML and data libraries
pip install --upgrade transformers[torch] datasets torch torchvision torchaudio
pip install --upgrade bitsandbytes accelerate peft -q

# Step 3: Install utility, analysis, and visualization libraries
pip install --upgrade codecarbon psutil scikit-learn matplotlib seaborn statsmodels
pip install -U nbformat plotly
```

## 🧪 Usage

### Running Benchmarks
```python
from inference_framework import benchmark_model, prepare_model
from transformers import AutoTokenizer

# Load model and tokenizer
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model, is_dynamic = prepare_model(model_name, num_labels=2, quant="FP32", device="cuda")

# Run benchmark
results = benchmark_model(model, tokenizer, texts, labels, device="cuda")
```

### Hardware Configuration
```python
# Set device type (auto-detection)
DEVICE_TYPE = "cuda" if torch.cuda.is_available() else "cpu"

# For Apple Silicon:
# DEVICE_TYPE = "mps" if torch.backends.mps.is_available() else DEVICE_TYPE

# For CPU-forced mode:
# DEVICE_TYPE = "cpu"
```

## 📊 Results and Analysis

The framework generates comprehensive results including:

1. **Performance Metrics**: Latency, throughput, and efficiency
2. **Energy Consumption**: Total energy and energy per token
3. **Environmental Impact**: CO₂ emissions across different regions
4. **Accuracy Trade-offs**: Task-specific performance across precision levels

### Example Visualizations
- Accuracy vs Latency scatter plots
- Energy consumption across precision levels
- CO₂ emissions by hardware platform
- 3D parameter-energy-accuracy relationships

## 🌍 Environmental Impact Analysis

The framework includes carbon-aware benchmarking with region-specific emissions tracking:

```python
# Regional emissions comparison
regions = ["us-east-1", "ap-south-1"]  # AWS regions
region_results = region_benchmark("distilbert-base-uncased", regions)
```

## 📈 Key Findings

1. **Compression Efficiency**: INT4 quantization reduces model size by 4× with minimal accuracy loss
2. **Energy-Accuracy Trade-off**: Strong correlation between parameter count and energy consumption
3. **Hardware Impact**: GPU acceleration provides 10-100× speedup but higher energy consumption
4. **Task Generalization**: Compression benefits vary significantly across NLP tasks

## 🗂️ Project Structure

```
├── datasets/                 # Preprocessed benchmark datasets
├── models/                  # Saved model checkpoints
├── figures/                 # Generated visualizations
├── results/                 # Benchmark results (CSV format)
├── inference_framework.py   # Core benchmarking framework
├── analysis.py              # Results analysis and visualization
└── requirements.txt         # Python dependencies
```

## 📚 Citation

If you use this framework in your research, please cite:

```bibtex
@software{llm_inference_benchmark,
  title = {Energy-Efficient LLM Inference: A Multi-Dimensional Evaluation Framework},
  author = {Anandharajan},
  year = {2025},
  url = {https://github.com/Anandharajan/llm-inference-benchmark},
  note = {A comprehensive framework for evaluating LLM inference efficiency}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Hugging Face for the Transformers library
- CodeCarbon for emissions tracking
- NVIDIA for CUDA acceleration
- Google Colab for providing computational resources

---

For questions and support, please open an issue on GitHub or contact the maintainers."# Energy-Efficient-LLM" 
# Energy-Efficient-LLM
