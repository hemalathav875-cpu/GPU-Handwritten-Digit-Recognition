# GPU-Accelerated Handwritten Digit Recognition Using CUDA and PyTorch

## 1. Project Description
This project uses a neural network built with PyTorch to recognize handwritten digits from the MNIST dataset. GPU acceleration using CUDA is used for model training. CPU and GPU training performance is also compared.

## 2. Technologies Used
- Python
- PyTorch
- CUDA
- Google Colab
- MNIST Dataset
- Matplotlib
- Pandas

## 3. Dataset Details
- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Classes: 10 (digits 0–9)

## 4. Model Architecture
The neural network contains three fully connected layers:
- Input layer: 784 features
- Hidden layer 1: 256 neurons
- Hidden layer 2: 128 neurons
- Output layer: 10 classes

ReLU activation and the Adam optimizer are used during training.

## 5. Training Details
- Training device: NVIDIA Tesla T4 GPU
- Training epochs: 5
- Batch size: 64
- Learning rate: 0.001
- Loss function: Cross Entropy Loss

## 6. Results
- Test images: 10,000
- Correct predictions: 9,791
- Incorrect predictions: 209
- Model accuracy: 97.91%

## 7. CPU vs GPU Performance
| Device | Training Time |
|---|---:|
| CPU | 17.38 seconds |
| GPU | 14.48 seconds |

Measured GPU speedup: 1.20×

The performance comparison was measured separately over two training epochs.

## 8. Project Files
- `GPU_Handwritten_Digit_Recognition.ipynb` – Main project notebook
- `digit_recognition_model.pth` – Trained model
- `project_results.csv` – Project results
- `cpu_gpu_comparison.png` – CPU vs GPU graph
- `training_loss.png` – Training loss graph
- `sample_digit_predictions.png` – Sample digit predictions
- `execution_evidence.zip` – Execution evidence

## 9. Conclusion
The project successfully recognizes handwritten digits using a PyTorch neural network and achieved 97.91% test accuracy. The measured GPU training run was faster than the CPU run.

## 10. Execution Environment
The project was developed and executed using Google Colab with CUDA-enabled GPU support.
