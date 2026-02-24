# Smoker Detection Model

A deep learning-based image classification model that can detect whether a person is smoking or not from images. This project uses PyTorch and EfficientNet-B0 to classify images into two categories: "Smoker" and "Non-Smoker".

## 🚀 Features

- **Automatic Dataset Splitting**: Automatically splits your dataset into train/validation/test sets (80%/10%/10%)
- **Transfer Learning**: Uses pre-trained EfficientNet-B0 for better performance
- **Data Augmentation**: Implements random horizontal flips and rotations for training
- **Cross-Platform Support**: Works on CPU, CUDA, and Apple Silicon (MPS)
- **Easy Prediction**: Simple function to predict smoking status from single images
- **Comprehensive Evaluation**: Includes accuracy metrics and classification reports

## 📁 Project Structure

```
Detection Model/
├── DATA SET/                    # Original dataset
│   ├── Smokers/               # Smoking images
│   └── Non-Smoker/            # Non-smoking images
├── data_split/                 # Automatically generated splits
│   ├── train/                 # Training data (80%)
│   ├── val/                   # Validation data (10%)
│   └── test/                  # Test data (10%)
├── smoker_classifier.py        # Main training script
├── smoker_classifier.pth       # Trained PyTorch model
├── smoker_classifier.h5        # Alternative model format
└── README.md                   # This file
```

## 🛠️ Requirements

- Python 3.7+
- PyTorch
- torchvision
- scikit-learn
- matplotlib
- numpy

## 📦 Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd Detection-Model
```

2. Install required packages:
```bash
pip install torch torchvision scikit-learn matplotlib numpy
```

## 🎯 Usage

### Training the Model

Simply run the main script:
```bash
python smoker_classifier.py
```

The script will:
1. Automatically split your dataset
2. Train the model using EfficientNet-B0
3. Fine-tune the model for better performance
4. Evaluate the model on test data
5. Save the trained model

### Making Predictions

Use the `predict_image()` function to classify single images:

```python
from smoker_classifier import predict_image

# Predict smoking status of an image
result = predict_image("path/to/your/image.jpg")
print(result)  # Outputs: "Smoker" or "Non-Smoker"
```

## 🔧 Model Architecture

- **Base Model**: EfficientNet-B0 (pre-trained on ImageNet)
- **Classifier**: Custom binary classifier (1 output neuron)
- **Loss Function**: Binary Cross-Entropy with Logits
- **Optimizer**: Adam with learning rate scheduling
- **Input Size**: 224x224 pixels
- **Batch Size**: 32

## 📊 Dataset

The model is trained on a custom dataset with two classes:
- **Smokers**: Images of people smoking
- **Non-Smoker**: Images of people not smoking

The dataset is automatically split into:
- **Training**: 80% of images
- **Validation**: 10% of images  
- **Testing**: 10% of images

## 🚀 Performance

The model achieves:
- Binary classification between smokers and non-smokers
- Automatic data augmentation for better generalization
- Transfer learning for improved accuracy
- Cross-platform compatibility (CPU/CUDA/Apple Silicon)

## 💾 Model Files

- `smoker_classifier.pth`: PyTorch model weights
- `smoker_classifier.h5`: Alternative model format

## 🔍 Customization

You can modify the following parameters in `smoker_classifier.py`:

- **Image Size**: Change `img_size` variable
- **Batch Size**: Modify `batch_size` variable
- **Epochs**: Adjust `num_epochs` in training functions
- **Learning Rate**: Change learning rate in optimizer
- **Split Ratios**: Modify `split_ratio` tuple

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- EfficientNet authors for the pre-trained model
- The open-source community for various tools and libraries

## 📞 Contact

If you have any questions or suggestions, please open an issue on GitHub 

---

**Note**: This model is for educational and research purposes. Always ensure you have proper permissions when using images for training or prediction.
