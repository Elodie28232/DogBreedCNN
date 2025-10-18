# 🐶 Dog Breed Classification with CNN & Transfer Learning

This project explores and compares different deep learning approaches for **dog breed classification** using the [Stanford Dogs Dataset](http://vision.stanford.edu/aditya86/ImageNetDogs/).  
We implemented multiple Convolutional Neural Networks (CNNs) and a **ResNet50 transfer learning** model, followed by a simple Flask web application for real-time predictions.

## 📊 Project Overview

### 1. CustomCNN (Baseline)
- **Architecture:** 3 convolutional layers + 2 fully connected layers  
- **Accuracy:**  
  - Train: 91.51%  
  - Validation: 5.47%  
  - Test: 5.51%
- **Key issues:** Overfitting, too many parameters in the linear layers, no normalization.

### 2. ImprovedCNN
- **Architecture:** Extra conv layer, batch normalization after each conv layer, adaptive average pooling.
- **Accuracy:**  
  - Validation: 20.05%  
  - Test: 20.34%
- **Key improvements:** Parameter count reduced from 51.5M to 0.66M, much better generalization.

### 3. Transfer Learning (ResNet50)
- **Approach:** Pretrained ResNet50 on ImageNet, frozen base, replaced last FC layer.
- **Accuracy:**  
  - Validation: 83.45%  
  - Test: 82.77%
- **Inference time:** 0.063s per image
- **Key benefits:** High accuracy with fewer trainable parameters (≈1.1M).

## 🖥️ Flask Web Application

A lightweight Flask app allows:
- Uploading an image of a dog
- Getting **top-5 predicted breeds** with confidence scores
- Real-time inference using the trained ResNet50 model

### Example Results:
| Image               | Top-1 Prediction       | Confidence |
|----------------------|-------------------------|-------------|
| Beagle.jpg           | Beagle                  | 98.5%       |
| GoldenRetriever.jpg  | Golden Retriever        | 95.2%       |
| Bulldog.jpg          | Boston Terrier (misclass.) | 87.1%   |

## 🚀 Future Improvements
- Fine-tuning all ResNet50 layers instead of only the top
- More aggressive data augmentation
- Higher input resolution for improved detail detection

## ⚠️ Note on Dataset
The Stanford Dogs Dataset is **not included in this repository** to respect license terms.  
To use the project:
1. Download the dataset separately  
2. Ensure it’s listed in `.gitignore` to avoid accidental uploads

## 🧰 Tech Stack
- Python / PyTorch
- Flask
- NumPy, Matplotlib
- ResNet50 (pretrained on ImageNet)

## 📜 License
This project is for educational purposes
Please respect dataset licensing and do not redistribute the dataset with the code.

---

*This project demonstrates the power of transfer learning over self-built CNNs for complex classification tasks.*
