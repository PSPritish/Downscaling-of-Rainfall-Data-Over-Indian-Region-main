# Downscaling of Rainfall Data Over Indian Region

A deep learning project implementing Super-Resolution Convolutional Neural Networks (SRCNN) for spatial downscaling of rainfall data over the Indian region. This project enhances the spatial resolution of rainfall data from coarse grid resolutions to finer resolutions using machine learning techniques.

## 🌟 Project Overview

This project addresses the critical need for high-resolution rainfall data in meteorological and hydrological applications. By using SRCNN (Super-Resolution Convolutional Neural Network), we can enhance the spatial resolution of rainfall datasets from:
- 1.0° → 0.5° (Level 1 downscaling)
- 0.5° → 0.25° (Level 2 downscaling)

The implementation follows a hierarchical approach with two-level cascaded training for progressive enhancement of spatial resolution.

## 🎯 Key Features

- **Multi-level Downscaling**: Progressive enhancement from 1.0° to 0.25° resolution
- **SRCNN Architecture**: Three-layer CNN with patch extraction, non-linear mapping, and reconstruction
- **Indian Meteorological Department (IMD) Data**: Uses authentic rainfall data covering 2000-2023
- **Comprehensive Pipeline**: Complete workflow from data preprocessing to model training
- **Visualization Tools**: Built-in plotting functions for result analysis

## 📁 Project Structure

```
├── main.ipynb                     # Main Jupyter notebook with complete pipeline
├── DataPreprocess.py              # Data combination and preprocessing utilities
├── rainfall_downscaling.py       # Core SRCNN implementation
├── requirements.txt               # Python dependencies
├── yearlyData/                    # IMD rainfall data (2000-2023)
│   ├── IMD_Rainfall_Combined.nc   # Combined dataset
│   └── RF25_ind*_rfp25.nc        # Individual yearly files
├── data/                          # Processed training data
├── papers/                        # Research papers and documentation
└── generated files:
    ├── generated_0.5_degree.nc    # Generated 0.5° resolution data
    ├── generated_1.0_degree.nc    # Generated 1.0° resolution data
    ├── train_*.nc                 # Training datasets
    ├── test_*.nc                  # Testing datasets
    └── *_stacked_final.h5         # Trained model weights
```

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- Jupyter Notebook
- CUDA-compatible GPU (recommended for training)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/Downscaling-of-Rainfall-Data-Over-Indian-Region.git
   cd Downscaling-of-Rainfall-Data-Over-Indian-Region
   ```

2. **Create virtual environment**
   ```bash
   python -m venv rainfall_env
   source rainfall_env/bin/activate  # On Windows: rainfall_env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Additional dependencies for NetCDF support**
   ```bash
   pip install netcdf4 h5netcdf
   ```

## 🚀 Usage

### Quick Start

1. **Data Preparation**
   ```python
   # Run DataPreprocess.py to combine yearly data
   python DataPreprocess.py
   ```

2. **Run the Main Pipeline**
   Open `main.ipynb` in Jupyter Notebook and execute cells sequentially:
   - Data loading and visualization
   - Multi-resolution dataset generation
   - Train-test split
   - Model training and evaluation

### Pipeline Steps

#### 1. Data Loading
```python
import xarray as xr
xf = xr.open_dataset("yearlyData/IMD_Rainfall_Combined.nc")
rf = xf["RAINFALL"].values
```

#### 2. Resolution Generation
The project automatically generates multiple resolution datasets:
- **0.25°**: Original high-resolution data
- **0.5°**: Intermediate resolution (interpolated)
- **1.0°**: Low resolution (interpolated)

#### 3. Model Architecture
```python
class SRCNN:
    - Layer 1: Conv2D(64, 9x9) + PReLU + BatchNorm  # Patch Extraction
    - Layer 2: Conv2D(32, 1x1) + PReLU + BatchNorm  # Non-linear Mapping  
    - Layer 3: Conv2D(1, 5x5) + PReLU              # Reconstruction
```

#### 4. Training Configuration
```python
# Hyperparameters
EPOCHS = 10  # Increase for production training
BATCH_SIZE = 20
LEARNING_RATE = 1e-4

# Level 1: 1.0° → 0.5°
image_size = 22, stride = 8

# Level 2: 0.5° → 0.25° 
image_size = 35, stride = 15
```

## 📊 Data Description

### Dataset Information
- **Source**: Indian Meteorological Department (IMD)
- **Temporal Coverage**: 2000-2023 (24 years)
- **Spatial Coverage**: Indian subcontinent
- **Original Resolution**: 0.25° × 0.25°
- **Variables**: Daily rainfall (mm)
- **Format**: NetCDF (.nc files)

### Data Split
- **Training**: 2000-2014 (15 years)
- **Testing**: 2015-2023 (9 years)

## 🧠 Model Architecture

The SRCNN model consists of three convolutional layers designed for super-resolution:

1. **Patch Extraction Layer**
   - 64 filters, 9×9 kernel
   - Extracts overlapping patches from low-resolution input

2. **Non-linear Mapping Layer**
   - 32 filters, 1×1 kernel
   - Maps low-resolution features to high-resolution features

3. **Reconstruction Layer**
   - 1 filter, 5×5 kernel
   - Reconstructs high-resolution rainfall patterns

### Key Components
- **Activation**: PReLU (Parametric ReLU)
- **Normalization**: Batch Normalization
- **Optimizer**: Adam with learning rate 1e-4
- **Loss Function**: Mean Squared Error (MSE)

## 📈 Results and Evaluation

The model performance can be evaluated using:
- **Mean Squared Error (MSE)**: Primary loss metric
- **Peak Signal-to-Noise Ratio (PSNR)**: Image quality metric
- **Structural Similarity Index (SSIM)**: Perceptual quality metric
- **Visual Comparison**: Side-by-side rainfall pattern analysis

## 🔧 Configuration

### Hardware Requirements
- **Minimum**: 8GB RAM, CPU-only training
- **Recommended**: 16GB+ RAM, NVIDIA GPU with 6GB+ VRAM
- **Storage**: 10GB+ for datasets and models

### Training Parameters
```python
# Adjustable hyperparameters
EPOCHS = 50           # Increase for better results
BATCH_SIZE = 20       # Adjust based on GPU memory
LEARNING_RATE = 1e-4  # Fine-tune for convergence
```

## 📚 Research Background

This project is based on research in:
- **Super-Resolution CNN**: Image enhancement using deep learning
- **Meteorological Downscaling**: Statistical and dynamical downscaling methods
- **Spatial Interpolation**: Geographic data enhancement techniques

### References
- Dong, C., et al. "Image Super-Resolution Using Deep Convolutional Networks"
- IMD Gridded Rainfall Data Documentation
- Climate Data Downscaling: Methods and Applications

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🙏 Acknowledgments

- **Indian Meteorological Department (IMD)** for providing rainfall data
- **TensorFlow/Keras** community for deep learning frameworks
- **xarray** developers for climate data handling tools
- Research community working on climate data downscaling

## 🐛 Known Issues

1. **Memory Requirements**: Large datasets may require significant RAM
2. **Training Time**: Full training can take several hours on CPU
3. **NetCDF Dependencies**: Ensure proper installation of netcdf4 library

## 🔮 Future Enhancements

- [ ] Implementation of advanced architectures (ESRGAN, EDSR)
- [ ] Multi-variable downscaling (temperature, humidity)
- [ ] Real-time prediction capabilities
- [ ] Web-based visualization interface
- [ ] Cross-validation and uncertainty quantification

---

**Note**: This project is for research and educational purposes. For operational meteorological applications, please validate results with domain experts.