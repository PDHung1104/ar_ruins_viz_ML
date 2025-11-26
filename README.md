## Group B10 AI/ML Component - Training, Evaluating, and Finetuning Source code.

This directory contains training script, training data, and other related files to run this project. For details on this component, please refer to this document: https://docs.google.com/document/d/1XkMGI8aJztHUgGptgB8ZTFDEeNTt32KdllGRcCYh640/edit?usp=sharing

# Dependencies:
    - Python 3.10.0 (can use pyenv for Python version management on NUS SoC Compute Cluster)
    - Tensorflow 2.13.0
    - Keras 2.13.1
    - Optuna
    - QKeras 0.9.0 (for Quantize Aware Training)
    - pandas, numpy, sklearn
    - onnxruntime, tf2onnx (if you want to test our model running using ONNX runtime engine on Ultra96)
# How to run:
    - For training:
        - Run "python main.py --mode train --hyper_param_path hyper_param.json" on your device", or
        - Run sbatch train_job.sh if you want to use NUS SoC Compute Cluster
    - For evaluating:
        - Run "python main.py --mode eval"
    - For hyperparameter finetuning:
        - Run "python main.py --mode tune --trials 50 --hyper_param_path hyper_param.json" (replace 50 with any number that you want to try)
    - If running training or finetuning job on Compute Cluster, logs will be stored in the ./logs directory
