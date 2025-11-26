import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import hls4ml
from simple_model import build_quantized_model
from tensorflow.keras.models import load_model
import json
from qkeras import *
from main import CustomTransform
WINDOW_SIZE = 200
ROLLING_WINDOW_SIZE = 10
STRIDE = 5
H = 32 # hidden features
I = 12 # input features
C = 9 # output features

transform = CustomTransform()

with open('hyper_param.json', 'r') as f:
    hyper_param = json.load(f)
    batch_size = hyper_param['batch_size']
    num_epochs = hyper_param['epochs']
    lr = hyper_param['lr']
    l2_kernel = hyper_param['l2_kernel']
    l2_bias = hyper_param['l2_bias']
    l2_recurrent = hyper_param['l2_recurrent']
    dropout = hyper_param['dropout']

#model building
model = build_quantized_model(
        input_size=I * len(transform.agg), 
        hidden_size=H, 
        output_size=C, 
        num_layers=1, 
        window_size=(WINDOW_SIZE - ROLLING_WINDOW_SIZE) // STRIDE,
        l2_kernel = l2_kernel,
        l2_bias = l2_bias,
        l2_recurrent = l2_recurrent,
        dropout = dropout)

# model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print(model.summary())
model.load_weights('model/quantized_gesture_model.h5')
config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend='Vitis')
print(config)
model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir='hls/quantized_gesture_model', part='xczu3eg-sbva484-2-i', backend='Vitis')
# hls4ml.utils.plot_model(model, show_shapes=True, show_precision=True, to_file=None)
model.compile()

