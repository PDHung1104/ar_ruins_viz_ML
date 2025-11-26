import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
# os.environ['PATH'] = os.environ['XILINX_VITIS'] + '/bin:' + os.environ['PATH']
import tensorflow as tf
#import hls4ml
from simple_model import build_quantized_model
from tensorflow.keras.models import load_model
import json
#import plotting

WINDOW_SIZE = 200
ROLLING_WINDOW_SIZE = 10
STRIDE = 5
H = 32 # hidden features
I = 12 # input features
C = 9 # output features

import pandas as pd
from sklearn.preprocessing import RobustScaler

class CustomTransform:
  def __init__(self):
    self.scaler = RobustScaler()
    self.agg = ['mean', 'std']

  def __call__(self, gesture):
    gesture = pd.read_json(gesture, lines=True).drop_duplicates(subset=("id")).reset_index()
    split = pd.DataFrame(gesture['features'].to_list(), columns = ['acc_x_l', 'acc_y_l', 'acc_z_l', 'gyro_x_l', 'gyro_y_l', 'gyro_z_l',
                                                                'acc_x_r', 'acc_y_r', 'acc_z_r', 'gyro_x_r', 'gyro_y_r', 'gyro_z_r',])
    gesture = pd.concat([gesture, split], axis = 1).dropna()
    gesture = gesture.drop(['features', 'index', 'id', 'timestamp'], axis = 1)
    gesture = gesture.reindex(range(WINDOW_SIZE), fill_value = 0)
    gesture = gesture.rolling(window=ROLLING_WINDOW_SIZE, step=STRIDE).agg(self.agg)
    gesture = gesture.dropna()
    gesture = self.scaler.fit_transform(gesture)
    return gesture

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
model.load_weights('model/quantized_gesture_model.h5')

print(model.summary())
#config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend='Vitis')
#print(config)
# model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir='hls', part='xczu3eg-sbva484-2-i')

