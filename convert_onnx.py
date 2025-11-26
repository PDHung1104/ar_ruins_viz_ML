import tensorflow as tf
import tf2onnx
import onnx
from tensorflow import keras
from keras.models import load_model
from qkeras import QDense, QLSTM, QGRU

MODEL_TO_CONVERT = 'model/quantized_gesture_model_qlstm.h5'

ONNX_NAME = 'onnx/quantized_gesture_model_qlstm2.onnx'

input_signature = [tf.TensorSpec([38, 24], tf.float32, name='x')]
co = {
        "QDense": QDense,
        "QLSTM": QLSTM
        }

model = load_model(MODEL_TO_CONVERT, custom_objects=co)
print(model.summary())
onnx_model, _ = tf2onnx.convert.from_keras(model)
onnx.save(onnx_model, ONNX_NAME)
