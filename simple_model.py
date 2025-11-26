import tensorflow as tf
print(tf.__version__)
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Activation
from tensorflow.keras import regularizers
from qkeras.quantizers import quantized_bits
from qkeras import QGRU, QLSTM, QDense
# H = 64 # hidden features
# I = 12 # input features
# C = 9 # output features
tf.config.run_functions_eagerly(True)
def build_quantized_model(input_size,
                          hidden_size,
                          output_size,
                          window_size,
                          l2_kernel=0.0002,
                          l2_bias=0.0002,
                          l2_recurrent=0.0002,
                          dropout=0.2):
    # Define input shape: (time_steps, features)
    inputs = Input(shape=(window_size, input_size))

    x = inputs
    x = QLSTM(
            hidden_size,
            name=f"lstm",
            activation='tanh',
            recurrent_activation='sigmoid',
            kernel_regularizer=regularizers.l2(l2_kernel),
            recurrent_regularizer=regularizers.l2(l2_recurrent),
            kernel_quantizer=quantized_bits(16,8,alpha=1.0),
            bias_quantizer=quantized_bits(16, 8,alpha=1.0),
            recurrent_quantizer=quantized_bits(16, 8, alpha=1.0),
            return_sequences=False,)(x)

    x = layers.Dropout(dropout, name="dropout_1")(x)
    # Quantized Dense (fully connected)
    outputs = QDense(
        output_size,
        name="dense",
        activation='softmax',
        kernel_quantizer=quantized_bits(16,6, alpha=1.0),
        bias_quantizer=quantized_bits(16,6, alpha=1.0),
    )(x)

    # Quantized Softmax (approximated for HLS4ML)

    model = Model(inputs=inputs, outputs=outputs, name="QuantizedGestureModel")
    return model
