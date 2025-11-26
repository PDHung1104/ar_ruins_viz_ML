
import os
#os.environ["TF_USE_LEGACY_KERAS"] = "0"
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import math
import glob
import random
import numpy as np
from keras.utils import Sequence
import json
from sklearn.model_selection import train_test_split
#import optuna
import argparse
from simple_model import build_quantized_model
import tensorflow.keras as keras
import datetime
import tensorflow_model_optimization as tfmot
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report
from qkeras import QDense, QLSTM

physical_devices = tf.config.list_physical_devices('GPU')
print(f'Detected GPU devices: {physical_devices}')

RANDOM_SEED = 42
WINDOW_SIZE = 90
ROLLING_WINDOW_SIZE = 10
STRIDE = 5
AUG_COUNT = 8
DATA_PATH = 'data/*/*'

MODEL_TO_LOAD = "model/quantized_gesture_model_qlstm.h5"

H = 32 # hidden features
I = 12 # input features
C = 9 # output features

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

class CustomTransform:
  def __init__(self):
    self.scaler = MinMaxScaler()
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

class KerasDataLoader(Sequence):
  def __init__(self, data_paths, batch_size, transform=None, training=False, testing=False, variance=0.03):
    super(KerasDataLoader, self).__init__()
    self.data_paths = data_paths
    self.transform = transform
    self.label_map = {
        "zoom_in": 0,
        "zoom_out": 1,
        "next": 2,
        "prev": 3,
        "exploding": 4,
        "revert_exploding": 5,
        "clockwise": 6,
        "anti_clockwise": 7,
        "none": 8,
    }
    self.variance=variance
    self.batch_size = batch_size
    self.samples = []
    self.training = training
    self.testing = testing
    for path in self.data_paths:
      # print(path)
      label = self.label_map[path.split("/")[-2]]
      # print(label)
      self.samples.append((path, label))
    if training:
      self.on_epoch_end()

  def add_jitter(self, data, noise_level=0.1):
    noise = np.random.normal(loc=0, scale=noise_level, size=data.shape)
    return data + noise

  def scale_time_series(self, data, scale_factor_range=(0.9, 1.1)):
    scale_factor = np.random.uniform(low=scale_factor_range[0], high=scale_factor_range[1])
    return data * scale_factor

  def __len__(self):
    return len(self.data_paths) // self.batch_size

  def on_epoch_end(self):
    if self.training:
      random.shuffle(self.samples)

  def __getitem__(self, idx):
    # Loading image from path
    gestures = self.samples[idx  * self.batch_size: (idx + 1) * self.batch_size]
    labels = self.samples[idx  * self.batch_size: (idx + 1) * self.batch_size]
    
    # Apply transformation if available
    batch_gestures = []
    labels_ = []
    if self.transform:
      for gesture in gestures:
        gesture = self.transform(gesture[0])
        gesture = tf.convert_to_tensor(gesture, dtype=tf.float32)
        batch_gestures.append(gesture)
    
    for label in labels:
        labels_.append(label[1])
    
    #Perform data augmentation if training
    if self.training:
      jitter_gestures = self.add_jitter(tf.stack(batch_gestures))
      scaled_gestures = self.scale_time_series(tf.stack(batch_gestures))
      jitter_scaled_gestures = self.scale_time_series(tf.stack(jitter_gestures))
      batch_gestures.extend(jitter_gestures)
      batch_gestures.extend(scaled_gestures)
      batch_gestures.extend(jitter_scaled_gestures)
      labels_.extend([gesture[1] for gesture in gestures])
      labels_.extend([gesture[1] for gesture in gestures])
      labels_.extend([gesture[1] for gesture in gestures])
      
    batch_gestures = tf.stack(batch_gestures)
    labels = tf.stack(labels_)
    return batch_gestures, labels

def train(data_path, trial=None, hyper_param_path=None):
  # device = "cuda" if torch.cuda.is_available() else "cpu"
  # print(f"Training with {device}")

  dropout = 0.3
  #Hyper params to be tuned
  if trial:
    batch_size = trial.suggest_int('batch_size', 16, 64, step=16)
    num_epochs = trial.suggest_int('epochs', 50, 150, step=25)
    lr = trial.suggest_float('lr', 5e-5, 1e-3, log=True)
    l2_kernel = trial.suggest_float('l2_kernel', 0.0001, 0.001, log=True)
    l2_bias = trial.suggest_float('l2_bias', 0.0001, 0.001, log=True)
    l2_recurrent = trial.suggest_float('l2_recurrent', 0.0001, 0.001, log=True)
    dropout = trial.suggest_float('dropout', 0.0, 0.15)
  else:
    with open(hyper_param_path, 'r') as f:
      hyper_param = json.load(f)
      batch_size = hyper_param['batch_size']
      num_epochs = hyper_param['epochs']
      lr = hyper_param['lr']
      l2_kernel = hyper_param['l2_kernel']
      l2_bias = hyper_param['l2_bias']
      l2_recurrent = hyper_param['l2_recurrent']
      dropout = hyper_param['dropout']
  transform = CustomTransform()

  data_paths = glob.glob(data_path)
  train_data, test_data = train_test_split(data_paths, test_size=0.2, random_state=RANDOM_SEED)
  train_data, val_data = train_test_split(train_data, test_size=0.2, random_state=RANDOM_SEED)

  # Data loaders
  train_loader = KerasDataLoader(train_data, batch_size, transform=transform, training=True)
  test_loader = KerasDataLoader(test_data, len(test_data), testing=True, transform=transform)
  val_loader = KerasDataLoader(val_data, len(val_data), transform=transform)
  #model building

  model = build_quantized_model(
          input_size=I * len(transform.agg), 
          hidden_size=H, 
          output_size=C, 
          window_size=(WINDOW_SIZE - ROLLING_WINDOW_SIZE) // STRIDE,
          l2_kernel = l2_kernel,
          l2_bias = l2_bias,
          l2_recurrent = l2_recurrent,
          dropout = dropout)
  print(model.summary())
  early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    min_delta=0.0005,
    patience=10,
    verbose=0,
    mode="auto",
    baseline=None,
    restore_best_weights=True,
    start_from_epoch=0,
  )

  #cosine learning rate scheduler to avoid plateau
  steps_per_epoch = len(train_data) // batch_size
  total_steps = steps_per_epoch * num_epochs
  min_lr = 1e-5
  lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate = lr,
    decay_steps = total_steps,
    alpha = min_lr / lr,
    warmup_steps= total_steps // 10
  )
  optimizer = tf.keras.optimizers.Adam(lr_schedule, clipnorm=1.0)
  model.compile(
      loss='sparse_categorical_crossentropy',
      optimizer=optimizer,
      metrics=["accuracy"],
  )
  #only log to tensorboard when training
  if not trial:
    log_dir = "train_log/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

  #callback for hyperparam tuning
  history = model.fit(train_loader,
                    epochs=num_epochs,
                    validation_data=val_loader,
                    validation_freq=1,
                    callbacks=[early_stopping, tensorboard_callback] if not trial else [early_stopping])
  if trial:
    return history.history['val_loss'][-1]
  try:
    test_loss, test_acc = model.evaluate(test_loader)
    test_loss = f"Test loss: {test_loss:.4f}"
    test_acc = f"Test Accuracy: {test_acc:.4f}"
    print(test_loss)
    print(test_acc)
    with open(f"metrics/metrics_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S').txt}", "w") as f:
        f.write(f"Test loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}")

  except Exception as e:
    print(e)
  return model

def objective(trial):
  return train(DATA_PATH, trial=trial, hyper_param_path='hyper_param.json')

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Hyperparameter Tuning for Keras Gesture Recognition Model")
  
  parser.add_argument('--mode', type=str, choices=['tune', 'train', 'eval'], default='train', help='Mode: tune for hyperparameter tuning, train for normal training')
  parser.add_argument('--trials', type=int, default=1, help='Number of trials for hyperparameter tuning')
  parser.add_argument('--hyper_param_path', type=str, default='hyper_param.json', help='Path to hyperparameter JSON file')
  args = parser.parse_args()

  if args.mode == 'tune':
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=args.trials)
    print("Best hyperparameters: ", study.best_params)
    with open(args.hyper_param_path, 'w') as f:
      json.dump(study.best_params, f)
  elif args.mode == 'train':
    model = train(DATA_PATH, hyper_param_path=args.hyper_param_path)
    model.save("model/quantized_gesture_model_qlstm.h5")
  else:
    co = {
            "QDense": QDense,
            "QLSTM": QLSTM,
    }
    transform = CustomTransform()
    data_paths = glob.glob(DATA_PATH)
    train_data, test_data = train_test_split(data_paths, test_size=0.2, random_state=RANDOM_SEED)
    test_loader = KerasDataLoader(test_data, len(test_data), testing=True, transform=transform)
    model = load_model(MODEL_TO_LOAD, custom_objects=co)
    y_pred = model.predict(test_loader[0][0]).tolist()
    y_pred = [np.argmax(y) for y in y_pred]
    print(y_pred)
    y_true = test_loader[0][1]
    print(y_true)
    print(classification_report(y_true, y_pred))
