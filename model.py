from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LeakyReLU, GRU, LSTM, Flatten, Dense

def build_model(features, unroll_rnn=False):
    model = Sequential()

    model.add(Conv1D(filters=8, input_shape=(features, 1), kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=2, padding="same"))

    model.add(LeakyReLU(alpha=0.3))
    model.add(Conv1D(filters=16, kernel_size=3, strides=1, padding="same"))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))

    model.add(Conv1D(filters=16, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))

    model.add(Conv1D(filters=32, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))

    model.add(GRU(16, return_sequences=True, recurrent_activation='sigmoid', reset_after=True, unroll=unroll_rnn))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))

    model.add(Conv1D(filters=64, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=2, padding="same"))

    model.add(Conv1D(filters=32, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))

    model.add(LSTM(16, return_sequences=True, recurrent_activation='sigmoid', unroll=unroll_rnn))

    model.add(Conv1D(filters=16, kernel_size=3, strides=1, padding="same", activation='linear'))
    model.add(Flatten())
    model.add(Dense(units=2, activation='softmax'))
    return model
