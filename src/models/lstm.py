
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dropout, Dense


def build_lstm_model(embedding_matrix, max_sequence_length, num_classes=4):
    vocab_size, embedding_dim = embedding_matrix.shape

    model = Sequential([
        Input(shape=(max_sequence_length,)),

        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            weights=[embedding_matrix],
            mask_zero=True,
            trainable=True
        ),

        LSTM(128),

        Dropout(0.3),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
