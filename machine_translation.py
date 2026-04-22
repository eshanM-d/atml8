import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Embedding,
    Concatenate,
    Attention,
)
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import re
import nltk

nltk.download("punkt")
from nltk.tokenize import word_tokenize

# --------------------------
# 1. Dataset Preparation
# --------------------------
print("Loading and preprocessing dataset...")

# Create sample dataset (since external download failed)
# This is a representative English-Hindi parallel corpus sample
data = [
    ("Hello", "नमस्ते"),
    ("How are you", "आप कैसे हैं"),
    ("I am fine", "मैं ठीक हूँ"),
    ("Thank you", "धन्यवाद"),
    ("Good morning", "सुप्रभात"),
    ("Good night", "शुभ रात्रि"),
    ("What is your name", "आपका नाम क्या है"),
    ("My name is John", "मेरा नाम जॉन है"),
    ("Where are you from", "आप कहाँ से हो"),
    ("I am from India", "मैं भारत से हूँ"),
    ("I love you", "मैं तुमसे प्यार करता हूँ"),
    ("Please help me", "कृपया मेरी मदद करो"),
    ("I am hungry", "मुझे भूख लगी है"),
    ("I am thirsty", "मुझे प्यास लगी है"),
    ("What time is it", "कितने बजे हैं"),
    ("It is three o'clock", "तीन बजे हैं"),
    ("I am going home", "मैं घर जा रहा हूँ"),
    ("Come here", "यहाँ आओ"),
    ("Sit down", "बैठो"),
    ("Stand up", "खड़े हो जाओ"),
    ("Open the door", "दरवाज़ा खोलो"),
    ("Close the window", "खिड़की बंद करो"),
    ("I like tea", "मुझे चाय पसंद है"),
    ("He is my friend", "वह मेरा दोस्त है"),
    ("She is my sister", "वह मेरी बहन है"),
    ("This is a book", "यह एक किताब है"),
    ("That is a pen", "वह एक कलम है"),
    ("Today is Monday", "आज सोमवार है"),
    ("Tomorrow is Tuesday", "कल मंगलवार है"),
    ("Yesterday was Sunday", "कल रविवार था"),
    ("I will go to school", "मैं स्कूल जाऊँगा"),
    ("She eats rice", "वह चावल खाती है"),
    ("We play cricket", "हम क्रिकेट खेलते हैं"),
    ("They are happy", "वे खुश हैं"),
    ("The cat is black", "बिल्ली काली है"),
    ("The dog is brown", "कुत्ता भूरा है"),
    ("I have two brothers", "मेरे दो भाई हैं"),
    ("She has one sister", "उसकी एक बहन है"),
    ("The sun rises in east", "सूरज पूर्व में उगता है"),
    ("Water is wet", "पानी गीला है"),
    ("Fire is hot", "आग गर्म है"),
    ("Ice is cold", "बर्फ ठंडी है"),
    ("Birds can fly", "पक्षी उड़ सकते हैं"),
    ("Fish live in water", "मछली पानी में रहती है"),
    ("Trees have leaves", "पेड़ों में पत्ते होते हैं"),
    ("The sky is blue", "आकाश नीला है"),
    ("Grass is green", "घास हरी है"),
    ("Blood is red", "खून लाल है"),
    ("One plus one is two", "एक जोड़ एक दो होता है"),
    ("I need help", "मुझे मदद चाहिए"),
]

df = pd.DataFrame(data, columns=["english", "hindi"])

# Add start and end tokens to target sequences
df["hindi"] = df["hindi"].apply(lambda x: "<start> " + x + " <end>")


# --------------------------
# 2. Text Preprocessing
# --------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"([?.!,])", r" \1 ", text)
    text = re.sub(r'[" "]+', " ", text)
    text = text.strip()
    return text


df["english"] = df["english"].apply(clean_text)
df["hindi"] = df["hindi"].apply(clean_text)

# Tokenization
eng_tokenizer = tf.keras.preprocessing.text.Tokenizer(filters="")
eng_tokenizer.fit_on_texts(df["english"])
eng_vocab_size = len(eng_tokenizer.word_index) + 1

hin_tokenizer = tf.keras.preprocessing.text.Tokenizer(filters="")
hin_tokenizer.fit_on_texts(df["hindi"])
hin_vocab_size = len(hin_tokenizer.word_index) + 1

# Convert texts to sequences
eng_sequences = eng_tokenizer.texts_to_sequences(df["english"])
hin_sequences = hin_tokenizer.texts_to_sequences(df["hindi"])

# Padding
max_eng_len = max(len(seq) for seq in eng_sequences)
max_hin_len = max(len(seq) for seq in hin_sequences)

eng_padded = tf.keras.preprocessing.sequence.pad_sequences(
    eng_sequences, maxlen=max_eng_len, padding="post"
)
hin_padded = tf.keras.preprocessing.sequence.pad_sequences(
    hin_sequences, maxlen=max_hin_len, padding="post"
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    eng_padded, hin_padded, test_size=0.2, random_state=42
)

print(f"English vocab size: {eng_vocab_size}")
print(f"Hindi vocab size: {hin_vocab_size}")
print(f"Max English sequence length: {max_eng_len}")
print(f"Max Hindi sequence length: {max_hin_len}")

# --------------------------
# 3. Model Parameters (Same for both models)
# --------------------------
BATCH_SIZE = 8
EPOCHS = 50
EMBEDDING_DIM = 128
LSTM_UNITS = 256

# --------------------------
# 4. Simple Encoder-Decoder Model (Lab7 Reference)
# --------------------------
print("\nBuilding Simple Encoder-Decoder Model...")

# Encoder
encoder_inputs = Input(shape=(max_eng_len,))
enc_emb = Embedding(eng_vocab_size, EMBEDDING_DIM)(encoder_inputs)
encoder_lstm = LSTM(LSTM_UNITS, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(max_hin_len,))
dec_emb_layer = Embedding(hin_vocab_size, EMBEDDING_DIM)
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(LSTM_UNITS, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)
decoder_dense = Dense(hin_vocab_size, activation="softmax")
decoder_outputs = decoder_dense(decoder_outputs)

simple_model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
simple_model.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

# --------------------------
# 5. Encoder-Decoder with Attention Mechanism
# --------------------------
print("\nBuilding Encoder-Decoder with Attention Model...")

# Encoder
att_encoder_inputs = Input(shape=(max_eng_len,))
att_enc_emb = Embedding(eng_vocab_size, EMBEDDING_DIM)(att_encoder_inputs)
att_encoder_lstm = LSTM(LSTM_UNITS, return_sequences=True, return_state=True)
att_encoder_outputs, att_state_h, att_state_c = att_encoder_lstm(att_enc_emb)
att_encoder_states = [att_state_h, att_state_c]

# Decoder with Attention
att_decoder_inputs = Input(shape=(max_hin_len,))
att_dec_emb_layer = Embedding(hin_vocab_size, EMBEDDING_DIM)
att_dec_emb = att_dec_emb_layer(att_decoder_inputs)
att_decoder_lstm = LSTM(LSTM_UNITS, return_sequences=True, return_state=True)
att_decoder_outputs, _, _ = att_decoder_lstm(
    att_dec_emb, initial_state=att_encoder_states
)

# Add Attention Mechanism
attention_layer = Attention()
attention_output = attention_layer([att_decoder_outputs, att_encoder_outputs])

# Concatenate attention output with decoder outputs
concat_layer = Concatenate(axis=-1)
concat_output = concat_layer([att_decoder_outputs, attention_output])

att_decoder_dense = Dense(hin_vocab_size, activation="softmax")
att_decoder_outputs = att_decoder_dense(concat_output)

attention_model = Model([att_encoder_inputs, att_decoder_inputs], att_decoder_outputs)
attention_model.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)


# --------------------------
# 6. Prepare decoder inputs (shifted)
# --------------------------
def prepare_decoder_data(sequences):
    decoder_input_data = sequences[:, :-1]
    decoder_target_data = sequences[:, 1:]
    return decoder_input_data, decoder_target_data


decoder_input_train, decoder_target_train = prepare_decoder_data(y_train)
decoder_input_test, decoder_target_test = prepare_decoder_data(y_test)

# --------------------------
# 7. Train both models
# --------------------------
print("\nTraining Simple Encoder-Decoder Model...")
simple_history = simple_model.fit(
    [X_train, decoder_input_train],
    decoder_target_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    verbose=1,
)

print("\nTraining Attention Model...")
attention_history = attention_model.fit(
    [X_train, decoder_input_train],
    decoder_target_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    verbose=1,
)

# --------------------------
# 8. Evaluate both models
# --------------------------
print("\n--- Model Evaluation ---")
simple_loss, simple_acc = simple_model.evaluate(
    [X_test, decoder_input_test], decoder_target_test, verbose=0
)
attention_loss, attention_acc = attention_model.evaluate(
    [X_test, decoder_input_test], decoder_target_test, verbose=0
)

print(f"Simple Model - Test Loss: {simple_loss:.4f}, Test Accuracy: {simple_acc:.4f}")
print(
    f"Attention Model - Test Loss: {attention_loss:.4f}, Test Accuracy: {attention_acc:.4f}"
)

# --------------------------
# 9. Comparison Results
# --------------------------
print("\n--- Performance Comparison ---")
print(f"{'Metric':<20} {'Simple Encoder-Decoder':<25} {'Attention Model':<25}")
print("-" * 70)
print(
    f"{'Training Loss':<20} {simple_history.history['loss'][-1]:<25.4f} {attention_history.history['loss'][-1]:<25.4f}"
)
print(
    f"{'Validation Loss':<20} {simple_history.history['val_loss'][-1]:<25.4f} {attention_history.history['val_loss'][-1]:<25.4f}"
)
print(
    f"{'Training Accuracy':<20} {simple_history.history['accuracy'][-1]:<25.4f} {attention_history.history['accuracy'][-1]:<25.4f}"
)
print(
    f"{'Validation Accuracy':<20} {simple_history.history['val_accuracy'][-1]:<25.4f} {attention_history.history['val_accuracy'][-1]:<25.4f}"
)
print(f"{'Test Loss':<20} {simple_loss:<25.4f} {attention_loss:<25.4f}")
print(f"{'Test Accuracy':<20} {simple_acc:<25.4f} {attention_acc:<25.4f}")

# Plot training comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(simple_history.history["loss"], label="Simple Train")
plt.plot(simple_history.history["val_loss"], label="Simple Val")
plt.plot(attention_history.history["loss"], label="Attention Train")
plt.plot(attention_history.history["val_loss"], label="Attention Val")
plt.title("Model Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(simple_history.history["accuracy"], label="Simple Train")
plt.plot(simple_history.history["val_accuracy"], label="Simple Val")
plt.plot(attention_history.history["accuracy"], label="Attention Train")
plt.plot(attention_history.history["val_accuracy"], label="Attention Val")
plt.title("Model Accuracy Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("model_comparison.png")
print("\nComparison plot saved as 'model_comparison.png'")


# --------------------------
# 10. Inference Functions
# --------------------------
def preprocess_input(sentence):
    sentence = clean_text(sentence)
    seq = eng_tokenizer.texts_to_sequences([sentence])
    padded = tf.keras.preprocessing.sequence.pad_sequences(
        seq, maxlen=max_eng_len, padding="post"
    )
    return padded


def decode_sequence(seq):
    reverse_word_index = {v: k for k, v in hin_tokenizer.word_index.items()}
    decoded = []
    for idx in seq:
        if idx == 0:
            continue
        word = reverse_word_index.get(idx, "")
        if word == "<end>":
            break
        if word != "<start>":
            decoded.append(word)
    return " ".join(decoded)


# Test translation
print("\n--- Translation Examples ---")
test_sentences = ["Hello", "How are you", "I am fine", "Thank you", "What is your name"]

for sent in test_sentences:
    input_seq = preprocess_input(sent)

    # Simple model prediction
    target_seq = np.zeros((1, max_hin_len - 1))
    target_seq[0, 0] = hin_tokenizer.word_index["<start>"]
    simple_pred = simple_model.predict([input_seq, target_seq], verbose=0)
    simple_translation = decode_sequence(np.argmax(simple_pred[0], axis=1))

    # Attention model prediction
    att_pred = attention_model.predict([input_seq, target_seq], verbose=0)
    att_translation = decode_sequence(np.argmax(att_pred[0], axis=1))

    print(f"\nEnglish: {sent}")
    print(f"Simple Model: {simple_translation}")
    print(f"Attention Model: {att_translation}")

print("\nTraining and comparison completed successfully!")
