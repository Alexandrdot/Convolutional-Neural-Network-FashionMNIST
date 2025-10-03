import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import numpy as np

# Классы Fashion MNIST
FASHION_CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

def load_and_preprocess_data():
    """Загрузка и предобработка данных Fashion MNIST"""
    print("=== ЗАГРУЗКА FASHION MNIST ===")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    
    # Добавляем канал цвета и меняем размер
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    x_train = tf.image.resize(x_train, [128, 128])
    x_test = tf.image.resize(x_test, [128, 128])
    x_train = tf.repeat(x_train, 3, axis=-1)
    x_test = tf.repeat(x_test, 3, axis=-1)
    
    print(f"Train: {x_train.shape}")
    print(f"Test: {x_test.shape}")
    print(f"Number of classes: {len(FASHION_CLASSES)}")
    print(f"Classes: {FASHION_CLASSES}")
    
    return (x_train, y_train), (x_test, y_test), FASHION_CLASSES

def create_data_pipelines(x_train, y_train, x_test, y_test, batch_size=32, img_size=128):
    """Создание пайплайнов данных для обучения и валидации"""
    
    def preprocess_data(images, labels):
        images = tf.cast(images, tf.float32) / 255.0
        return images, labels

    # Создаем tf.data.Dataset
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.map(preprocess_data)
    train_ds = train_ds.shuffle(5000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    val_ds = val_ds.map(preprocess_data)
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    return train_ds, val_ds


def create_model(input_shape=(128, 128, 3), num_classes=10):
    """Создание модели для классификации Fashion MNIST"""
    
    data_augmentation = Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.2),
    ])

    model = Sequential([
        layers.Input(shape=input_shape),
        data_augmentation,
        
        # Первый блок
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        
        # Второй блок
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.3),
        
        # Третий блок
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.4),
        
        # Классификация
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def compile_model(model, learning_rate=0.001):
    """Компиляция модели"""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def print_dataset_info(x_train, y_train, x_test, y_test, class_names):
    """Печать информации о dataset"""
    print(f"\n=== ИНФОРМАЦИЯ О ДАТАСЕТЕ ===")
    print(f"Train samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Image shape: {x_train.shape[1:]}")
    
    # Распределение по классам
    train_counts = np.bincount(y_train.flatten())
    test_counts = np.bincount(y_test.flatten())
    
    print(f"\nРаспределение по классам:")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}: {train_counts[i]} train, {test_counts[i]} test")