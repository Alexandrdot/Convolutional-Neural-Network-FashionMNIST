import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from model_utils import load_and_preprocess_data, create_data_pipelines, create_model, compile_model, print_dataset_info

def plot_training_history(history):
    """Визуализация процесса обучения"""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title('Loss')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fashion_training_history.png')
    plt.show()

def main():
    # Загрузка данных
    (x_train, y_train), (x_test, y_test), class_names = load_and_preprocess_data()
    print_dataset_info(x_train, y_train, x_test, y_test, class_names)
    
    # Создание пайплайнов данных
    train_ds, val_ds = create_data_pipelines(x_train, y_train, x_test, y_test)
    
    # Создание или загрузка модели
    try:
        model = tf.keras.models.load_model('best_fashion_model.keras')
        print("Загружена существующая модель для дообучения")
        epochs = 10  # Добучаем еще 15 эпох
    except:
        model = create_model(num_classes=len(class_names))
        model = compile_model(model)
        print("Создана новая модель")
        epochs = 25  # Обучаем с нуля 25 эпох
    
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5),
        ModelCheckpoint('best_fashion_model.keras', monitor='val_loss', save_best_only=True)
    ]

    # Обучение
    print("=== НАЧАЛО ОБУЧЕНИЯ ===")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Загрузка лучшей модели
    model = tf.keras.models.load_model('best_fashion_model.keras')

    # Визуализация
    plot_training_history(history)

    # Финальная оценка
    train_loss, train_acc = model.evaluate(train_ds, verbose=0)
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)

    print(f"\n=== РЕЗУЛЬТАТЫ ===")
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # Сохраняем финальную модель
    model.save('trained_fashion_model.keras')
    print("Модель сохранена как 'trained_fashion_model.keras'")

if __name__ == "__main__":
    main()