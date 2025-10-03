import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from model_utils import FASHION_CLASSES, create_data_pipelines, load_and_preprocess_data

def load_trained_model(model_path='best_fashion_model.keras'):
    """Загрузка обученной модели"""
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"Модель успешно загружена из {model_path}")
        return model
    except:
        print(f"Ошибка загрузки модели из {model_path}")
        return None

def evaluate_model(model, val_ds):
    """Полная оценка модели"""
    print("\n=== ТЕСТИРОВАНИЕ МОДЕЛИ ===")
    
    # Оценка на тестовом наборе
    test_loss, test_accuracy = model.evaluate(val_ds, verbose=1)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    return test_loss, test_accuracy

def show_predictions(model, dataset, class_names, num_samples=10):
    """Визуализация предсказаний модели"""
    plt.figure(figsize=(15, 6))
    
    for images, labels in dataset.take(1):
        predictions = model.predict(images, verbose=0)
        
        for i in range(min(num_samples, len(images))):
            plt.subplot(2, 5, i + 1)
            
            # Показываем изображение (конвертируем в grayscale для отображения)
            plt.imshow(images[i].numpy()[:, :, 0], cmap='gray')
            
            # Получаем метки и уверенность
            true_label = class_names[labels[i]]
            pred_label = class_names[np.argmax(predictions[i])]
            confidence = np.max(predictions[i])
            
            # Определяем цвет текста
            color = 'green' if true_label == pred_label else 'red'
            
            plt.title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}', 
                     color=color, fontsize=8)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('fashion_predictions.png', dpi=150, bbox_inches='tight')
        plt.show()
        break

def show_class_accuracy(model, dataset, class_names):
    """Показать accuracy по каждому классу"""
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns
    
    y_true = []
    y_pred = []
    
    # Собираем предсказания
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
    
    # Classification report
    print("\n=== ТОЧНОСТЬ ПО КЛАССАМ ===")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.title('Confusion Matrix - Fashion MNIST')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('fashion_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()

def main():
    # Загрузка модели
    model = load_trained_model('best_fashion_model.keras')
    if model is None:
        model = load_trained_model('trained_fashion_model.keras')
    if model is None:
        print("Не найдена обученная модель. Сначала запустите train_model.py")
        return
    
    # Загрузка данных для тестирования
    (x_train, y_train), (x_test, y_test), class_names = load_and_preprocess_data()
    _, test_ds = create_data_pipelines(x_train, y_train, x_test, y_test)
    
    # Оценка модели
    test_loss, test_accuracy = evaluate_model(model, test_ds)
    
    # Визуализация предсказаний
    show_predictions(model, test_ds, class_names)
    
    # Детальный анализ по классам
    show_class_accuracy(model, test_ds, class_names)

if __name__ == "__main__":
    main()