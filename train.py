"""
CNN Model Training for Gesture Recognition
Deep Learning model banate hain
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import cv2
import os
import pickle
import matplotlib.pyplot as plt

class GestureCNNTrainer:
    def __init__(self, data_path='data'):
        self.data_path = data_path
        self.model = None
        self.history = None
        self.class_names = []
        
    def load_dataset(self):
        """Dataset load karo"""
        print("Loading dataset...")
        
        X_train = []
        y_train = []
        X_test = []
        y_test = []
        
        train_path = os.path.join(self.data_path, 'train')
        test_path = os.path.join(self.data_path, 'test')
        
        # Get class names
        self.class_names = sorted(os.listdir(train_path))
        print(f"Classes found: {self.class_names}")
        
        # Load training data
        for label, class_name in enumerate(self.class_names):
            class_path = os.path.join(train_path, class_name)
            
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img / 255.0  # Normalize
                
                X_train.append(img)
                y_train.append(label)
        
        # Load testing data
        for label, class_name in enumerate(self.class_names):
            class_path = os.path.join(test_path, class_name)
            
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img / 255.0
                
                X_test.append(img)
                y_test.append(label)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_test = np.array(X_test)
        y_test = np.array(y_test)
        
        print(f"\nDataset loaded:")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"Image shape: {X_train[0].shape}")
        print(f"Number of classes: {len(self.class_names)}")
        
        return X_train, y_train, X_test, y_test
    
    def build_cnn_model(self, input_shape=(64, 64, 3), num_classes=7):
        """CNN model banao"""
        
        print("\nBuilding CNN model...")
        
        model = keras.Sequential([
            # Convolutional Block 1
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Convolutional Block 2
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Convolutional Block 3
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\nModel Architecture:")
        model.summary()
        
        self.model = model
        return model
    
    def train_model(self, X_train, y_train, X_test, y_test, epochs=50):
        """Model train karo"""
        
        print("\n" + "="*60)
        print("TRAINING STARTED")
        print("="*60)
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001
        )
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED")
        print("="*60)
        
        # Evaluate
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test)
        print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")
        print(f"Test Loss: {test_loss:.4f}")
        
        return self.history
    
    def plot_training_history(self):
        """Training graphs banao"""
        
        plt.figure(figsize=(12, 4))
        
        # Accuracy plot
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Loss plot
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        print("\n✅ Training plots saved as 'training_history.png'")
        plt.show()
    
    def save_model(self, model_path='models'):
        """Model save karo"""
        
        os.makedirs(model_path, exist_ok=True)
        
        # Save model
        model_file = os.path.join(model_path, 'gesture_cnn_model.h5')
        self.model.save(model_file)
        print(f"\n✅ Model saved: {model_file}")
        
        # Save class names
        labels_file = os.path.join(model_path, 'gesture_labels.pkl')
        with open(labels_file, 'wb') as f:
            pickle.dump(self.class_names, f)
        print(f"✅ Labels saved: {labels_file}")

if __name__ == "__main__":
    print("\n🧠 CNN Model Training for Gesture Recognition")
    print("="*60)
    
    # Initialize trainer
    trainer = GestureCNNTrainer()
    
    # Load data
    X_train, y_train, X_test, y_test = trainer.load_dataset()
    
    # Build model
    model = trainer.build_cnn_model(num_classes=len(trainer.class_names))
    
    # Train model
    trainer.train_model(X_train, y_train, X_test, y_test, epochs=50)
    
    # Plot results
    trainer.plot_training_history()
    
    # Save model
    trainer.save_model()
    
    print("\n✅ Training complete! Model ready to use.")