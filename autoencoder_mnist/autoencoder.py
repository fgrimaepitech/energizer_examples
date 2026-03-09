import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

import energizer as ez

def load_data():
    print("Fetching MNIST dataset (this might take a few seconds)...")
    mnist = fetch_openml('mnist_784', version=1, cache=True, as_frame=False)
    X = mnist["data"]
    
    # Normalize inputs to [0, 1] range
    X = X / 255.0
    
    # Train/Test split
    X_train, X_test = train_test_split(X, test_size=10000, random_state=42)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    return X_train, X_test

class AutoEncoder(ez.Module):
    def __init__(self):
        super().__init__()
        # Encoder: 784 -> 256 -> 128 -> 64
        self.encoder = ez.Sequential(
            ez.Linear(784, 256),
            ez.ReLU(),
            ez.Linear(256, 128),
            ez.ReLU(),
            ez.Linear(128, 64),
            ez.ReLU()
        )
        
        # Decoder: 64 -> 128 -> 256 -> 784
        self.decoder = ez.Sequential(
            ez.Linear(64, 128),
            ez.ReLU(),
            ez.Linear(128, 256),
            ez.ReLU(),
            ez.Linear(256, 784),
            ez.Sigmoid() # using Sigmoid to output values in [0, 1] for image reconstruction
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def train_autoencoder(X_train, X_test, batch_size=128, max_epochs=10, learning_rate=0.001):
    device = "gpu" # default to gpu as seen in the examples
    model = AutoEncoder()
    model.to(device)
    
    optimizer = ez.Adam(model.parameters(), lr=learning_rate)
    loss_fn = ez.MSELoss() # since we use Sigmoid at the end and inputs are [0, 1]
    
    num_samples = X_train.shape[0]
    
    # We will track losses for plotting if desired
    epoch_losses = []
    
    print(f"Starting training on device: {device}")
    start_time = time.time()
    
    for epoch in range(max_epochs):
        model.train()
        indices = np.random.permutation(num_samples)
        epoch_loss = 0.0
        batches = 0
        
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_indices = indices[start_idx:end_idx]
            
            # The input and output target are exactly the same
            x_batch = ez.Tensor(X_train[batch_indices], device=device, requires_grad=False)
            
            preds = model(x_batch)
            loss = loss_fn(preds, x_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batches += 1
            
        avg_loss = epoch_loss / batches
        epoch_losses.append(avg_loss)
        
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{max_epochs} - Loss: {avg_loss:.4f} - Elapsed: {elapsed:.2f}s")
        
    return model

def visualize_reconstructions(model, X_test, num_images=10):
    model.eval()
    device = "cpu" # we can do eval on CPU or GPU, we'll put back to cpu for plotting
    model.to(device)
    
    # Pick random images
    indices = np.random.choice(X_test.shape[0], num_images, replace=False)
    x_sample = X_test[indices]
    
    # Get reconstructions
    # We don't need gradients for inference
    with ez.no_grad():
        x_tensor = ez.Tensor(x_sample, device=device)
        reconstructed = model(x_tensor).numpy()
    
    # Plotting
    fig, axes = plt.subplots(2, num_images, figsize=(num_images * 2, 4))
    
    for i in range(num_images):
        # Display original
        ax = axes[0, i]
        ax.imshow(x_sample[i].reshape(28, 28), cmap='gray')
        ax.axis('off')
        if i == 0:
            ax.set_title("Original")
            
        # Display reconstruction
        ax = axes[1, i]
        ax.imshow(reconstructed[i].reshape(28, 28), cmap='gray')
        ax.axis('off')
        if i == 0:
            ax.set_title("Reconstructed")
            
    plt.tight_layout()
    output_path = "autoencoder_mnist/reconstruction.png"
    plt.savefig(output_path)
    print(f"Reconstruction visualization saved to {output_path}")
    plt.close()

if __name__ == "__main__":
    X_train, X_test = load_data()
    trained_model = train_autoencoder(X_train, X_test, max_epochs=20, learning_rate=0.001)
    visualize_reconstructions(trained_model, X_test)
