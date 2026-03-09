# MNIST Autoencoder with Energizer

This example demonstrates how to build and train a simple Multi-Layer Perceptron (MLP) autoencoder using the custom `energizer` deep learning library.

The script fetches the MNIST dataset using `scikit-learn`, builds an encoder and a decoder with `energizer.Sequential`, and trains the model to reconstruct the numbers using `energizer.MSELoss`.

## Results

![Reconstruction](reconstruction.png)

## Requirements
Ensure you have installed the required packages:

```bash
pip install -r ../requirements.txt
```

## Running the Example

Execute the script from the root path of this example:

```bash
python autoencoder.py
```

The script will:
1. Fetch and preprocess the MNIST data.
2. Train the Autoencoder model for 10 epochs.
3. Generate a `reconstruction.png` image comparing the original digit images to the autoencoder's reconstructed outputs.
