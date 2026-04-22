# Torch-to-Edge

A minimal example projet to convert PyTorch models to Tensorflow Lite (now LiteRT Edge)

## Usage

**IMPORTANT:** The libraries used in this project only work with Python <= 3.13, the latest Python version (3.14) is not covered, set your environment accordingly

1. Set the paths in the registry file for the datasets according to your setup
2. Run convert.py like so

```
python convert.py --model /path/to/model.pth --dataset cifar10
```

3. profit

## Deployment on EdgeTPU
First compile the tensorflow lite model using the Google provided compiler docker, or the Colab tutorial, and then transfer the model to the TPU according to your platform specs (eg: Mendel Development Toolkit for the Coral Dev Board), a short python file to load and run the model on a dummy input should do the trick.



