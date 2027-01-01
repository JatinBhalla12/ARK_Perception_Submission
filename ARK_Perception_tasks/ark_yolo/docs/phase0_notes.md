# Phase 0: Core Concepts

## How Convolution Filters Extract Features
To a computer, an image is just a grid of numbers showing how bright each pixel is (three grids for Red, Green, and Blue). A convolution filter (kernel) is a tiny grid of numbers, like `3 × 3`, that slides across the image one step at a time. At every stop, it multiplies its numbers by the pixels underneath and adds them up to produce one new number, building a new grid called a **feature map**. Early filters pick up simple patterns like vertical edges, horizontal edges, or corners. Deeper layers combine those into bigger shapes, like the lit bars of a 7-segment display and finally complete digits.

## Transfer Learning
Training a neural network from scratch takes thousands of images and a lot of time. Instead, transfer learning starts with a model already trained on a large general dataset (`yolo11n.pt`). Because its early layers already know how to spot edges, lines, and corners, we keep them and replace only the last layer to match our 15 smart-meter labels (`0`–`9`, `.`, `A`, `V`, `U`, `-`). Fine-tuning it for 50 epochs (`imgsz=640`, `batch=16`) gave strong results much faster.

## INT8 Quantization
Normal neural network weights are stored as 32-bit decimal numbers (`FP32`, 4 bytes each). **Static INT8 post-training quantization** converts both weights and activations into simple 8-bit whole numbers from `-128` to `127` (1 byte each) using:

`q = round(x / s) + z`

A few sample images from `dataset/data.yaml` are passed through the model first (calibration) so it knows the typical range of numbers each layer outputs. In this project, INT8 quantization shrank `best.pt` from **`10.19 MiB` → `3.02 MiB`** (**`3.4×` smaller**).

## Lightweight Edge Runtimes
Running full PyTorch or TensorFlow on a Raspberry Pi uses too much RAM and storage. Exporting to **`.tflite` (Google LiteRT)** lets deployment run with only `cv2`, `numpy`, and the lightweight **`ai_edge_litert`** runtime interpreter.
