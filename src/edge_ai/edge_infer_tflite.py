import argparse, json, numpy as np
from PIL import Image

def load_interpreter(model_path):
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    except Exception:
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=model_path)

def preprocess(image_path, img_size):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((img_size, img_size))
    x = np.asarray(img, dtype=np.float32)
    # Model was trained with MobileNetV2 preprocessing if transfer; but for simplicity use 0-1 scaling
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    return x

def main():
    ap = argparse.ArgumentParser(description="Run inference with a TFLite model.")
    ap.add_argument('--model', type=str, required=True, help='Path to .tflite file')
    ap.add_argument('--image', type=str, required=True, help='Path to input image')
    ap.add_argument('--img_size', type=int, default=160)
    ap.add_argument('--labels', type=str, default='outputs/class_names.json')
    args = ap.parse_args()

    interpreter = load_interpreter(args.model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    x = preprocess(args.image, args.img_size).astype(input_details['dtype'])
    interpreter.set_tensor(input_details['index'], x)
    interpreter.invoke()
    y = interpreter.get_tensor(output_details['index'])[0]

    try:
        labels = json.load(open(args.labels))
    except Exception:
        labels = [str(i) for i in range(len(y))]

    top = int(np.argmax(y))
    print("Prediction:", labels[top], "probs:", y.tolist())

if __name__ == '__main__':
    main()
