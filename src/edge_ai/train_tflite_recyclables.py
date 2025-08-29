import os, argparse, pathlib
import numpy as np
import tensorflow as tf

def build_transfer_model(img_size: int, num_classes: int):
    try:
        base = tf.keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3),
                                                 include_top=False, weights='imagenet')
        base.trainable = False
        inputs = tf.keras.Input(shape=(img_size, img_size, 3))
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        x = base(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
        model = tf.keras.Model(inputs, outputs)
    except Exception as e:
        # Fallback tiny CNN (no external weights)
        inputs = tf.keras.Input(shape=(img_size, img_size, 3))
        x = tf.keras.layers.Rescaling(1./255)(inputs)
        x = tf.keras.layers.Conv2D(32, 3, activation='relu')(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Conv2D(64, 3, activation='relu')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
        model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    ap = argparse.ArgumentParser(description="Train and export TFLite model for recyclables classification.")
    ap.add_argument('--data_dir', type=str, default='data/recyclables', help='Folder with class subdirs (paper, glass, plastic, etc.)')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--img_size', type=int, default=160)
    ap.add_argument('--output', type=str, default='outputs/recyclables.tflite')
    ap.add_argument('--quantize', action='store_true', help='Dynamic range quantization for TFLite.')
    args = ap.parse_args()

    data_dir = pathlib.Path(args.data_dir)
    if data_dir.exists():
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir, validation_split=0.2, subset='training', seed=42,
            image_size=(args.img_size, args.img_size), batch_size=args.batch_size
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir, validation_split=0.2, subset='validation', seed=42,
            image_size=(args.img_size, args.img_size), batch_size=args.batch_size
        )
        class_names = train_ds.class_names
        num_classes = len(class_names)
    else:
        print(f"[WARN] {data_dir} not found. Falling back to CIFAR10 demo (classes remapped to 3 buckets).")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        # Map CIFAR10 (10 classes) to 3 buckets: recyclable-ish vs organic-ish vs other (demo only)
        buckets = {0:2, 1:0, 2:2, 3:1, 4:2, 5:1, 6:2, 7:2, 8:0, 9:0}  # rough demo mapping
        y_train = np.vectorize(lambda k: buckets[int(k)])(y_train.squeeze())
        y_test = np.vectorize(lambda k: buckets[int(k)])(y_test.squeeze())
        num_classes = 3
        args.img_size = 160
        x_train = tf.image.resize(x_train, (args.img_size, args.img_size))
        x_test = tf.image.resize(x_test, (args.img_size, args.img_size))

        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(10000).batch(args.batch_size)
        val_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(args.batch_size)
        class_names = ['recyclable', 'organic', 'other']

    model = build_transfer_model(args.img_size, num_classes)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    # Export to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if args.quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    os.makedirs('outputs', exist_ok=True)
    with open(args.output, 'wb') as f:
        f.write(tflite_model)
    print(f"[OK] Saved {args.output}")
    # Save class names
    with open('outputs/class_names.json', 'w') as f:
        json.dump(class_names, f, indent=2)

if __name__ == '__main__':
    main()
