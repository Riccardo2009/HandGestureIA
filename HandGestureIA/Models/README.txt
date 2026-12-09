Metti qui i file .onnx (vengono copiati accanto all'exe a ogni build):

1) Modelli mani (una tantum, scaricali con internet e poi l'app gira offline)
   - palm_detection_mediapipe_2023feb.onnx
       da https://huggingface.co/opencv/palm_detection_mediapipe  (cartella dei file del modello)
   - handpose_estimation_mediapipe_2023feb.onnx
       da https://huggingface.co/opencv/handpose_estimation_mediapipe  (file da ~4 MB)
   Sono le conversioni ONNX dei modelli MediaPipe pubblicate in OpenCV Zoo (licenza Apache 2.0).
   Usa le versioni NON quantizzate (senza _int8): le int8 danno risultati meno affidabili.
   Se i nomi dei file differiscono, cambia le due costanti PalmModel / HandModel in MainWindow.xaml.cs.

2) Modello LIS (dopo il training su Colab)
   - sign_model.onnx
   - labels.json
