from ultralytics import YOLO

#Carga un modelo YOLO preentrenado en COCO 
model = YOLO("yolo12n.pt")

# Entra el modelo con un conjunto de datos personalizado definido en 'coco8.yaml'
results = model.train(data="coco8.yaml", epochs=10, imgsz=640)

# Run inference with the YOLO12n model on the 'bus.jpg' image
results = model("carro.png")