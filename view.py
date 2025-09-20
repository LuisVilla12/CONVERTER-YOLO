import cv2
import matplotlib.pyplot as plt
# --- Rutas de tus archivos ---
img_path = "dataset/15675.jpg"       # Cambia por el nombre de tu imagen
labels_path = "dataset/15675.txt"    # El txt con las etiquetas YOLO

# --- Leer imagen ---
image = cv2.imread(img_path)
h, w = image.shape[:2]

# --- Leer y dibujar cada línea del txt ---
with open(labels_path, "r") as f:
    for line in f:
        if line.strip() == "":
            continue
        cls, x_center, y_center, width, height = map(float, line.split())

        # Convertir a coordenadas en píxeles
        x_center *= w
        y_center *= h
        width *= w
        height *= h

        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)

        # Dibujar caja y etiqueta
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{int(cls)}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# --- Mostrar resultado ---
plt.figure(figsize=(10, 8))
plt.imshow(image_rgb)
plt.title("Imagen con cajas YOLO")
plt.axis("off")
plt.show()
