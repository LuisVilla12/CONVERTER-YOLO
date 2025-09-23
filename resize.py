import cv2
import os

# Carpetas de entrada y salida
input_img_folder = "dataset/images/val"
output_img_folder = "dataset/images/val_resized"
os.makedirs(output_img_folder, exist_ok=True)

input_label_folder = "dataset/labels/val"
output_label_folder = "dataset/labels/val_resized"
os.makedirs(output_label_folder, exist_ok=True)

# Tamaño deseado
target_width = 640
target_height = 640

for img_name in os.listdir(input_img_folder):
    if not img_name.endswith((".jpg", ".png")):
        continue
    
    # --- Redimensionar imagen ---
    img_path = os.path.join(input_img_folder, img_name)
    img = cv2.imread(img_path)
    original_height, original_width = img.shape[:2]
    
    resized_img = cv2.resize(img, (target_width, target_height))
    cv2.imwrite(os.path.join(output_img_folder, img_name), resized_img)

    # --- Ajustar labels YOLO ---
    label_name = os.path.splitext(img_name)[0] + ".txt"
    input_label_path = os.path.join(input_label_folder, label_name)
    output_label_path = os.path.join(output_label_folder, label_name)

    if os.path.exists(input_label_path):
        with open(input_label_path, "r") as f:
            lines = f.readlines()
        
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            cls_id = parts[0]
            x_center = float(parts[1]) * original_width
            y_center = float(parts[2]) * original_height
            w = float(parts[3]) * original_width
            h = float(parts[4]) * original_height

            # Redimensionar a la nueva imagen
            x_center = x_center * target_width / original_width
            y_center = y_center * target_height / original_height
            w = w * target_width / original_width
            h = h * target_height / original_height

            # Convertir de nuevo a formato YOLO normalizado
            x_center /= target_width
            y_center /= target_height
            w /= target_width
            h /= target_height

            new_lines.append(f"{cls_id} {x_center} {y_center} {w} {h}\n")
        
        with open(output_label_path, "w") as f:
            f.writelines(new_lines)

print("Redimensionamiento completado!")
