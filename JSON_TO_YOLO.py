import json
from pathlib import Path
import cv2

# ===== CONFIGURACIÓN =====

ruta = Path("dataset")   # carpeta que contiene los jpg y json
classes = {}  # dict para mapear nombre de clase -> id int

# Si conoces ya las clases, puedes usar algo como:
# classes = {"E.coli": 0, "Staphylococcus": 1, "Salmonella": 2, ...}

# Si no, las recopilamos automáticamente del dataset:
def recolectar_clases(json_paths):
    cls_set = set()
    for jp in json_paths:
        with open(jp, "r", encoding="utf-8") as f:
            d = json.load(f)
        for lbl in d.get("labels", []):
            cls_set.add(lbl["class"])
    return sorted(list(cls_set))

# ===== PROCESO =====

# 1. Encontrar todos los archivos JSON para saber todas las clases
json_files = list(ruta.glob("*.json"))
clase_lista = recolectar_clases(json_files)

# Crear mapa clase->id
classes = {cls_name: idx for idx, cls_name in enumerate(clase_lista)}
print("Clases detectadas:", classes)

# 2. Para cada imagen, generar el .txt correspondiente
for img_path in ruta.glob("*.jpg"):
    json_path = img_path.with_suffix(".json")
    if not json_path.exists():
        continue

    # Leer imagen para obtener tamaño
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"¡Error al leer imagen {img_path}!")
        continue
    height_img, width_img = img.shape[:2]

    # Leer anotaciones
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    lines = []
    for lbl in data.get("labels", []):
        cls_name = lbl["class"]
        # Si aparece una clase no esperada, podría lanzar error o ignorarla
        if cls_name not in classes:
            print(f"Clase no reconocida {cls_name} en {json_path}")
            continue
        cls_id = classes[cls_name]

        x = lbl["x"]
        y = lbl["y"]
        w = lbl["width"]
        h = lbl["height"]

        # Calcular valores normalizados
        x_center = (x + w / 2) / width_img
        y_center = (y + h / 2) / height_img
        w_norm = w / width_img
        h_norm = h / height_img

        # Asegurarse de que los valores están entre 0 y 1
        # (opcional: puedes recortar si hay cajas que se salen)
        line = f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
        lines.append(line)

    # Guardar el archivo .txt
    txt_path = img_path.with_suffix(".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

print("Conversión de JSON a YOLO completada ✅")

# 3. Crear el archivo data.yaml para YOLOv12

data_yaml = {
    "path": str(ruta),  # o la raíz del dataset si separas train/val
    "train": "images/train",  # rutas relativas, depende de cómo organizas
    "val": "images/val",
    "nc": len(classes),
    "names": clase_lista
}

# Guardar YAML
import yaml  # pip install pyyaml
yaml_path = ruta / "data.yaml"
with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.dump(data_yaml, f, sort_keys=False)

print(f"Archivo data.yaml creado en {yaml_path}")
