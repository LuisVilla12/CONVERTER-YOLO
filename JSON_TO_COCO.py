import os
import json
import argparse
from glob import glob

def collect_image_file(basedir, base_name):
    # busca archivos de imagen con mismo basename en el directorio (ignora mayúsculas)
    try:
        for fname in os.listdir(basedir):
            stem, ext = os.path.splitext(fname)
            if stem.lower() == str(base_name).lower() and ext.lower() in (".jpg", ".jpeg", ".bmp", ".png"):
                return fname
    except FileNotFoundError:
        pass
    # fallback: buscar por cualquier extensión con mismo stem
    pattern = os.path.join(basedir, f"{base_name}.*")
    for path in glob(pattern):
        if os.path.splitext(path)[1].lower() in (".jpg", ".jpeg", ".bmp", ".png"):
            return os.path.basename(path)
    return f"{base_name}.jpg"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Carpeta con JSON por imagen")
    parser.add_argument("--images_dir", required=False, help="Carpeta donde buscar los archivos de imagen (opcional)")
    parser.add_argument("--output", default="coco_annotations.json", help="Archivo COCO de salida")
    parser.add_argument("--coords-center", action="store_true", help="Si los x,y en los JSON son centros en vez de esquina superior izquierda")
    args = parser.parse_args()

    json_files = [p for p in glob(os.path.join(args.input_dir, "*.json"))]
    if not json_files:
        print("No se encontraron archivos .json en", args.input_dir)
        return

    # Evitar procesar el archivo de salida si está en la misma carpeta
    out_abs = os.path.abspath(args.output)
    json_files = [p for p in json_files if os.path.abspath(p) != out_abs]

    categories_map = {}
    categories = []
    images = []
    annotations = []
    ann_id = 1
    img_counter = 1
    name_to_id = {}

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        base_name = os.path.splitext(os.path.basename(jf))[0]

        # Determinar image id: preferir sample_id si es entero, sino usar id secuencial por filename
        img_id = None
        sample_id = data.get("sample_id")
        if sample_id is not None:
            try:
                img_id = int(sample_id)
            except Exception:
                pass
        if img_id is None:
            try:
                img_id = int(base_name)
            except Exception:
                if base_name in name_to_id:
                    img_id = name_to_id[base_name]
                else:
                    img_id = img_counter
                    name_to_id[base_name] = img_id
                    img_counter += 1

        img_width = data.get("width") or data.get("image_width") or 0
        img_height = data.get("height") or data.get("image_height") or 0

        filename = data.get("file_name") or collect_image_file(args.images_dir or args.input_dir, base_name)

        images.append({
            "id": img_id,
            "width": img_width if img_width is not None else 0,
            "height": img_height if img_height is not None else 0,
            "file_name": filename
        })

        for label in data.get("labels", []):
            cls_name = label.get("class") or label.get("label") or "unknown"
            if cls_name not in categories_map:
                cid = len(categories_map) + 1
                categories_map[cls_name] = cid
                categories.append({"id": cid, "name": cls_name, "supercategory": ""})
            cat_id = categories_map[cls_name]

            x = label.get("x", 0)
            y = label.get("y", 0)
            w = label.get("width", label.get("w", 0))
            h = label.get("height", label.get("h", 0))

            if args.coords_center:
                x = float(x) - float(w)/2
                y = float(y) - float(h)/2

            bbox = [float(x), float(y), float(w), float(h)]
            area = float(w) * float(h)

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
                "segmentation": []
            })
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    # Asegurarse de que el directorio de salida exista
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    print("COCO file creado en:", args.output)
    print("Imágenes:", len(images), "Anotaciones:", len(annotations), "Clases:", len(categories))

if __name__ == "__main__":
    main()