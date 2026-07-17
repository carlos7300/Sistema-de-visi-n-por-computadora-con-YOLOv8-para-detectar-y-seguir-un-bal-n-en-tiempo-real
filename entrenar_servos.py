from ultralytics import YOLO

def iniciar_entrenamiento():
    # Ruta absoluta de tu archivo de configuración del dataset
    path_yaml = r"C:\Users\Jejef\Downloads\chingaderasdeteccionvisual\deteccion_por_servos\data.yaml"
    
    print("Cargando modelo base de YOLOv8...")
    model = YOLO("yolov8n.pt")  # Nano: ideal para la velocidad en milisegundos que necesitas
    
    print("Iniciando el entrenamiento nativo en la GPU RTX 5050...")
    model.train(
        data=path_yaml,       
        epochs=50,            
        imgsz=640,            
        batch=16,             # Aprovechamos la VRAM de tu tarjeta
        device=0,             # INDICAMOS TU GRÁFICA RTX 5050 (Ya no se bloqueará)
        workers=2,            
        name="yolov8_servos" 
    )
    
    print("\n========================================================")
    print("¡Entrenamiento completado localmente!")
    print("Los resultados se guardaron en: runs/detect/yolov8_servos/weights/best.pt")
    print("========================================================")

if __name__ == "__main__":
    iniciar_entrenamiento()