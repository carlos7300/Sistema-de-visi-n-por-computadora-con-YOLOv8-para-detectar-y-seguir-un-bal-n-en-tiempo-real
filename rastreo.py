import cv2
from ultralytics import YOLO

def iniciar_rastreo():
    # 1. Cargar el modelo entrenado en Colab/Local de forma correcta
    ruta_modelo = r"C:\Users\Jejef\AppData\Local\Programs\Microsoft VS Code\runs\detect\yolov8_servos\weights\best.pt"
    model = YOLO(ruta_modelo)
    
    # 2. Inicializar la cámara web
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara web.")
        return

    # Obtener la resolución del cuadro de video de forma dinámica
    ancho_pantalla = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto_pantalla = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Calcular las coordenadas del centro exacto de tu monitor/cámara
    centro_x_pantalla = ancho_pantalla // 2
    centro_y_pantalla = alto_pantalla // 2

    print(f"Resolución de la cámara: {ancho_pantalla}x{alto_pantalla}")
    print(f"Punto de origen (0,0) asignado en: ({centro_x_pantalla}, {centro_y_pantalla})")
    print("Iniciando visualización. Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error al capturar el cuadro de video.")
            break
            
        # 3. Inferencia de alta velocidad apuntando a tu gráfica (device=0)
        results = model(frame, conf=0.45, device=0, verbose=False)
        
        # Dibujar líneas de referencia (ejes X e Y discretos) para ver el plano cartesiano en pantalla
        cv2.line(frame, (centro_x_pantalla, 0), (centro_x_pantalla, alto_pantalla), (150, 150, 150), 1)
        cv2.line(frame, (0, centro_y_pantalla), (ancho_pantalla, centro_y_pantalla), (150, 150, 150), 1)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Extraer los extremos del encuadre
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # --- MATEMÁTICAS DEL CENTRO GEOMÉTRICO ---
                # Encontrar el píxel del centro del objeto detectado
                obj_centro_x = x1 + (x2 - x1) // 2
                obj_centro_y = y1 + (y2 - y1) // 2
                
                # Mapear las coordenadas con base al origen (0,0) central de la pantalla
                coordenada_x = obj_centro_x - centro_x_pantalla
                coordenada_y = centro_y_pantalla - obj_centro_y # Invertimos la Y de OpenCV para que "arriba" sea positivo
                
                # --- AJUSTE VISUAL REQUERIDO (Punto en lugar de recuadro) ---
                # Dibujar un punto sólido (círculo relleno) en el centro de la figura detectada
                cv2.circle(frame, (obj_centro_x, obj_centro_y), 8, (0, 0, 255), -1)
                
                # Mostrar en pantalla la posición numérica calculada en tiempo real
                texto_posicion = f"Coord: ({coordenada_x}, {coordenada_y})"
                cv2.putText(frame, texto_posicion, (obj_centro_x + 12, obj_centro_y - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Monitoreo temporal en terminal antes de mandarlo a la ESP32
                print(f"Rastreo actual -> X_Servo: {coordenada_x} | Y_Servo: {coordenada_y}")

        # Mostrar la ventana interactiva
        cv2.imshow("Prueba de Rastreo de Centro (0,0) - GPU", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    iniciar_rastreo()