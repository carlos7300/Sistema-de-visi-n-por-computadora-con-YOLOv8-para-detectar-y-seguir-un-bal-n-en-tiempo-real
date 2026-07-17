import cv2
import serial
import time
from ultralytics import YOLO

# --- CONFIGURACIÓN SERIAL ---
# Nota: Si no hay ESP32 conectado, el código sigue funcionando en modo detección.
try:
    # Ajusta 'COM3' al puerto real de tu ESP32
    arduino = serial.Serial(port='COM3', baudrate=115200, timeout=0.05)
    time.sleep(2)
    print("Conexión serial establecida en el puerto COM3.")
except Exception:
    arduino = None
    print("Aviso: No se detectó ESP32. Corriendo en modo detección sin control serial.")

# Si quieres deshabilitar el ESP32 temporalmente, deja arduino = None aquí
# arduino = None

def iniciar_rastreo():
    ruta_modelo = "yolov8n.pt"
    model = YOLO(ruta_modelo)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    ancho_pantalla = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto_pantalla = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    centro_x_pantalla = ancho_pantalla // 2
    centro_y_pantalla = alto_pantalla // 2

    # Tiempo de control para no saturar el buffer serial del ESP32
    ultimo_envio = time.time()
    intervalo_envio = 0.03  # Enviar datos cada 30ms

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        results = model(frame, conf=0.45, device=0, verbose=False)
        
        # Dibujar plano cartesiano de referencia
        cv2.line(frame, (centro_x_pantalla, 0), (centro_x_pantalla, alto_pantalla), (150, 150, 150), 1)
        cv2.line(frame, (0, centro_y_pantalla), (ancho_pantalla, centro_y_pantalla), (150, 150, 150), 1)

        coordenada_x, coordenada_y = 0, 0
        objeto_detectado = False

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                obj_centro_x = x1 + (x2 - x1) // 2
                obj_centro_y = y1 + (y2 - y1) // 2
                
                coordenada_x = obj_centro_x - centro_x_pantalla
                coordenada_y = centro_y_pantalla - obj_centro_y  # Invertido para que arriba sea positivo
                
                objeto_detectado = True
                
                # Dibujar punto central
                cv2.circle(frame, (obj_centro_x, obj_centro_y), 8, (0, 0, 255), -1)
                cv2.putText(frame, f"({coordenada_x}, {coordenada_y})", (obj_centro_x + 12, obj_centro_y - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                break # Solo rastreamos el primer objeto detectado por cuadro

        # --- ENVÍO SERIAL CONTROLADO ---
        if objeto_detectado and (time.time() - ultimo_envio > intervalo_envio):
            # Aplicar zona muerta de 15 píxeles para evitar vibraciones innecesarias
            enviar_x = coordenada_x if abs(coordenada_x) > 15 else 0
            enviar_y = coordenada_y if abs(coordenada_y) > 15 else 0
            
            # Si no hay ESP32 conectado, el código continúa aquí sin errores.
            if arduino:
                # Construimos la cadena terminada en salto de línea: "X12Y-45\n"
                mensaje = f"X{enviar_x}Y{enviar_y}\n"
                arduino.write(mensaje.encode('utf-8'))
            else:
                # En modo sin ESP32 no hacemos nada con el mensaje.
                pass
                # Si quieres ver los valores en pantalla, puedes descomentar la línea siguiente:
                # print(f"Simulación: enviar X{enviar_x} Y{enviar_y}")
                
            ultimo_envio = time.time()

        cv2.imshow("Control Pan-Tilt - YOLOv8", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    if arduino:
        arduino.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    iniciar_rastreo()
