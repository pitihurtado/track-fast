# TRACK FAST

Primera app del proyecto **CREAR APPS PARA EDITAR VÍDEO**.

## Qué hace

1. Subes un clip de hasta 25 segundos.
2. Seleccionas un fotograma.
3. Haces clic sobre el pecho del jugador.
4. Añades texto o una imagen PNG.
5. Eliges Diana, Foco, Glow o solo texto/PNG.
6. Descargas el MP4 conservando el audio.

El tracking se calcula a 15 fps y 640 px para ganar velocidad. El vídeo final conserva la resolución, velocidad y audio originales.

## Ejecutar en Google Colab

1. Abre un cuaderno nuevo en Google Colab.
2. Selecciona **Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU**.
3. Sube esta carpeta a GitHub.
4. Ejecuta en una celda, cambiando la URL por la del repositorio:

```python
!git clone URL_DE_TU_REPOSITORIO
%cd NOMBRE_REPOSITORIO/track-fast
!pip -q install -r requirements.txt
!python app.py
```

Colab mostrará una dirección `gradio.live`. Haz clic en ella para abrir la app.

## Clip de validación

- Archivo: `3.mp4`
- Duración: 17,52 s
- Resolución: 1280×720
- Frecuencia: 60 fps

Este clip contiene cámara móvil, cruces de jugadores y desplazamientos rápidos. Es una prueba exigente y adecuada para validar la primera versión.
