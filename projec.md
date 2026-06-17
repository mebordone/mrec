# meet-recorder — Especificación del proyecto

Aplicación de escritorio para grabar reuniones de Google Meet (u otras videollamadas) y transcribirlas localmente con identificación de oradores.

---

## Objetivo

Capturar en simultáneo el audio del sistema (voces remotas) y el micrófono local (voz propia), combinarlos en un único archivo de audio, y luego transcribir offline con separación de oradores usando aceleración GPU.

---

## Stack tecnológico

| Capa | Herramienta | Motivo |
|---|---|---|
| GUI | **PyQt6** | Más potente que tkinter, buen soporte de hilos para no bloquear la UI |
| Captura de audio | **sounddevice** + **PipeWire/PulseAudio virtual sink** | Captura simultánea de dos fuentes de audio |
| Mezcla y exportación | **soundfile** / **pydub** | Merge de canales, exportación a WAV/MP3 |
| Transcripción | **faster-whisper** (CTranslate2, CUDA) | Rápido en GPU, base de WhisperX |
| Diarización | **pyannote-audio** vía **WhisperX** | Identificación de oradores (Speaker 1, 2...) |
| Alineación de timestamps | **WhisperX** | Une transcripción + diarización a nivel de palabra |
| Gestión de modelos | **HuggingFace Hub** | Descarga y caché de modelos pyannote |

### Dependencias principales

```
pyqt6
sounddevice
soundfile
pydub
faster-whisper
whisperx
pyannote.audio
huggingface-hub
torch  (con soporte CUDA)
```

---

## Arquitectura del proyecto

```
meet-recorder/
├── main.py                  # Entrypoint — lanza la app PyQt
├── requirements.txt
├── .env                     # HF_TOKEN para pyannote (no se versiona)
│
├── audio/
│   ├── recorder.py          # Captura simultánea mic + loopback
│   ├── mixer.py             # Mezcla de canales y exportación WAV
│   └── devices.py           # Detección de dispositivos PulseAudio/PipeWire
│
├── transcription/
│   ├── pipeline.py          # Orquesta faster-whisper + WhisperX + pyannote
│   ├── models.py            # Carga y caché de modelos
│   └── formatter.py         # Formatea la salida a texto plano / Markdown
│
├── ui/
│   ├── main_window.py       # Ventana principal
│   ├── recorder_panel.py    # Panel de grabación (botones, nivel de audio)
│   ├── recordings_list.py   # Lista de grabaciones guardadas
│   └── transcript_view.py   # Vista de transcripción con scroll
│
├── storage/
│   └── manager.py           # Lectura/escritura de grabaciones y transcripciones
│
└── recordings/              # Carpeta de datos (se crea en runtime)
    └── 2026-04-09_15-30/
        ├── audio.wav
        └── transcript.md
```

---

## Flujo de uso

```
1. Usuario abre la app
       │
2. Selecciona dispositivo de micrófono
   (el loopback del sistema se detecta automáticamente)
       │
3. Presiona [Grabar]
   → sounddevice abre dos streams simultáneos:
       • Stream A: micrófono (input device)
       • Stream B: monitor del sink virtual (loopback del sistema)
       │
4. Presiona [Detener]
   → Los dos streams se mezclan en un único WAV estéreo o mixdown mono
   → Se guarda en recordings/YYYY-MM-DD_HH-MM/audio.wav
       │
5. Usuario selecciona una grabación de la lista y presiona [Transcribir]
   → Pipeline de transcripción corre en un hilo separado (QThread)
   → Progreso visible en la UI (barra o log)
       │
6. Resultado se muestra en el panel de transcripción y se guarda como transcript.md
```

---

## Pipeline de transcripción (detalle)

```
audio.wav
   │
   ├─ 1. faster-whisper transcribe el audio
   │       → segmentos con timestamps
   │
   ├─ 2. WhisperX alinea a nivel de palabra
   │       → timestamps precisos por token
   │
   ├─ 3. pyannote-audio detecta turnos de habla
   │       → "de 0:00 a 0:14 habló alguien"
   │       → "de 0:14 a 0:43 habló otra persona"
   │
   └─ 4. Formatter combina transcripción + diarización
           → asigna Speaker 1, Speaker 2... a cada segmento
```

### Formato de salida (`transcript.md`)

```markdown
## Reunión — 2026-04-09 15:30

**[Speaker 1]** `0:00 – 0:14`
Buenas, arrancamos con el punto uno del orden del día.

**[Speaker 2]** `0:14 – 0:43`
Sí, yo quería preguntar sobre el estado del módulo de autenticación.

**[Speaker 1]** `0:43 – 1:02`
Está en revisión, la PR debería mergearse hoy.
```

---

## Configuración de audio en Linux

Para capturar el audio del sistema hay dos estrategias:

### Opción A — Monitor de sink (recomendada, sin software extra)
PulseAudio/PipeWire expone automáticamente un dispositivo `monitor` para cada sink de salida. `sounddevice` puede leer de ese monitor directamente.

```python
# Ejemplo de detección del monitor
# El nombre suele ser algo como "alsa_output.pci-0000_xx_xx.x.analog-stereo.monitor"
```

### Opción B — Sink virtual con PipeWire
Crear un sink nulo al que Meet envíe el audio, y leer el monitor de ese sink. Útil para aislar solo el audio de la reunión sin capturar otros sonidos del sistema.

```bash
# Crear sink virtual
pactl load-module module-null-sink sink_name=meet_capture
# Luego redirigir el audio del browser a ese sink desde pavucontrol
```

La app debería detectar ambas opciones y dejar que el usuario elija desde la UI.

---

## Consideraciones de hardware (RTX 3060 12GB)

| Modelo Whisper | VRAM aprox. | Velocidad estimada |
|---|---|---|
| `tiny` | ~1 GB | Muy rápida |
| `base` | ~1 GB | Rápida |
| `small` | ~2 GB | Rápida |
| `medium` | ~5 GB | Razonable |
| `large-v2` | ~10 GB | Más lenta, mejor calidad |
| `large-v3` | ~10 GB | **Recomendada para español** |

Con 12GB de VRAM se puede correr `large-v3` + pyannote en simultáneo sin problema.

Para español conviene setear `language="es"` en faster-whisper explícitamente para evitar la detección automática.

---

## Requisitos previos del entorno

1. **CUDA** instalado y funcional (`nvcc --version`)
2. **Token de HuggingFace** con acceso a:
   - `pyannote/speaker-diarization-3.1`
   - `pyannote/segmentation-3.0`
   (aceptar términos en huggingface.co/pyannote)
3. **Python 3.10+** (recomendado en virtualenv o conda)
4. **PipeWire** o **PulseAudio** activo (estándar en cualquier distro moderna)

---

## Fases de implementación sugeridas

### Fase 1 — Grabación
- [ ] Detección de dispositivos de audio (mic + monitor del sistema)
- [ ] Captura simultánea con sounddevice
- [ ] Mezcla y exportación a WAV
- [ ] UI mínima: botón grabar/detener, indicador de nivel, lista de grabaciones

### Fase 2 — Transcripción básica
- [ ] Integración de faster-whisper sin diarización
- [ ] QThread para no bloquear la UI durante la transcripción
- [ ] Vista de transcripción en texto plano
- [ ] Exportación a .md

### Fase 3 — Diarización
- [ ] Integración de WhisperX + pyannote
- [ ] Formato de salida con Speaker N + timestamps
- [ ] Configuración del HF token desde la UI

### Fase 4 — Pulido
- [ ] Selector de modelo Whisper desde la UI
- [ ] Opción de elegir entre monitor automático o sink virtual
- [ ] Empaquetado (PyInstaller o script de instalación con venv)

---

## Notas y limitaciones conocidas

- **pyannote no sabe quién es quién**: asigna `Speaker 1`, `Speaker 2`, etc. por orden de aparición. No hay identificación biométrica de personas por nombre.
- **Calidad de la diarización** depende de la superposición de voces: si dos personas hablan al mismo tiempo, el resultado puede ser impreciso.
- **El audio del sistema captura todo**, no solo Meet. Con el sink virtual (Opción B) se puede aislar solo el browser.
- **Primera ejecución lenta**: los modelos de pyannote se descargan de HuggingFace (~1-2GB) y se cachean localmente.
