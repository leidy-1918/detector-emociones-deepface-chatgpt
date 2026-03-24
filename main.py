import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from deepface import DeepFace
import cv2
import os


# =========================
# TRADUCCION DE EMOCIONES
# =========================
EMOTION_TRANSLATION = {
    "happy": "Feliz",
    "sad": "Triste",
    "angry": "Enojado",
    "surprise": "Sorpresa",
    "fear": "Miedo",
    "disgust": "Disgusto",
    "neutral": "Neutral"
}


class EmotionDetectorApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Detector de Emociones Faciales - Multirostro")
        self.root.geometry("900x600")
        self.root.configure(bg="#0f172a")

        self.image_path = None

        # ===== TITULO =====
        self.title_label = tk.Label(
            root,
            text="Detector de Emociones con DeepFace (Varias Caras)",
            font=("Segoe UI", 18, "bold"),
            fg="white",
            bg="#0f172a"
        )
        self.title_label.pack(pady=15)

        # ===== FRAME PRINCIPAL =====
        self.main_frame = tk.Frame(root, bg="#0f172a")
        self.main_frame.pack(fill="both", expand=True)

        # ===== AREA DE IMAGEN =====
        self.image_label = tk.Label(self.main_frame, bg="#020617")
        self.image_label.pack(pady=10)

        # ===== BOTONES =====
        self.button_frame = tk.Frame(root, bg="#0f172a")
        self.button_frame.pack(pady=10)

        self.load_btn = tk.Button(
            self.button_frame,
            text="Cargar Imagen",
            font=("Segoe UI", 12, "bold"),
            bg="#2563eb",
            fg="white",
            padx=15,
            pady=5,
            command=self.load_image
        )
        self.load_btn.grid(row=0, column=0, padx=10)

        self.analyze_btn = tk.Button(
            self.button_frame,
            text="Analizar Emociones",
            font=("Segoe UI", 12, "bold"),
            bg="#16a34a",
            fg="white",
            padx=15,
            pady=5,
            command=self.analyze_emotions
        )
        self.analyze_btn.grid(row=0, column=1, padx=10)

        # ===== RESULTADO =====
        self.result_label = tk.Label(
            root,
            text="Resultado: ---",
            font=("Segoe UI", 14),
            fg="white",
            bg="#0f172a"
        )
        self.result_label.pack(pady=10)

        # ===== DETALLES =====
        self.details_text = tk.Text(
            root,
            height=8,
            width=70,
            font=("Segoe UI", 10),
            bg="#020617",
            fg="white"
        )
        self.details_text.pack(pady=10)


    # =========================
    # CARGAR IMAGEN
    # =========================
    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Imagenes", "*.jpg *.png *.jpeg")]
        )

        if not file_path:
            return

        self.image_path = file_path
        self.display_image(file_path)


    # =========================
    # MOSTRAR IMAGEN
    # =========================
    def display_image(self, path):

        image = Image.open(path)
        image = image.resize((400, 400))
        photo = ImageTk.PhotoImage(image)

        self.image_label.config(image=photo)
        self.image_label.image = photo


    # =========================
    # ANALIZAR MULTIPLES CARAS
    # =========================
    def analyze_emotions(self):

        if not self.image_path:
            messagebox.showerror("Error", "Primero debes cargar una imagen.")
            return

        try:
            # Analizar imagen completa
            results = DeepFace.analyze(
                img_path=self.image_path,
                actions=["emotion"],
                detector_backend="retinaface",
                enforce_detection=False
            )

            img = cv2.imread(self.image_path)

            self.details_text.delete(1.0, tk.END)

            # Si solo hay una cara, DeepFace devuelve dict
            if isinstance(results, dict):
                results = [results]

            for i, face in enumerate(results):

                region = face["region"]
                emotion_data = face["emotion"]
                dominant_emotion = face["dominant_emotion"]

                # Traducir emoción
                emotion_es = EMOTION_TRANSLATION.get(dominant_emotion, dominant_emotion)

                # Coordenadas
                x = region["x"]
                y = region["y"]
                w = region["w"]
                h = region["h"]

                # Dibujar rectángulo
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Texto sobre la cara
                cv2.putText(
                    img,
                    emotion_es,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                # Mostrar detalles en panel
                self.details_text.insert(tk.END, f"Rostro {i+1} -> {emotion_es}\n")

                for emotion, value in emotion_data.items():
                    emotion_name = EMOTION_TRANSLATION.get(emotion, emotion)
                    self.details_text.insert(tk.END, f"   {emotion_name}: {value:.2f}%\n")

                self.details_text.insert(tk.END, "\n")

            # Guardar imagen temporal
            temp_path = "resultado_multicaras.jpg"
            cv2.imwrite(temp_path, img)

            self.display_image(temp_path)

            self.result_label.config(
                text=f"Se detectaron {len(results)} rostro(s)"
            )

        except Exception as e:
            messagebox.showerror(
                "Error",
                "No se pudo analizar la imagen.\nIntenta con una foto donde se vean bien las caras."
            )


# =========================
# EJECUTAR APP
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionDetectorApp(root)
    root.mainloop()