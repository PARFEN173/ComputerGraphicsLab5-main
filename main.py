import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np


def apply_saturation_gradient(arr):
    img = Image.fromarray((arr * 255).astype(np.uint8))
    hsv = img.convert("HSV")
    hsv_arr = np.asarray(hsv, dtype=np.float32)
    h = hsv_arr[..., 0]
    s = hsv_arr[..., 1]
    v = hsv_arr[..., 2]

    height = s.shape[0]
    if height > 1:
        factors = 1.0 - (np.arange(height, dtype=np.float32) / (height - 1))
    else:
        factors = np.array([1.0], dtype=np.float32)

    s_new = (s * factors[:, None])
    s_new = np.clip(s_new, 0, 255)

    hsv_new = np.stack([h, s_new, v], axis=-1).astype(np.uint8)
    img_new = Image.fromarray(hsv_new, mode="HSV").convert("RGB")
    arr_new = np.asarray(img_new, dtype=np.float32) / 255.0
    return arr_new


def saturation_blend(arr_base, arr_sat_source):
    img_base = Image.fromarray((arr_base * 255).astype(np.uint8))
    img_src = Image.fromarray((arr_sat_source * 255).astype(np.uint8))

    hsv_base = np.asarray(img_base.convert("HSV"), dtype=np.float32)
    hsv_src = np.asarray(img_src.convert("HSV"), dtype=np.float32)

    h = hsv_base[..., 0]
    s = hsv_src[..., 1]
    v = hsv_base[..., 2]

    hsv_res = np.stack([h, s, v], axis=-1).astype(np.uint8)
    img_res = Image.fromarray(hsv_res, mode="HSV").convert("RGB")
    arr_res = np.asarray(img_res, dtype=np.float32) / 255.0
    return arr_res


class GammaCorrectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Градиент насыщенности и наложение (насыщенность)")
        self.root.geometry("1300x750")
        self.root.resizable(True, True)

        self.img1 = None
        self.img2 = None
        self.result = None

        control_frame = tk.Frame(root)
        control_frame.pack(pady=10)

        tk.Button(control_frame, text="Открыть изображение 1", command=self.load_image1).grid(row=0, column=0, padx=10)
        tk.Button(control_frame, text="Открыть изображение 2", command=self.load_image2).grid(row=0, column=1, padx=10)
        tk.Button(control_frame, text="Обработать", command=self.process_images).grid(row=0, column=2, padx=10)
        tk.Button(control_frame, text="Сохранить (PPM)", command=self.save_result).grid(row=0, column=3, padx=10)

        self.preview_frame = tk.Frame(root)
        self.preview_frame.pack(fill="both", expand=True, pady=10)

        self.preview_frame.columnconfigure(0, weight=1)
        self.preview_frame.columnconfigure(1, weight=1)
        self.preview_frame.rowconfigure(0, weight=1)
        self.preview_frame.rowconfigure(1, weight=1)
        self.preview_frame.rowconfigure(2, weight=1)

        self.canvas_orig1 = self._make_canvas("Изображение 1 (оригинал)", 0, 0)
        self.canvas_sat1 = self._make_canvas("Изображение 1 (градиент насыщенности)", 0, 1)
        self.canvas_orig2 = self._make_canvas("Изображение 2 (оригинал)", 1, 0)
        self.canvas_sat2 = self._make_canvas("Изображение 2 (градиент насыщенности)", 1, 1)
        self.canvas_result = self._make_canvas("Результат (Наложение: Насыщенность)", 2, 0, colspan=2)

    def _make_canvas(self, title, row, column, colspan=1):
        frame = tk.Frame(self.preview_frame, bd=2, relief="groove")
        frame.grid(row=row, column=column, padx=10, pady=10, sticky="nsew", columnspan=colspan)

        tk.Label(frame, text=title, font=("Arial", 12, "bold")).pack()
        canvas = tk.Label(frame, bg="#ddd", relief="sunken")
        canvas.pack(fill="both", expand=True, padx=5, pady=5)
        return canvas

    def _show_image_on(self, canvas, image):
        if not image:
            return
        canvas.update_idletasks()
        width = canvas.winfo_width() or 500
        height = canvas.winfo_height() or 200

        img_copy = image.copy()
        img_copy.thumbnail((width, height))
        tk_img = ImageTk.PhotoImage(img_copy)
        canvas.configure(image=tk_img)
        canvas.image = tk_img

    def load_image1(self):
        path = filedialog.askopenfilename(title="Выбери изображение 1",
                                          filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if not path:
            return
        self.img1 = Image.open(path).convert("RGB")
        self._show_image_on(self.canvas_orig1, self.img1)

    def load_image2(self):
        path = filedialog.askopenfilename(title="Выбери изображение 2",
                                          filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if not path:
            return
        self.img2 = Image.open(path).convert("RGB")
        self._show_image_on(self.canvas_orig2, self.img2)

    def process_images(self):
        if self.img1 is None or self.img2 is None:
            messagebox.showwarning("Ошибка", "Сначала выбери оба изображения!")
            return
        w, h = min(self.img1.width, self.img2.width), min(self.img1.height, self.img2.height)
        img1_resized = self.img1.resize((w, h))
        img2_resized = self.img2.resize((w, h))

        arr1 = np.asarray(img1_resized, dtype=np.float32) / 255.0
        arr2 = np.asarray(img2_resized, dtype=np.float32) / 255.0

        arr1_sat = apply_saturation_gradient(arr1)
        arr2_sat = apply_saturation_gradient(arr2)

        img1_sat = Image.fromarray((arr1_sat * 255).astype(np.uint8))
        img2_sat = Image.fromarray((arr2_sat * 255).astype(np.uint8))

        self._show_image_on(self.canvas_sat1, img1_sat)
        self._show_image_on(self.canvas_sat2, img2_sat)

        result_arr = saturation_blend(arr1, arr2)
        self.result = Image.fromarray((result_arr * 255).astype(np.uint8))

        self._show_image_on(self.canvas_result, self.result)

        messagebox.showinfo("Готово", "Обработка завершена!")

    def save_result(self):
        if self.result is None:
            messagebox.showwarning("Ошибка", "Нет результата для сохранения!")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".ppm",
            filetypes=[("NetPBM ASCII PPM", "*.ppm")],
            title="Сохранить результат (P3 ASCII)"
        )
        if not path:
            return

        arr = np.asarray(self.result, dtype=np.uint8)
        h, w, _ = arr.shape

        with open(path, "w") as f:
            f.write(f"P3\n{w} {h}\n255\n")
            for y in range(h):
                row = " ".join(f"{r} {g} {b}" for r, g, b in arr[y])
                f.write(row + "\n")

        messagebox.showinfo("Сохранено", f"Результат сохранён в ASCII PPM (P3):\n{path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = GammaCorrectionApp(root)
    root.mainloop()
